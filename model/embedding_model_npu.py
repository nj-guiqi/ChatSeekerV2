import torch
import torch_npu  # 确保安装了 torch_npu 库
import torch.nn as nn
import torch.nn.functional as F
import json
import sys
from transformers import AutoTokenizer, AutoModel
import numpy as np
from torch import Tensor

sys.path.append("/home/nijian/share_nijian/nijian/projects/gritlm")
from gritlm import GritLM

# 华为 NPU 支持
try:
    import torch_npu
    NPU_AVAILABLE = True
except ImportError:
    NPU_AVAILABLE = False


class DenseRetrievalModel(nn.Module):
    def __init__(self, config):
        super(DenseRetrievalModel, self).__init__()
        self.config = config
        self.model = AutoModel.from_pretrained(config['model_path'])
        self.tokenizer = AutoTokenizer.from_pretrained(config['model_path'])
        self.max_length = config['max_length']
        
        # 设备检测逻辑：优先使用 NPU，然后 CUDA，最后 CPU
        self.device = self._get_device()
        print(f"Using device: {self.device}")
        
        self.model.to(self.device)
        self.model.eval()

    def _get_device(self):
        """获取可用的最佳设备"""

        if NPU_AVAILABLE and torch.npu.is_available():
            device = self.config.get('device', 'npu')
            device_id  = self.config.get('npu_device_id', 0)
            # 使用第一个可用的 NPU 设备
            return torch.device(f"npu:{device_id}" if device == 'npu' else "cpu")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")

    def embedding(self, query):
        query_enc = self.tokenizer(query, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        input_ids = query_enc["input_ids"].to(self.device)
        attention_mask = query_enc["attention_mask"].to(self.device)
        
        with torch.no_grad():  # 推理时不需要梯度
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        # CLS embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # 形状: (1, hidden_size)
        cls_embedding = F.normalize(cls_embedding, p=2, dim=-1)
        cls_embedding = cls_embedding.squeeze(0)  # 形状: (hidden_size,)

        # embedding -> np.array
        cls_embedding = cls_embedding.cpu().detach().numpy()
        return cls_embedding

    def batch_embedding(self, queries):
        """批量处理多个查询的方法"""
        if isinstance(queries, str):
            queries = [queries]
        
        query_enc = self.tokenizer(
            queries, 
            truncation=True, 
            max_length=self.max_length, 
            padding=True, 
            return_tensors="pt"
        )
        input_ids = query_enc["input_ids"].to(self.device)
        attention_mask = query_enc["attention_mask"].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        # CLS embedding
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # 形状: (batch_size, hidden_size)
        cls_embeddings = F.normalize(cls_embeddings, p=2, dim=-1)

        # embedding -> np.array
        cls_embeddings = cls_embeddings.cpu().detach().numpy()
        return cls_embeddings



class GritLMRetrievalModel(GritLM):  # 修正拼写
    def __init__(self, config):
        self.config = config
        gritlm_config = {k: v for k, v in config.items() 
                if k in ['model_name_or_path', 'mode', 'pooling_method', 
                        'normalized', 'projection', 'is_inference', 
                        'embed_eos', 'attn', 'device']}
        super(GritLMRetrievalModel, self).__init__(**gritlm_config)
    
    def batch_embedding(self, queries):
        batch_size = self.config.get('batch_size', 256)
        max_length = self.config.get('max_length', 512)
        instruction = self.config.get('instruction', "")
        config = self.config.get('encode_config', {})
        return self.encode(queries, batch_size=batch_size, max_length=max_length, instruction=instruction, **config)

    def embedding(self, query):
        return self.batch_embedding(query)

def last_token_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery:{query}'

class QwenRetrievalModel:

    def __init__(self, config):
        self.config = config
        self.model_path = config.get('model_path', '/home/nijian/nijian_main/models/qwen3-embedding-0.6B')
        self.max_length = config.get('max_length', 512)
        self.task_description = config.get('task_description', 'Give the conversatoin, search the relevant conversatoin')
        
        # 设备检测逻辑：优先使用 NPU，然后 CUDA，最后 CPU
        # self.device = self._get_device()
        self.device = "cpu"
        print(f"QwenRetrievalModel using device: {self.device}")
        
        # 加载模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, padding_side='left')
        self.model = AutoModel.from_pretrained(self.model_path)
        
        # 移动到指定设备
        self.model.to(self.device)
        self.model.eval()

    def _get_device(self):
        """获取可用的最佳设备"""
        if NPU_AVAILABLE and torch.npu.is_available():
            device = self.config.get('device', 'npu')
            device_id = self.config.get('npu_device_id', 7)
            return torch.device(f"npu:{device_id}" if device == 'npu' else "cpu")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")

    def embedding(self, query: str) -> np.ndarray:
        """
        Args:
            query: str, the query to be embedded
        Returns:
            np.ndarray, the embedding of the query
            dtype: np.float32
        """
        # 为查询添加指令
        query_with_instruction = get_detailed_instruct(self.task_description, query)
        
        # 分词
        batch_dict = self.tokenizer(
            [query_with_instruction],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        # 移动到设备
        batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
        
        with torch.no_grad():
            outputs = self.model(**batch_dict)
            embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            
            # 归一化嵌入
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # 转换为 numpy 数组并确保类型为 float32
        embeddings = embeddings.cpu().detach().numpy().astype(np.float32)
        return embeddings.squeeze(0)  # 移除 batch 维度

    def batch_embedding(self, queries: list[str]) -> np.ndarray:
        """
        Args:
            queries: list[str], the queries to be embedded
        Returns:
            np.ndarray, the embeddings of the queries
            dtype: np.float32
        """
        if not queries:
            return np.array([], dtype=np.float32)
        
        # 为所有查询添加指令
        queries_with_instructions = [get_detailed_instruct(self.task_description, query) for query in queries]
        
        # 分词
        batch_dict = self.tokenizer(
            queries_with_instructions,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        # 移动到设备
        batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
        
        with torch.no_grad():
            outputs = self.model(**batch_dict)
            embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            
            # 归一化嵌入
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # 转换为 numpy 数组并确保类型为 float32
        embeddings = embeddings.cpu().detach().numpy().astype(np.float32)
        return embeddings
        
    
if __name__ == "__main__":


    # test gritlm
    config ={
        "model_name_or_path": "/home/nijian/nijian_main/models/Grit",
        "mode": "embedding",
        "instruction":"Given a scientific paper title, retrieve the paper's abstract",
        "batch_size": 5,
        "max_length": 512,
        "device": "npu"
    }
    model = GritLMRetrievalModel(config)
    queries = ['Bitcoin: A Peer-to-Peer Electronic Cash System', 'Generative Representational Instruction Tuning']
    documents = [
        "A purely peer-to-peer version of electronic cash would allow online payments to be sent directly from one party to another without going through a financial institution. Digital signatures provide part of the solution, but the main benefits are lost if a trusted third party is still required to prevent double-spending. We propose a solution to the double-spending problem using a peer-to-peer network. The network timestamps transactions by hashing them into an ongoing chain of hash-based proof-of-work, forming a record that cannot be changed without redoing the proof-of-work. The longest chain not only serves as proof of the sequence of events witnessed, but proof that it came from the largest pool of CPU power. As long as a majority of CPU power is controlled by nodes that are not cooperating to attack the network, they'll generate the longest chain and outpace attackers. The network itself requires minimal structure. Messages are broadcast on a best effort basis, and nodes can leave and rejoin the network at will, accepting the longest proof-of-work chain as proof of what happened while they were gone.",
        "All text-based language problems can be reduced to either generation or embedding. Current models only perform well at one or the other. We introduce generative representational instruction tuning (GRIT) whereby a large language model is trained to handle both generative and embedding tasks by distinguishing between them through instructions. Compared to other open models, our resulting GritLM 7B sets a new state of the art on the Massive Text Embedding Benchmark (MTEB) and outperforms all models up to its size on a range of generative tasks. By scaling up further, GritLM 8X7B outperforms all open generative language models that we tried while still being among the best embedding models. Notably, we find that GRIT matches training on only generative or embedding data, thus we can unify both at no performance loss. Among other benefits, the unification via GRIT speeds up Retrieval-Augmented Generation (RAG) by > 60% for long documents, by no longer requiring separate retrieval and generation models. Models, code, etc. are freely available at https://github.com/ContextualAI/gritlm."
    ]
    print("--------------------------------")
    q_rep = model.embedding(queries[0])
    print(f"q_rep: {q_rep}")
    print(type(q_rep))
    print(q_rep.dtype)
    # d_rep = model.batch_embedding(documents)
    # 打印q_rep和d_rep
    # print(f"q_rep: {q_rep}")
    # print(f"d_rep: {d_rep}")
    # # 纬度统计
    # print("--------------------------------")
    # print(f"q_rep shape: {q_rep.shape}")
    # print(f"d_rep shape: {d_rep.shape}")
    # # 余弦相似度
    # cosine_sim = np.dot(q_rep, d_rep.T) / (np.linalg.norm(q_rep) * np.linalg.norm(d_rep))
    # print(f"cosine_sim: {cosine_sim}")

    # bge
    config = {
        "model_path": "/home/nijian/nijian_main/models/bge-m3",
        "max_length": 512,
        "device": "npu:1"
    }
    model = DenseRetrievalModel(config)
    queries = ['Bitcoin: A Peer-to-Peer Electronic Cash System', 'Generative Representational Instruction Tuning']
    q_rep = model.embedding(queries[0])
    print(f"q_rep: {q_rep}")
    print(type(q_rep))
    print(q_rep.dtype)
    # print(f"q_rep: {q_rep}")
    # print(f"q_rep shape: {q_rep.shape}")
    # print("--------------------------------")
    # documents = [
    #     "A purely peer-to-peer version of electronic cash would allow online payments to be sent directly from one party to another without going through a financial institution. Digital signatures provide part of the solution, but the main benefits are lost if a trusted third party is still required to prevent double-spending. We propose a solution to the double-spending problem using a peer-to-peer network. The network timestamps transactions by hashing them into an ongoing chain of hash-based proof-of-work, forming a record that cannot be changed without redoing the proof-of-work. The longest chain not only serves as proof of the sequence of events witnessed, but proof that it came from the largest pool of CPU power. As long as a majority of CPU power is controlled by nodes that are not cooperating to attack the network, they'll generate the longest chain and outpace attackers. The network itself requires minimal structure. Messages are broadcast on a best effort basis, and nodes can leave and rejoin the network at will, accepting the longest proof-of-work chain as proof of what happened while they were gone.",
    #     "All text-based language problems can be reduced to either generation or embedding. Current models only perform well at one or the other. We introduce generative representational instruction tuning (GRIT) whereby a large language model is trained to handle both generative and embedding tasks by distinguishing between them through instructions. Compared to other open models, our resulting GritLM 7B sets a new state of the art on the Massive Text Embedding Benchmark (MTEB) and outperforms all models up to its size on a range of generative tasks. By scaling up further, GritLM 8X7B outperforms all open generative language models that we tried while still being among the best embedding models. Notably, we find that GRIT matches training on only generative or embedding data, thus we can unify both at no performance loss. Among other benefits, the unification via GRIT speeds up Retrieval-Augmented Generation (RAG) by > 60% for long documents, by no longer requiring separate retrieval and generation models. Models, code, etc. are freely available at https://github.com/ContextualAI/gritlm."
    # ]
    # d_rep = model.batch_embedding(documents)
    # print(f"d_rep: {d_rep}")
    # print(f"d_rep shape: {d_rep.shape}")

    # Qwen 测试
    print("--------------------------------")
    print("Testing QwenRetrievalModel:")
    config = {
        "model_path": "/home/nijian/nijian_main/models/qwen3-embedding-0.6B",  # 本地模型路径
        "max_length": 512,
        "device": "npu",
        "npu_device_id": 3,
        "task_description": "Give the conversatoin, search the relevant conversatoin"
    }
    
    try:
        qwen_model = QwenRetrievalModel(config)
        queries = ['What is the capital of China?', 'Explain gravity']
        documents = [
            "The capital of China is Beijing.",
            "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun."
        ]
        
        # 测试单个查询
        q_rep = qwen_model.embedding(queries[0])
        print(f"Qwen q_rep type: {type(q_rep)}")
        print(f"Qwen q_rep dtype: {q_rep.dtype}")
        print(f"Qwen q_rep shape: {q_rep.shape}")
        
        # 测试批量查询
        q_reps = qwen_model.batch_embedding(queries)
        print(f"Qwen batch q_reps type: {type(q_reps)}")
        print(f"Qwen batch q_reps dtype: {q_reps.dtype}")
        print(f"Qwen batch q_reps shape: {q_reps.shape}")
        
        # 测试文档嵌入
        d_reps = qwen_model.batch_embedding(documents)
        print(f"Qwen d_reps type: {type(d_reps)}")
        print(f"Qwen d_reps dtype: {d_reps.dtype}")
        print(f"Qwen d_reps shape: {d_reps.shape}")
        
        # 计算相似度
        if len(q_reps) > 0 and len(d_reps) > 0:
            # 计算余弦相似度
            scores = np.dot(q_reps, d_reps.T)
            print(f"Qwen similarity scores: {scores}")
            
    except Exception as e:
        print(f"QwenRetrievalModel test failed: {e}")
        print("Make sure the model path is correct and the model is available")


