import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AdamW
import json

# 定义 dense retrieval 模型
class DenseRetrievalModel(nn.Module):
    def __init__(self, model_name, tokenizer):
        super(DenseRetrievalModel, self).__init__()
        # 使用预训练模型作为 encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = tokenizer
        self.context_token_id = self.tokenizer.convert_tokens_to_ids('[context]')
    
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # 输出形状: (batch_size, seq_length, hidden_size)
        batch_size = input_ids.size(0)
        hidden_states = outputs.last_hidden_state

        context_embeddings = []
        # 对于 batch 中的每个样本，查找 [context] token 的位置并提取其 embedding
        for i in range(batch_size):
            # 找出当前样本中所有等于 [context] token id 的位置
            indices = (input_ids[i] == self.context_token_id).nonzero(as_tuple=False)
            if len(indices) > 0:
                # 假设取第一个出现的位置
                pos = indices[0].item()
                token_embedding = hidden_states[i, pos, :]
            else:
                # 如果当前样本没有 [context] token，则回退到 CLS token
                token_embedding = hidden_states[i, 0, :]
            context_embeddings.append(token_embedding)
        
        # 拼接 batch 中的所有向量，并归一化
        context_embeddings = torch.stack(context_embeddings, dim=0)
        context_embeddings = F.normalize(context_embeddings, p=2, dim=-1)
        return context_embeddings
    
    def save_pretrained(self, output_dir):
        self.encoder.save_pretrained(output_dir)

# 自定义数据集：数据格式为 {"query": 包含上下文的完整输入, "positive": 目标语句}
class ConversationDataset(Dataset):
    def __init__(self, tokenizer, data, max_length=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        query_enc = self.tokenizer(item["query"], truncation=True, max_length=self.max_length, 
                                   padding="max_length", return_tensors="pt")
        pos_enc = self.tokenizer(item["pos"], truncation=True, max_length=self.max_length, 
                                 padding="max_length", return_tensors="pt")
        return {
            "query_input_ids": query_enc["input_ids"].squeeze(0),
            "query_attention_mask": query_enc["attention_mask"].squeeze(0),
            "pos_input_ids": pos_enc["input_ids"].squeeze(0),
            "pos_attention_mask": pos_enc["attention_mask"].squeeze(0)
        }

# 定义对比损失（in-batch negatives）
def compute_loss(query_embeddings, pos_embeddings):
    # 计算所有 query 与 positive 的 cosine 相似度（点乘，因为已归一化）
    similarity_matrix = torch.matmul(query_embeddings, pos_embeddings.T)  # shape: (batch, batch)
    # 每个样本的正例在对角线上
    labels = torch.arange(query_embeddings.size(0)).to(query_embeddings.device)
    loss = nn.CrossEntropyLoss()(similarity_matrix, labels)
    return loss

def train(model_name, train_data, output_dir):
    # 模型名称，可以替换为你所用的 BGE 模型名称
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({'additional_special_tokens': ['[context]']})
    
    model = DenseRetrievalModel(model_name)
    model.cuda()
    
    # 构造训练数据样例
    data = train_data
    dataset = ConversationDataset(tokenizer, data, max_length=256)
    dataloader = DataLoader(dataset, batch_size=5, shuffle=True)
    
    optimizer = AdamW(model.parameters(), lr=2e-5)
    
    model.train()
    epochs = 3
    for epoch in range(epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            
            # 将输入放到 GPU
            query_input_ids = batch["query_input_ids"].cuda()
            query_attention_mask = batch["query_attention_mask"].cuda()
            pos_input_ids = batch["pos_input_ids"].cuda()
            pos_attention_mask = batch["pos_attention_mask"].cuda()
            
            # 得到 query 和 positive 的向量表示
            query_embeddings = model(query_input_ids, query_attention_mask)
            pos_embeddings = model(pos_input_ids, pos_attention_mask)
            
            loss = compute_loss(query_embeddings, pos_embeddings)
            loss.backward()
            optimizer.step()
            
            print(f"Epoch {epoch}, Loss: {loss.item()}")

    # 保存模型
    output_dir = output_dir
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    base_model = ""
    save_path = r"D:\project\myproject\find_bge_short\finetune\model"
    with open(r"D:\project\myproject\find_bge_short\finetune\data\processed_training_data.json", "r") as f:
        train_data = json.load(f)
    # train(base_model, train_data[:10], save_path)
    print(len(train_data))