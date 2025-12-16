import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 华为 NPU 支持
try:
    import torch_npu
    NPU_AVAILABLE = True
except ImportError:
    NPU_AVAILABLE = False

class RerankerModel(nn.Module):
    def __init__(self, config):
        super(RerankerModel, self).__init__()
        self.config = config
        
        try:
            print(f"正在加载Reranker模型: {config['model_path']}")
            
            self.model = AutoModelForSequenceClassification.from_pretrained(
                config['model_path'],
                trust_remote_code=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                config['model_path'],
                trust_remote_code=True
            )
            
            print("✓ Reranker模型和分词器加载成功")
            
        except Exception as e:
            print(f"✗ Reranker模型加载失败: {e}")
            raise e
        
        self.max_length = config.get('max_length', 512)
        
        # 设备检测逻辑：支持指定NPU设备或自动检测
        self.device = self._get_device()
        print(f"Reranker使用设备: {self.device}")
        
        self.model.to(self.device)
        self.model.eval()

    def _get_device(self):
        """
        获取可用的最佳设备，支持指定NPU设备
        
        配置参数:
        - device: 指定设备类型 ("auto", "npu", "cuda", "cpu")
        - npu_device_id: 指定NPU设备ID (0, 1, 2, ...)
        
        Returns:
            torch.device: 设备对象
        """
        # 从配置中获取设备偏好
        device_type = self.config.get('device', 'auto').lower()
        npu_device_id = self.config.get('npu_device_id', 0)
        
        print(f"设备配置: device='{device_type}', npu_device_id={npu_device_id}")
        
        # 强制指定设备类型
        if device_type == 'cpu':
            return torch.device("cpu")
        
        elif device_type == 'cuda':
            if torch.cuda.is_available():
                cuda_device_id = self.config.get('cuda_device_id', 0)
                return torch.device(f"cuda:{cuda_device_id}")
            else:
                print("⚠️ CUDA不可用，回退到CPU")
                return torch.device("cpu")
        
        elif device_type == 'npu':
            if NPU_AVAILABLE and torch.npu.is_available():
                # 检查指定的NPU设备是否可用
                try:
                    npu_count = torch.npu.device_count()
                    if npu_device_id >= npu_count:
                        print(f"⚠️ NPU设备{npu_device_id}不存在，总共有{npu_count}个NPU设备，使用NPU:0")
                        npu_device_id = 0
                    
                    return torch.device(f"npu:{npu_device_id}")
                except Exception as e:
                    print(f"⚠️ NPU设备检测失败: {e}，回退到CPU")
                    return torch.device("cpu")
            else:
                print("⚠️ NPU不可用，回退到CPU")
                return torch.device("cpu")
        
        # 自动检测模式 (默认)
        elif device_type == 'auto':
            if NPU_AVAILABLE and torch.npu.is_available():
                # 检查指定的NPU设备或使用默认NPU
                try:
                    npu_count = torch.npu.device_count()
                    if npu_device_id >= npu_count:
                        print(f"⚠️ NPU设备{npu_device_id}不存在，总共有{npu_count}个NPU设备，使用NPU:0")
                        npu_device_id = 0
                    
                    return torch.device(f"npu:{npu_device_id}")
                except Exception as e:
                    print(f"⚠️ NPU设备检测失败: {e}，尝试CUDA")
            
            # 回退到CUDA
            if torch.cuda.is_available():
                cuda_device_id = self.config.get('cuda_device_id', 0)
                return torch.device(f"cuda:{cuda_device_id}")
            
            # 最后回退到CPU
            return torch.device("cpu")
        
        else:
            print(f"⚠️ 未知设备类型 '{device_type}'，使用自动检测")
            return self._get_device_auto()

    def _get_device_auto(self):
        """自动检测设备的辅助函数"""
        if NPU_AVAILABLE and torch.npu.is_available():
            npu_device_id = self.config.get('npu_device_id', 0)
            return torch.device(f"npu:{npu_device_id}")
        elif torch.cuda.is_available():
            cuda_device_id = self.config.get('cuda_device_id', 0)
            return torch.device(f"cuda:{cuda_device_id}")
        else:
            return torch.device("cpu")

    def get_device_info(self):
        """获取设备信息"""
        device_info = {
            'device': str(self.device),
            'device_type': self.device.type,
            'npu_available': NPU_AVAILABLE and torch.npu.is_available() if NPU_AVAILABLE else False,
            'cuda_available': torch.cuda.is_available(),
        }
        
        if NPU_AVAILABLE and torch.npu.is_available():
            device_info['npu_count'] = torch.npu.device_count()
            device_info['npu_current'] = torch.npu.current_device()
        
        if torch.cuda.is_available():
            device_info['cuda_count'] = torch.cuda.device_count()
            device_info['cuda_current'] = torch.cuda.current_device()
        
        return device_info

    def switch_device(self, device_type='auto', device_id=0):
        """
        动态切换设备
        
        Args:
            device_type: 设备类型 ('auto', 'npu', 'cuda', 'cpu')
            device_id: 设备ID
        """
        old_device = self.device
        
        # 更新配置
        self.config['device'] = device_type
        if device_type == 'npu':
            self.config['npu_device_id'] = device_id
        elif device_type == 'cuda':
            self.config['cuda_device_id'] = device_id
        
        # 重新获取设备
        self.device = self._get_device()
        
        # 移动模型
        self.model.to(self.device)
        
        print(f"设备切换: {old_device} -> {self.device}")

    def compute_score(self, pairs, normalize=False):
        """
        计算文本对的相关性分数
        
        Args:
            pairs: list of tuples, 每个tuple包含两个字符串 [(query, passage), ...]
            normalize: 是否对分数进行归一化
            
        Returns:
            list of float scores 或 numpy.ndarray (兼容FlagReranker接口)
        """
        if not pairs:
            return []
        
        # 验证输入格式并转换
        formatted_pairs = []
        for i, pair in enumerate(pairs):
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                # 确保每个元素都是字符串
                query = str(pair[0]) if pair[0] is not None else ""
                passage = str(pair[1]) if pair[1] is not None else ""
                formatted_pairs.append([query, passage])
            else:
                raise ValueError(f"Invalid pair format at index {i}: {pair}. Expected tuple/list with 2 elements.")
        
        try:
            with torch.no_grad():
                # 分词处理
                inputs = self.tokenizer(
                    formatted_pairs,
                    padding=True,
                    truncation=True,
                    return_tensors='pt',
                    max_length=self.max_length
                )
                
                # 将输入移到正确的设备
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # 前向传播
                outputs = self.model(**inputs, return_dict=True)
                scores = outputs.logits.view(-1, ).float()
                
                # 移回CPU
                scores = scores.cpu().numpy()
                print(scores)
                
                # 归一化处理
                if normalize:
                    scores = self._normalize_scores(scores)
                
                return scores
                
        except Exception as e:
            print(f"✗ Reranker推理失败: {e}")
            # 返回默认分数
            return np.array([0.0] * len(pairs))

    def _normalize_scores(self, scores):
        """归一化分数"""
        # 使用sigmoid归一化到0-1范围
        scores = 1.0 / (1.0 + np.exp(-scores))
        return scores

    def batch_compute_score(self, pairs, batch_size=32, normalize=False):
        """
        批量计算大量文本对的相关性分数
        
        Args:
            pairs: list of tuples
            batch_size: 批处理大小
            normalize: 是否归一化
            
        Returns:
            numpy.ndarray of float scores
        """
        if not pairs:
            return np.array([])
        
        all_scores = []
        
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            scores = self.compute_score(batch, normalize=normalize)
            all_scores.extend(scores)
        
        return np.array(all_scores)

    def rank_passages(self, query, passages, top_k=None):
        """
        对段落进行排序
        
        Args:
            query: 查询文本
            passages: 段落列表
            top_k: 返回前k个结果，None表示返回全部
            
        Returns:
            sorted passages with scores: [(passage, score), ...]
        """
        pairs = [(query, passage) for passage in passages]
        scores = self.compute_score(pairs, normalize=True)
        
        # 组合并排序
        passage_scores = list(zip(passages, scores))
        passage_scores.sort(key=lambda x: x[1], reverse=True)
        
        if top_k is not None:
            passage_scores = passage_scores[:top_k]
        
        return passage_scores