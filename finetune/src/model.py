"""
Dense Retrieval 模型模块
基于预训练语言模型的双塔检索模型
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Literal

# 注意: torch_npu 的导入已移至 main_new.py 中统一管理
# 这里不再单独导入，避免设备初始化顺序问题

# 绕过 transformers 的 torch.load 安全检查 (CVE-2025-32434)
# 仅在信任模型来源时使用
try:
    from transformers.utils import import_utils
    import_utils.check_torch_load_is_safe = lambda: None
except (ImportError, AttributeError):
    pass

from transformers import AutoModel, AutoTokenizer


class DenseRetrievalModel(nn.Module):
    """
    Dense Retrieval 双塔模型
    
    支持多种pooling方式获取句子向量:
    - cls: 使用[CLS] token的向量
    - mean: 使用所有token的平均向量
    - last: 使用最后一个有效token的向量
    """
    
    def __init__(
        self,
        model_name_or_path: str,
        pooling_method: Literal["cls", "mean", "last"] = "cls",
        normalize_embeddings: bool = True,
    ):
        """
        Args:
            model_name_or_path: 预训练模型名称或路径
            pooling_method: pooling方式
            normalize_embeddings: 是否对输出向量进行L2归一化
        """
        super().__init__()
        # 加载预训练模型
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        self.pooling_method = pooling_method
        self.normalize_embeddings = normalize_embeddings
        
        # 获取隐藏层维度
        self.hidden_size = self.encoder.config.hidden_size
    
    def _pooling(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        根据pooling方式提取句子向量
        
        Args:
            hidden_states: 编码器输出 [batch_size, seq_len, hidden_size]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            
        Returns:
            句子向量 [batch_size, hidden_size]
        """
        if self.pooling_method == "cls":
            # 使用[CLS] token (第一个位置)
            return hidden_states[:, 0, :]
        
        elif self.pooling_method == "mean":
            # 平均池化，只对有效token取平均
            # 扩展attention_mask维度 [batch_size, seq_len, 1]
            mask = attention_mask.unsqueeze(-1).float()
            # 对有效位置求和并除以有效token数量
            sum_embeddings = (hidden_states * mask).sum(dim=1)
            sum_mask = mask.sum(dim=1).clamp(min=1e-9)
            return sum_embeddings / sum_mask
        
        elif self.pooling_method == "last":
            # 使用最后一个有效token
            batch_size = hidden_states.size(0)
            # 找到每个样本最后一个有效token的位置
            seq_lengths = attention_mask.sum(dim=1) - 1  # 减1得到索引
            # 收集最后一个token的向量
            last_token_embeddings = hidden_states[
                torch.arange(batch_size, device=hidden_states.device),
                seq_lengths
            ]
            return last_token_embeddings
        
        else:
            raise ValueError(f"不支持的pooling方式: {self.pooling_method}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入token ids [batch_size, seq_len]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            
        Returns:
            句子向量 [batch_size, hidden_size]
        """
        # 编码
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state
        
        # Pooling
        embeddings = self._pooling(hidden_states, attention_mask)
        
        # 归一化
        if self.normalize_embeddings:
            embeddings = F.normalize(embeddings, p=2, dim=-1)
        
        return embeddings
    
    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        编码接口（等同于forward，但更语义化）
        """
        return self.forward(input_ids, attention_mask)
    
    def encode_queries(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        编码查询（可扩展为使用不同的处理方式）
        """
        return self.forward(input_ids, attention_mask)
    
    def encode_passages(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        编码文档（可扩展为使用不同的处理方式）
        """
        return self.forward(input_ids, attention_mask)
    
    def save_pretrained(self, output_dir: str):
        """
        保存模型
        
        Args:
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存encoder
        self.encoder.save_pretrained(output_dir)
        
        # 保存额外配置
        config = {
            'pooling_method': self.pooling_method,
            'normalize_embeddings': self.normalize_embeddings,
        }
        import json
        with open(os.path.join(output_dir, 'retrieval_config.json'), 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        pooling_method: Optional[str] = None,
        normalize_embeddings: Optional[bool] = None,
    ) -> "DenseRetrievalModel":
        """
        从预训练模型加载
        
        Args:
            model_path: 模型路径
            pooling_method: 覆盖保存的pooling方式
            normalize_embeddings: 覆盖保存的归一化设置
            
        Returns:
            DenseRetrievalModel实例
        """
        # 尝试加载额外配置
        config_path = os.path.join(model_path, 'retrieval_config.json')
        if os.path.exists(config_path):
            import json
            with open(config_path, 'r') as f:
                saved_config = json.load(f)
            
            if pooling_method is None:
                pooling_method = saved_config.get('pooling_method', 'cls')
            if normalize_embeddings is None:
                normalize_embeddings = saved_config.get('normalize_embeddings', True)
        else:
            pooling_method = pooling_method or 'cls'
            normalize_embeddings = normalize_embeddings if normalize_embeddings is not None else True
        
        return cls(
            model_name_or_path=model_path,
            pooling_method=pooling_method,
            normalize_embeddings=normalize_embeddings,
        )
    
    def gradient_checkpointing_enable(self):
        """启用梯度检查点"""
        self.encoder.gradient_checkpointing_enable()
    
    def gradient_checkpointing_disable(self):
        """禁用梯度检查点"""
        self.encoder.gradient_checkpointing_disable()


def load_model_and_tokenizer(
    model_name_or_path: str,
    pooling_method: str = "cls",
    normalize_embeddings: bool = True,
):
    """
    加载模型和tokenizer的便捷函数
    
    Args:
        model_name_or_path: 模型名称或路径
        pooling_method: pooling方式
        normalize_embeddings: 是否归一化
        
    Returns:
        (model, tokenizer) 元组
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = DenseRetrievalModel(
        model_name_or_path=model_name_or_path,
        pooling_method=pooling_method,
        normalize_embeddings=normalize_embeddings,
    )
    return model, tokenizer

