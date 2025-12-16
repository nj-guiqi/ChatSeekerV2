"""
损失函数模块
支持多种对比学习损失函数
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class InfoNCELoss(nn.Module):
    """
    InfoNCE Loss (对比学习损失)
    使用 in-batch negatives 策略
    """
    
    def __init__(self, temperature: float = 0.02):
        """
        Args:
            temperature: 温度参数，控制分布的平滑程度
                        较小的值使分布更尖锐，较大的值使分布更平滑
        """
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()
    
    def forward(
        self,
        query_embeddings: torch.Tensor,
        pos_embeddings: torch.Tensor,
        neg_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算InfoNCE损失
        
        Args:
            query_embeddings: query向量 [batch_size, hidden_size]
            pos_embeddings: 正样本向量 [batch_size, hidden_size]
            neg_embeddings: 负样本向量 [batch_size, hidden_size] (可选)
            
        Returns:
            loss: 标量损失值
        """
        batch_size = query_embeddings.size(0)
        
        # batch_size=1时InfoNCE没有意义（没有in-batch negatives）
        if batch_size == 1:
            # 返回一个小的非零损失，避免误导
            return torch.tensor(0.0, device=query_embeddings.device, requires_grad=True)
        
        # 计算相似度矩阵
        # query与所有pos的相似度 [batch_size, batch_size]
        similarity_matrix = torch.matmul(
            query_embeddings, pos_embeddings.T
        ) / self.temperature
        
        # 如果有显式负样本，添加到相似度矩阵
        if neg_embeddings is not None:
            # query与负样本的相似度 [batch_size, batch_size]
            neg_similarity = torch.matmul(
                query_embeddings, neg_embeddings.T
            ) / self.temperature
            # 拼接: [batch_size, 2*batch_size]
            similarity_matrix = torch.cat([similarity_matrix, neg_similarity], dim=1)
        
        # 标签：对角线位置是正样本
        labels = torch.arange(batch_size, device=query_embeddings.device)
        
        # 计算交叉熵损失
        loss = self.cross_entropy(similarity_matrix, labels)
        
        return loss


class TripletLoss(nn.Module):
    """
    Triplet Loss
    需要显式的负样本
    """
    
    def __init__(self, margin: float = 0.3):
        """
        Args:
            margin: 正负样本之间的margin
        """
        super().__init__()
        self.margin = margin
        self.triplet_loss = nn.TripletMarginLoss(margin=margin, p=2)
    
    def forward(
        self,
        query_embeddings: torch.Tensor,
        pos_embeddings: torch.Tensor,
        neg_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算Triplet Loss
        
        Args:
            query_embeddings: anchor向量 [batch_size, hidden_size]
            pos_embeddings: 正样本向量 [batch_size, hidden_size]
            neg_embeddings: 负样本向量 [batch_size, hidden_size]
            
        Returns:
            loss: 标量损失值
        """
        return self.triplet_loss(query_embeddings, pos_embeddings, neg_embeddings)


class CosineSimilarityLoss(nn.Module):
    """
    余弦相似度损失
    最大化query与正样本的相似度，最小化与负样本的相似度
    """
    
    def __init__(self, margin: float = 0.5):
        """
        Args:
            margin: 正负样本之间的margin
        """
        super().__init__()
        self.margin = margin
        self.cos_sim = nn.CosineSimilarity(dim=1)
    
    def forward(
        self,
        query_embeddings: torch.Tensor,
        pos_embeddings: torch.Tensor,
        neg_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算余弦相似度损失
        
        Args:
            query_embeddings: query向量 [batch_size, hidden_size]
            pos_embeddings: 正样本向量 [batch_size, hidden_size]
            neg_embeddings: 负样本向量 [batch_size, hidden_size] (可选)
            
        Returns:
            loss: 标量损失值
        """
        # 正样本相似度，目标是1
        pos_sim = self.cos_sim(query_embeddings, pos_embeddings)
        pos_loss = (1 - pos_sim).mean()
        
        if neg_embeddings is not None:
            # 负样本相似度，目标是低于margin
            neg_sim = self.cos_sim(query_embeddings, neg_embeddings)
            neg_loss = F.relu(neg_sim - self.margin).mean()
            return pos_loss + neg_loss
        
        return pos_loss


class MultipleNegativesRankingLoss(nn.Module):
    """
    Multiple Negatives Ranking Loss
    类似于InfoNCE，但使用log_softmax
    这是sentence-transformers中常用的损失函数
    """
    
    def __init__(self, scale: float = 20.0):
        """
        Args:
            scale: 缩放因子，相当于1/temperature
        """
        super().__init__()
        self.scale = scale
    
    def forward(
        self,
        query_embeddings: torch.Tensor,
        pos_embeddings: torch.Tensor,
        neg_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算Multiple Negatives Ranking Loss
        
        Args:
            query_embeddings: query向量 [batch_size, hidden_size]
            pos_embeddings: 正样本向量 [batch_size, hidden_size]
            neg_embeddings: 负样本向量 (可选)
            
        Returns:
            loss: 标量损失值
        """
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(
            query_embeddings, pos_embeddings.T
        ) * self.scale
        
        if neg_embeddings is not None:
            neg_similarity = torch.matmul(
                query_embeddings, neg_embeddings.T
            ) * self.scale
            similarity_matrix = torch.cat([similarity_matrix, neg_similarity], dim=1)
        
        # 标签
        labels = torch.arange(query_embeddings.size(0), device=query_embeddings.device)
        
        # 使用log_softmax + nll_loss
        log_probs = F.log_softmax(similarity_matrix, dim=1)
        loss = -log_probs[torch.arange(len(labels)), labels].mean()
        
        return loss


def get_loss_function(loss_type: str, **kwargs) -> nn.Module:
    """
    工厂函数：根据类型获取损失函数
    
    Args:
        loss_type: 损失函数类型 (infonce, triplet, cosine, mnrl)
        **kwargs: 损失函数参数
        
    Returns:
        损失函数实例
    """
    loss_map = {
        'infonce': InfoNCELoss,
        'triplet': TripletLoss,
        'cosine': CosineSimilarityLoss,
        'mnrl': MultipleNegativesRankingLoss,
    }
    
    if loss_type not in loss_map:
        raise ValueError(f"不支持的损失函数类型: {loss_type}. 支持的类型: {list(loss_map.keys())}")
    
    return loss_map[loss_type](**kwargs)

