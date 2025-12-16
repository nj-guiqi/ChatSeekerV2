"""
数据集处理模块
支持多种数据格式，灵活的数据加载方式
"""
import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional, Union
from pathlib import Path


class RetrievalDataset(Dataset):
    """
    通用检索数据集
    支持的数据格式:
    - {"query": "...", "pos": "...", "neg": "..."} (带负样本)
    - {"query": "...", "pos": "..."} (仅正样本，使用in-batch negatives)
    - {"query": "...", "positive": "..."} (兼容格式)
    """
    
    def __init__(
        self,
        tokenizer,
        data: Union[str, List[Dict]],
        query_max_length: int = 256,
        passage_max_length: int = 512,
        query_prefix: str = "",  # 可选的query前缀
        passage_prefix: str = "",  # 可选的passage前缀
    ):
        """
        Args:
            tokenizer: HuggingFace tokenizer
            data: 数据文件路径或数据列表
            query_max_length: query最大长度
            passage_max_length: passage最大长度
            query_prefix: query前缀（如 "query: "）
            passage_prefix: passage前缀（如 "passage: "）
        """
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.passage_max_length = passage_max_length
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        
        # 加载数据
        if isinstance(data, str):
            self.data = self._load_data(data)
        else:
            self.data = data
            
        # 标准化字段名
        self.data = self._normalize_fields(self.data)
    
    def _load_data(self, file_path: str) -> List[Dict]:
        """加载数据文件"""
        path = Path(file_path)
        data = []
        
        if path.suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif path.suffix == '.jsonl':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        else:
            raise ValueError(f"不支持的文件格式: {path.suffix}")
        
        return data
    
    def _normalize_fields(self, data: List[Dict]) -> List[Dict]:
        """标准化字段名"""
        normalized = []
        for item in data:
            new_item = {}
            # 处理query字段
            new_item['query'] = item.get('query', item.get('question', ''))
            # 处理正样本字段
            new_item['pos'] = item.get('pos', item.get('positive', item.get('answer', '')))
            # 处理负样本字段（可选）
            if 'neg' in item or 'negative' in item:
                new_item['neg'] = item.get('neg', item.get('negative', ''))
            normalized.append(new_item)
        return normalized
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # 编码query
        query_text = self.query_prefix + item['query']
        query_enc = self.tokenizer(
            query_text,
            truncation=True,
            max_length=self.query_max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        # 编码正样本
        pos_text = self.passage_prefix + item['pos']
        pos_enc = self.tokenizer(
            pos_text,
            truncation=True,
            max_length=self.passage_max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        result = {
            "query_input_ids": query_enc["input_ids"].squeeze(0),
            "query_attention_mask": query_enc["attention_mask"].squeeze(0),
            "pos_input_ids": pos_enc["input_ids"].squeeze(0),
            "pos_attention_mask": pos_enc["attention_mask"].squeeze(0),
        }
        
        # 如果有负样本，也进行编码
        if 'neg' in item and item['neg']:
            neg_text = self.passage_prefix + item['neg']
            neg_enc = self.tokenizer(
                neg_text,
                truncation=True,
                max_length=self.passage_max_length,
                padding="max_length",
                return_tensors="pt"
            )
            result["neg_input_ids"] = neg_enc["input_ids"].squeeze(0)
            result["neg_attention_mask"] = neg_enc["attention_mask"].squeeze(0)
        
        return result


class DynamicBatchDataset(Dataset):
    """
    动态批处理数据集
    支持按token数量动态调整batch大小
    """
    
    def __init__(
        self,
        tokenizer,
        data: Union[str, List[Dict]],
        max_tokens_per_batch: int = 4096,
        query_max_length: int = 256,
        passage_max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens_per_batch
        self.query_max_length = query_max_length
        self.passage_max_length = passage_max_length
        
        # 加载数据
        if isinstance(data, str):
            self.data = self._load_data(data)
        else:
            self.data = data
    
    def _load_data(self, file_path: str) -> List[Dict]:
        """加载数据文件"""
        path = Path(file_path)
        data = []
        
        if path.suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif path.suffix == '.jsonl':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,  # 训练时丢弃不完整batch，验证时保留
) -> DataLoader:
    """创建DataLoader"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def load_train_val_data(
    tokenizer,
    train_file: str,
    val_file: Optional[str] = None,
    val_ratio: float = 0.1,
    query_max_length: int = 256,
    passage_max_length: int = 512,
):
    """
    加载训练和验证数据
    如果没有提供验证集，则从训练集中划分
    """
    # 加载训练数据
    train_dataset = RetrievalDataset(
        tokenizer=tokenizer,
        data=train_file,
        query_max_length=query_max_length,
        passage_max_length=passage_max_length,
    )
    
    if val_file:
        # 使用单独的验证集
        val_dataset = RetrievalDataset(
            tokenizer=tokenizer,
            data=val_file,
            query_max_length=query_max_length,
            passage_max_length=passage_max_length,
        )
    else:
        # 从训练集划分验证集
        total_size = len(train_dataset.data)
        val_size = int(total_size * val_ratio)
        train_size = total_size - val_size
        
        # 随机划分（使用固定种子保证可复现）
        import random
        all_data = train_dataset.data.copy()
        random.seed(42)  # 固定种子，保证每次划分一致
        random.shuffle(all_data)
        
        train_dataset.data = all_data[:train_size]
        val_dataset = RetrievalDataset(
            tokenizer=tokenizer,
            data=all_data[train_size:],
            query_max_length=query_max_length,
            passage_max_length=passage_max_length,
        )
    
    return train_dataset, val_dataset

