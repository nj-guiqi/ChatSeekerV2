
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BGE-M3 微调脚本 (InfoNCE Loss) - 使用 Transformers Trainer
华为NPU版本，支持TensorBoard可视化loss曲线
"""

import os
import json
import random
import numpy as np
from typing import Dict, List, Optional, Union
from dataclasses import dataclass, field

def _patch_transformers_torch_load_check():
    """Patch transformers to bypass torch.load safety check"""
    try:
        # 先导入 import_utils 并 patch
        from transformers.utils import import_utils
        import_utils.check_torch_load_is_safe = lambda: None
        
        # 然后 patch modeling_utils 中的引用
        from transformers import modeling_utils
        modeling_utils.check_torch_load_is_safe = lambda: None
    except (ImportError, AttributeError) as e:
        print(f"Warning: Failed to patch transformers: {e}")

_patch_transformers_torch_load_check()

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from transformers import (
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    PreTrainedModel,
    PretrainedConfig,
)
from transformers.modeling_outputs import SequenceClassifierOutput

# ============ 配置 ============
MODEL_PATH = "/home/nijian/share_nijian/nijian/models/bge-m3"
# DATA_PATH = "/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/output/event_graph_pairs/train_all.jsonl"
DATA_PATH= "/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/output/event_graph_pairs_20_pair_gpt/train_all.jsonl"
OUTPUT_DIR = "/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/test/output/12.17_644_samples_test_gpt"

# 训练参数
BATCH_SIZE = 16
NUM_EPOCHS = 3
LEARNING_RATE = 1e-5
MAX_LENGTH = 512
TEMPERATURE = 0.02
SEED = 42


def setup_npu():
    """设置华为NPU"""
    try:
        import torch_npu
        from torch_npu.contrib import transfer_to_npu
        if torch.npu.is_available():
            print(f"✓ 华为NPU可用: {torch.npu.get_device_name(0)}")
            return True
    except ImportError:
        print("⚠ torch_npu未安装")
    return False


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============ 数据集 ============
class ContrastiveDataset(Dataset):
    """对比学习数据集"""
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_data(data_path)
        print(f"✓ 加载数据: {len(self.data)} 条样本")
    
    def _load_data(self, data_path: str) -> List[Dict]:
        data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if 'query' in item and 'pos' in item:
                        data.append({
                            'query': item['query'],
                            'pos': item['pos']
                        })
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # 编码query
        query_encoding = self.tokenizer(
            item['query'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 编码positive
        pos_encoding = self.tokenizer(
            item['pos'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'query_input_ids': query_encoding['input_ids'].squeeze(0),
            'query_attention_mask': query_encoding['attention_mask'].squeeze(0),
            'pos_input_ids': pos_encoding['input_ids'].squeeze(0),
            'pos_attention_mask': pos_encoding['attention_mask'].squeeze(0),
        }


# ============ 模型 ============
class BGEContrastiveModel(PreTrainedModel):
    """BGE对比学习模型，包含InfoNCE Loss"""
    
    config_class = PretrainedConfig
    
    def __init__(self, config, model_path: str, temperature: float = 0.02):
        super().__init__(config)
        self.encoder = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        self.temperature = temperature
    
    def encode(self, input_ids, attention_mask):
        """编码文本并返回归一化的embedding"""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # 使用[CLS] token
        embeddings = outputs.last_hidden_state[:, 0, :]
        # L2归一化
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        return embeddings
    
    def forward(
        self,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
        pos_input_ids: torch.Tensor,
        pos_attention_mask: torch.Tensor,
        **kwargs
    ):
        # 编码query和positive
        query_emb = self.encode(query_input_ids, query_attention_mask)
        pos_emb = self.encode(pos_input_ids, pos_attention_mask)
        
        # 计算InfoNCE Loss (In-batch Negatives)
        # 相似度矩阵 [batch_size, batch_size]
        similarity = torch.matmul(query_emb, pos_emb.T) / self.temperature
        
        # 对角线是正样本对
        batch_size = query_emb.size(0)
        labels = torch.arange(batch_size, device=query_emb.device)
        
        # 交叉熵损失
        loss = F.cross_entropy(similarity, labels)
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=similarity,
        )


# ============ 自定义 Data Collator ============
@dataclass
class ContrastiveDataCollator:
    """对比学习数据整理器"""
    
    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """将一批样本整理成batch"""
        batch = {
            'query_input_ids': torch.stack([f['query_input_ids'] for f in features]),
            'query_attention_mask': torch.stack([f['query_attention_mask'] for f in features]),
            'pos_input_ids': torch.stack([f['pos_input_ids'] for f in features]),
            'pos_attention_mask': torch.stack([f['pos_attention_mask'] for f in features]),
        }
        return batch


# ============ 自定义Trainer ============
class ContrastiveTrainer(Trainer):
    """自定义Trainer，处理对比学习的数据格式"""
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """计算损失"""
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


# ============ 主函数 ============
def main():
    # 设置NPU
    use_npu = setup_npu()
    
    # 设置随机种子
    set_seed(SEED)
    
    # 加载tokenizer
    print(f"正在加载模型: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    # 加载基础模型配置
    base_config = PretrainedConfig.from_pretrained(MODEL_PATH)
    
    # 创建对比学习模型
    model = BGEContrastiveModel(
        config=base_config,
        model_path=MODEL_PATH,
        temperature=TEMPERATURE
    )
    
    # 创建数据集
    train_dataset = ContrastiveDataset(
        data_path=DATA_PATH,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )
    
    # 设置训练参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        
        # 日志和保存
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        logging_strategy="steps",
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=3,
        
        # 其他设置
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        seed=SEED,
        
        # 报告
        report_to=["tensorboard"],
        
        # 设备（NPU会自动通过torch_npu处理）
        fp16=False,  # NPU建议关闭fp16，使用bf16或fp32
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        
        # 移除未使用的列
        remove_unused_columns=False,
    )
    
    # 创建 Data Collator
    data_collator = ContrastiveDataCollator()
    
    # 创建Trainer
    trainer = ContrastiveTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # 打印训练信息
    print("=" * 60)
    print("开始训练 BGE-M3 (InfoNCE Loss) - 使用 Transformers Trainer")
    print(f"训练样本: {len(train_dataset)}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"学习率: {LEARNING_RATE}")
    print(f"温度参数: {TEMPERATURE}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)
    
    # 开始训练
    trainer.train()
    
    # 保存最终模型
    final_model_path = os.path.join(OUTPUT_DIR, "final_model")
    model.encoder.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    print("\n" + "=" * 60)
    print("✓ 训练完成!")
    print(f"✓ 模型已保存到: {final_model_path}")
    print(f"✓ TensorBoard日志: {os.path.join(OUTPUT_DIR, 'logs')}")
    print("\n查看Loss曲线:")
    print(f"  tensorboard --logdir={os.path.join(OUTPUT_DIR, 'logs')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
