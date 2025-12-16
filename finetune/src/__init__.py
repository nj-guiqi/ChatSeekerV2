"""
BGE-M3 微调框架
==================

一个简洁、模块化的 Dense Retrieval 模型微调框架。

模块说明:
- config.py: 配置管理
- dataset.py: 数据集处理
- loss.py: 损失函数
- model.py: 模型定义
- trainer.py: 训练器
- utils.py: 工具函数

快速开始:
```python
from config import Config
from main_new import main_from_config

config = Config.from_yaml("config.yaml")
results = main_from_config(config)
```
"""

from .config import Config, get_default_config
from .model import DenseRetrievalModel, load_model_and_tokenizer
from .dataset import RetrievalDataset, create_dataloader
from .loss import get_loss_function, InfoNCELoss
from .trainer import Trainer
from .utils import set_seed, setup_logger

__all__ = [
    "Config",
    "get_default_config",
    "DenseRetrievalModel",
    "load_model_and_tokenizer",
    "RetrievalDataset",
    "create_dataloader",
    "get_loss_function",
    "InfoNCELoss",
    "Trainer",
    "set_seed",
    "setup_logger",
]

