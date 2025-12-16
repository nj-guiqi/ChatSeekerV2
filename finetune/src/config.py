"""
配置管理模块
支持从字典、YAML文件或命令行参数加载配置
"""
from dataclasses import dataclass, field
from typing import Optional, List
import yaml
import os


@dataclass
class ModelConfig:
    """模型相关配置"""
    model_name_or_path: str = "BAAI/bge-m3"
    pooling_method: str = "cls"  # cls, mean, last
    normalize_embeddings: bool = True
    

@dataclass
class DataConfig:
    """数据相关配置"""
    train_file: str = ""
    val_file: Optional[str] = None
    max_length: int = 512
    query_max_length: int = 256
    passage_max_length: int = 512


@dataclass
class TrainingConfig:
    """训练相关配置"""
    output_dir: str = "./output"
    
    # 基础训练参数
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    
    # Warm up 配置
    warmup_enabled: bool = True
    warmup_ratio: float = 0.1  # warmup 占总步数的比例
    warmup_steps: Optional[int] = None  # 如果设置，优先使用此值
    
    # LR Decay 配置
    lr_scheduler_type: str = "linear"  # linear, cosine, constant
    
    # 早停配置
    early_stopping_enabled: bool = True
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.0001
    
    # 梯度相关
    gradient_checkpointing: bool = False  # 梯度检查点（节省显存）
    gradient_clipping: Optional[float] = 1.0  # 梯度裁剪
    gradient_accumulation_steps: int = 1
    
    # 日志记录
    logging_steps: int = 10
    log_gradients: bool = False  # 是否记录梯度信息
    log_dir: str = "./logs"
    
    # 保存配置
    save_steps: int = 500
    save_total_limit: int = 3
    eval_steps: int = 100
    
    # 设备
    device: str = "cuda"
    fp16: bool = False
    
    # 损失函数配置
    temperature: float = 0.02  # InfoNCE温度参数
    loss_type: str = "infonce"  # infonce, triplet, cosine


@dataclass
class Config:
    """总配置类"""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """从YAML文件加载配置"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "Config":
        """从字典加载配置"""
        model_config = ModelConfig(**config_dict.get('model', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        return cls(model=model_config, data=data_config, training=training_config)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'training': self.training.__dict__
        }
    
    def save_yaml(self, yaml_path: str):
        """保存配置到YAML文件"""
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)


def get_default_config() -> Config:
    """获取默认配置"""
    return Config()

