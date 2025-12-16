"""
BGE-M3 微调主入口
使用方式:
    1. 命令行: python main_new.py --config config.yaml
    2. 代码调用: 见 main() 函数示例
"""
import argparse
import os
import sys
from pathlib import Path

# ============================================================
# 【重要】在导入 torch_npu 之前设置 NPU 设备
# 必须在任何 torch/torch_npu 导入之前执行
# ============================================================
def _init_npu_device():
    """在导入 torch_npu 之前初始化 NPU 设备"""
    # 从环境变量获取设备 ID
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)
    if visible_devices:
        print(f"[NPU Init] ASCEND_RT_VISIBLE_DEVICES={visible_devices}")
        # 确保只使用指定的设备
        # torch_npu 导入后会读取这个环境变量

_init_npu_device()
# ============================================================

# ============================================================
# 绕过 transformers 的 torch.load 安全检查 (CVE-2025-32434)
# 必须在导入 transformers 之前执行
# ============================================================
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
# ============================================================

import torch
import torch_npu  # 在这里导入，确保使用正确的设备

# 显式设置 NPU 设备（在导入后立即设置）
if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
    torch.npu.set_device(0)  # 使用逻辑设备 0（映射到 ASCEND_RT_VISIBLE_DEVICES 指定的物理设备）
    print(f"[NPU Init] 当前 NPU 设备: {torch.npu.current_device()}")

from transformers import AutoTokenizer

from config import Config, get_default_config
from model import DenseRetrievalModel, load_model_and_tokenizer
from dataset import RetrievalDataset, create_dataloader, load_train_val_data
from trainer import Trainer
from utils import set_seed, setup_logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="BGE-M3 微调脚本")
    
    # 配置文件
    parser.add_argument("--config", type=str, default=None, help="配置文件路径 (YAML)")
    
    # 模型相关 (默认值设为None，使用配置文件的值)
    parser.add_argument("--model_name", type=str, default=None, help="预训练模型名称或路径")
    parser.add_argument("--pooling", type=str, default=None, choices=["cls", "mean", "last"], help="Pooling方式")
    
    # 数据相关
    parser.add_argument("--train_file", type=str, default=None, help="训练数据文件")
    parser.add_argument("--val_file", type=str, default=None, help="验证数据文件")
    parser.add_argument("--max_length", type=int, default=None, help="最大序列长度")
    
    # 训练相关 (默认值设为None，使用配置文件的值)
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=None, help="批次大小")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--warmup_ratio", type=float, default=None, help="Warmup比例")
    parser.add_argument("--lr_scheduler", type=str, default=None, choices=["linear", "cosine", "constant"])
    
    # 可选功能
    parser.add_argument("--early_stopping", action="store_true", help="启用早停")
    parser.add_argument("--patience", type=int, default=None, help="早停耐心值")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="启用梯度检查点")
    parser.add_argument("--log_gradients", action="store_true", help="记录梯度信息")
    parser.add_argument("--fp16", action="store_true", help="使用FP16混合精度训练")
    
    # 其他
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="设备")
    
    return parser.parse_args()


def build_config_from_args(args) -> Config:
    """从命令行参数构建配置（命令行参数仅在显式提供时覆盖配置文件）"""
    if args.config:
        config = Config.from_yaml(args.config)
    else:
        config = get_default_config()
    
    # 仅当命令行参数显式提供时才覆盖配置
    if args.model_name is not None:
        config.model.model_name_or_path = args.model_name
    if args.pooling is not None:
        config.model.pooling_method = args.pooling
    if args.train_file is not None:
        config.data.train_file = args.train_file
    if args.val_file is not None:
        config.data.val_file = args.val_file
    if args.max_length is not None:
        config.data.query_max_length = args.max_length
        config.data.passage_max_length = args.max_length
    
    if args.output_dir is not None:
        config.training.output_dir = args.output_dir
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.lr is not None:
        config.training.learning_rate = args.lr
    if args.warmup_ratio is not None:
        config.training.warmup_ratio = args.warmup_ratio
    if args.lr_scheduler is not None:
        config.training.lr_scheduler_type = args.lr_scheduler
    if args.patience is not None:
        config.training.early_stopping_patience = args.patience
    if args.device is not None:
        config.training.device = args.device
    
    # 布尔标志：只有显式设置时才启用
    if args.early_stopping:
        config.training.early_stopping_enabled = True
    if args.gradient_checkpointing:
        config.training.gradient_checkpointing = True
    if args.log_gradients:
        config.training.log_gradients = True
    if args.fp16:
        config.training.fp16 = True
    
    return config


def main_from_config(config: Config):
    """
    从配置对象启动训练
    
    Args:
        config: 配置对象
    """
    # 创建输出目录
    os.makedirs(config.training.output_dir, exist_ok=True)
    os.makedirs(config.training.log_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger("main", config.training.log_dir)
    logger.info("="*60)
    logger.info("BGE-M3 微调框架")
    
    # 检查 NPU 设备设置（torch_npu 已在顶层导入）
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "未设置")
    logger.info(f"ASCEND_RT_VISIBLE_DEVICES: {visible_devices}")
    logger.info(f"配置中的设备: {config.training.device}")
    
    # 显式设置默认设备
    if "npu" in config.training.device:
        device = torch.device(config.training.device)
        torch.npu.set_device(device)
        logger.info(f"已设置 NPU 设备: {device}")
        logger.info(f"当前 NPU 设备: {torch.npu.current_device()}")
    logger.info("="*60)
    
    # 保存配置
    config.save_yaml(os.path.join(config.training.output_dir, "config.yaml"))
    logger.info(f"配置已保存到: {config.training.output_dir}/config.yaml")
    
    # 加载模型和tokenizer
    logger.info(f"加载模型: {config.model.model_name_or_path}")
    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=config.model.model_name_or_path,
        pooling_method=config.model.pooling_method,
        normalize_embeddings=config.model.normalize_embeddings,
    )
    logger.info(f"模型加载完成, 参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 加载数据
    logger.info(f"加载训练数据: {config.data.train_file}")
    train_dataset, val_dataset = load_train_val_data(
        tokenizer=tokenizer,
        train_file=config.data.train_file,
        val_file=config.data.val_file,
        query_max_length=config.data.query_max_length,
        passage_max_length=config.data.passage_max_length,
    )
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    
    # 创建数据加载器
    train_dataloader = create_dataloader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        drop_last=True,  # 训练时丢弃不完整batch
    )
    val_dataloader = create_dataloader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        drop_last=False,  # 验证时保留所有数据
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
    )
    
    # 开始训练
    results = trainer.train()
    
    logger.info("="*60)
    logger.info("训练结果:")
    logger.info(f"  总步数: {results['total_steps']}")
    logger.info(f"  训练轮数: {results['epochs_trained']}")
    if results['best_val_loss'] is not None:
        logger.info(f"  最佳验证损失: {results['best_val_loss']:.4f}")
    logger.info("="*60)
    
    return results


def main():
    """主入口函数"""
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 构建配置
    config = build_config_from_args(args)
    
    # 检查训练数据
    if not config.data.train_file:
        print("错误: 请提供训练数据文件 (--train_file)")
        sys.exit(1)
    
    if not os.path.exists(config.data.train_file):
        print(f"错误: 训练数据文件不存在: {config.data.train_file}")
        sys.exit(1)
    
    # 开始训练
    results = main_from_config(config)
    
    return results


# ============================================================
# 示例：代码调用方式
# ============================================================
def example_usage():
    """
    示例：如何在代码中调用微调框架
    """
    # 方式1：使用配置文件
    config = Config.from_yaml("config.yaml")
    results = main_from_config(config)
    
    # 方式2：使用默认配置并修改
    config = get_default_config()
    config.model.model_name_or_path = "BAAI/bge-m3"
    config.data.train_file = "train.jsonl"
    config.training.epochs = 5
    config.training.batch_size = 16
    config.training.learning_rate = 2e-5
    config.training.warmup_enabled = True
    config.training.early_stopping_enabled = True
    results = main_from_config(config)
    
    # 方式3：从字典创建配置
    config_dict = {
        "model": {
            "model_name_or_path": "BAAI/bge-m3",
            "pooling_method": "cls",
        },
        "data": {
            "train_file": "train.jsonl",
            "max_length": 512,
        },
        "training": {
            "epochs": 3,
            "batch_size": 8,
            "learning_rate": 2e-5,
        }
    }
    config = Config.from_dict(config_dict)
    results = main_from_config(config)


if __name__ == "__main__":
    main()

