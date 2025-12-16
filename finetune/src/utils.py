"""
工具模块
包含日志记录、指标计算、早停等工具类
"""
import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import defaultdict
import torch
# torch_npu 已在 main_new.py 中导入和初始化

def setup_logger(
    name: str,
    log_dir: str,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志器名称
        log_dir: 日志目录
        level: 日志级别
        
    Returns:
        配置好的Logger
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重复添加handler
    if logger.handlers:
        return logger
    
    # 文件handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"{name}_{timestamp}.log"),
        encoding='utf-8'
    )
    file_handler.setLevel(level)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # 格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


class MetricsLogger:
    """
    训练指标记录器
    记录loss、学习率、梯度等信息
    """
    
    def __init__(self, log_dir: str, name: str = "metrics"):
        """
        Args:
            log_dir: 日志目录
            name: 记录器名称
        """
        self.log_dir = log_dir
        self.name = name
        os.makedirs(log_dir, exist_ok=True)
        
        # 指标存储
        self.metrics: Dict[str, List[Dict]] = defaultdict(list)
        
        # 日志文件路径
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.json_path = os.path.join(log_dir, f"{name}_{timestamp}.json")
        self.csv_path = os.path.join(log_dir, f"{name}_{timestamp}.csv")
    
    def log(
        self,
        step: int,
        epoch: int,
        metrics: Dict[str, float],
        phase: str = "train",
    ):
        """
        记录指标
        
        Args:
            step: 当前步数
            epoch: 当前epoch
            metrics: 指标字典
            phase: 训练阶段 (train/val)
        """
        record = {
            "step": step,
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        self.metrics[phase].append(record)
    
    def log_gradients(
        self,
        step: int,
        model: torch.nn.Module,
        prefix: str = "",
    ):
        """
        记录梯度信息
        
        Args:
            step: 当前步数
            model: 模型
            prefix: 参数名前缀
        """
        grad_info = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad = param.grad
                grad_info[f"{prefix}{name}"] = {
                    "mean": grad.mean().item(),
                    "std": grad.std().item(),
                    "max": grad.max().item(),
                    "min": grad.min().item(),
                    "norm": grad.norm().item(),
                }
        
        self.metrics["gradients"].append({
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "gradients": grad_info
        })
    
    def save(self):
        """保存指标到文件"""
        # 保存JSON格式
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump(dict(self.metrics), f, indent=2, ensure_ascii=False)
        
        # 保存CSV格式（仅训练和验证指标）
        if "train" in self.metrics or "val" in self.metrics:
            import csv
            all_records = []
            for phase in ["train", "val"]:
                for record in self.metrics.get(phase, []):
                    record["phase"] = phase
                    all_records.append(record)
            
            if all_records:
                # 获取所有字段
                all_keys = set()
                for record in all_records:
                    all_keys.update(record.keys())
                all_keys = sorted(all_keys)
                
                with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=all_keys)
                    writer.writeheader()
                    writer.writerows(all_records)
    
    def get_latest(self, phase: str = "train") -> Optional[Dict]:
        """获取最新记录"""
        records = self.metrics.get(phase, [])
        return records[-1] if records else None
    
    def get_history(self, phase: str = "train", key: str = "loss") -> List[float]:
        """获取某个指标的历史值"""
        return [r.get(key, 0) for r in self.metrics.get(phase, []) if key in r]


class EarlyStopping:
    """
    早停机制
    当验证指标在一定轮数内没有改善时停止训练
    """
    
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0001,
        mode: str = "min",
        verbose: bool = True,
    ):
        """
        Args:
            patience: 容忍的轮数
            min_delta: 最小改善幅度
            mode: "min" 表示指标越小越好，"max" 表示指标越大越好
            verbose: 是否打印信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        self.best_epoch = 0
    
    def __call__(self, score: float, epoch: int) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前验证指标
            epoch: 当前epoch
            
        Returns:
            是否应该停止训练
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        # 判断是否有改善
        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                print(f"[EarlyStopping] 指标改善: {score:.6f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] 无改善 ({self.counter}/{self.patience})")
            
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print(f"[EarlyStopping] 触发早停，最佳epoch: {self.best_epoch}, 最佳分数: {self.best_score:.6f}")
        
        return self.should_stop
    
    def reset(self):
        """重置状态"""
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        self.best_epoch = 0


class CheckpointManager:
    """
    检查点管理器
    管理模型保存，支持保留最近N个检查点
    """
    
    def __init__(
        self,
        output_dir: str,
        max_checkpoints: int = 3,
    ):
        """
        Args:
            output_dir: 输出目录
            max_checkpoints: 最多保留的检查点数量
        """
        self.output_dir = output_dir
        self.max_checkpoints = max_checkpoints
        self.checkpoints: List[str] = []
        
        os.makedirs(output_dir, exist_ok=True)
    
    def save(
        self,
        model: torch.nn.Module,
        tokenizer,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler = None,
    ) -> str:
        """
        保存检查点
        
        Args:
            model: 模型
            tokenizer: tokenizer
            epoch: 当前epoch
            step: 当前步数
            metrics: 指标
            optimizer: 优化器（可选）
            scheduler: 学习率调度器（可选）
            
        Returns:
            检查点路径
        """
        checkpoint_dir = os.path.join(
            self.output_dir,
            f"checkpoint-epoch{epoch}-step{step}"
        )
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 保存模型
        if hasattr(model, 'save_pretrained'):
            model.save_pretrained(checkpoint_dir)
        else:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'model.pt'))
        
        # 保存tokenizer
        if tokenizer is not None:
            tokenizer.save_pretrained(checkpoint_dir)
        
        # 保存训练状态
        training_state = {
            'epoch': epoch,
            'step': step,
            'metrics': metrics,
        }
        if optimizer is not None:
            training_state['optimizer'] = optimizer.state_dict()
        if scheduler is not None:
            training_state['scheduler'] = scheduler.state_dict()
        
        torch.save(training_state, os.path.join(checkpoint_dir, 'training_state.pt'))
        
        # 保存指标
        with open(os.path.join(checkpoint_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # 管理检查点数量
        self.checkpoints.append(checkpoint_dir)
        if len(self.checkpoints) > self.max_checkpoints:
            old_checkpoint = self.checkpoints.pop(0)
            self._remove_checkpoint(old_checkpoint)
        
        return checkpoint_dir
    
    def _remove_checkpoint(self, checkpoint_dir: str):
        """删除检查点"""
        import shutil
        if os.path.exists(checkpoint_dir):
            shutil.rmtree(checkpoint_dir)
    
    def get_best_checkpoint(self, metric_key: str = "val_loss", mode: str = "min") -> Optional[str]:
        """
        获取最佳检查点
        
        Args:
            metric_key: 用于比较的指标
            mode: "min" 或 "max"
            
        Returns:
            最佳检查点路径
        """
        best_checkpoint = None
        best_value = float('inf') if mode == "min" else float('-inf')
        
        for checkpoint_dir in self.checkpoints:
            metrics_path = os.path.join(checkpoint_dir, 'metrics.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
                value = metrics.get(metric_key, best_value)
                
                if mode == "min" and value < best_value:
                    best_value = value
                    best_checkpoint = checkpoint_dir
                elif mode == "max" and value > best_value:
                    best_value = value
                    best_checkpoint = checkpoint_dir
        
        return best_checkpoint


def set_seed(seed: int):
    """设置随机种子"""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

