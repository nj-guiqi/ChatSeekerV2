"""
训练器模块
封装完整的训练流程，支持多种训练策略
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    SequentialLR,
    ConstantLR,
)
from typing import Optional, Dict, Callable, Any
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
# torch_npu 已在 main_new.py 中导入和初始化

from config import Config, TrainingConfig
from model import DenseRetrievalModel
from loss import get_loss_function
from utils import (
    MetricsLogger,
    EarlyStopping,
    CheckpointManager,
    setup_logger,
)


class Trainer:
    """
    Dense Retrieval 模型训练器
    
    支持的功能:
    - Warmup + LR Decay
    - 早停 (Early Stopping)
    - 梯度检查点 (Gradient Checkpointing)
    - 梯度裁剪 (Gradient Clipping)
    - 梯度累积 (Gradient Accumulation)
    - Loss 和梯度日志记录
    - 混合精度训练 (FP16)
    """
    
    def __init__(
        self,
        model: DenseRetrievalModel,
        tokenizer,
        config: Config,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
    ):
        """
        Args:
            model: DenseRetrievalModel模型
            tokenizer: tokenizer
            config: 配置对象
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器（可选）
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.train_config = config.training
        
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        # 日志记录器（需要最先初始化，供其他方法使用）
        self.logger = setup_logger("trainer", self.train_config.log_dir)
        self.metrics_logger = MetricsLogger(self.train_config.log_dir)
        
        # 设备
        self.device = torch.device(self.train_config.device)
        self.model.to(self.device)
        
        # 梯度检查点
        if self.train_config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        # 损失函数
        self.loss_fn = get_loss_function(
            self.train_config.loss_type,
            temperature=self.train_config.temperature,
        )
        
        # 优化器
        self.optimizer = self._create_optimizer()
        
        # 学习率调度器
        self.scheduler = self._create_scheduler()
        
        # 早停
        self.early_stopping = None
        if self.train_config.early_stopping_enabled and val_dataloader is not None:
            self.early_stopping = EarlyStopping(
                patience=self.train_config.early_stopping_patience,
                min_delta=self.train_config.early_stopping_min_delta,
                mode="min",
                verbose=True,
            )
        
        # 检查点管理器
        self.checkpoint_manager = CheckpointManager(
            self.train_config.output_dir,
            max_checkpoints=self.train_config.save_total_limit,
        )
        
        # 混合精度
        self.scaler = None
        if self.train_config.fp16:
            self.scaler = torch.cuda.amp.GradScaler()
        
        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """创建优化器"""
        # 分离需要weight decay的参数
        no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': self.train_config.weight_decay,
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
            },
        ]
        
        return AdamW(
            optimizer_grouped_parameters,
            lr=self.train_config.learning_rate,
        )
    
    def _create_scheduler(self):
        """创建学习率调度器（支持warmup + decay）"""
        # 计算总步数
        total_steps = len(self.train_dataloader) * self.train_config.epochs
        total_steps = total_steps // self.train_config.gradient_accumulation_steps
        
        # 计算warmup步数
        if self.train_config.warmup_steps is not None:
            warmup_steps = self.train_config.warmup_steps
        else:
            warmup_steps = int(total_steps * self.train_config.warmup_ratio)
        
        decay_steps = total_steps - warmup_steps
        
        if not self.train_config.warmup_enabled:
            warmup_steps = 0
        
        self.logger.info(f"总训练步数: {total_steps}, Warmup步数: {warmup_steps}")
        
        # 创建调度器
        if self.train_config.lr_scheduler_type == "linear":
            if warmup_steps > 0:
                # Warmup scheduler
                warmup_scheduler = LinearLR(
                    self.optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=warmup_steps,
                )
                # Decay scheduler
                decay_scheduler = LinearLR(
                    self.optimizer,
                    start_factor=1.0,
                    end_factor=0.0,
                    total_iters=decay_steps,
                )
                # 组合
                scheduler = SequentialLR(
                    self.optimizer,
                    schedulers=[warmup_scheduler, decay_scheduler],
                    milestones=[warmup_steps],
                )
            else:
                scheduler = LinearLR(
                    self.optimizer,
                    start_factor=1.0,
                    end_factor=0.0,
                    total_iters=total_steps,
                )
        
        elif self.train_config.lr_scheduler_type == "cosine":
            if warmup_steps > 0:
                warmup_scheduler = LinearLR(
                    self.optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=warmup_steps,
                )
                decay_scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=decay_steps,
                )
                scheduler = SequentialLR(
                    self.optimizer,
                    schedulers=[warmup_scheduler, decay_scheduler],
                    milestones=[warmup_steps],
                )
            else:
                scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=total_steps,
                )
        
        elif self.train_config.lr_scheduler_type == "constant":
            if warmup_steps > 0:
                warmup_scheduler = LinearLR(
                    self.optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=warmup_steps,
                )
                constant_scheduler = ConstantLR(
                    self.optimizer,
                    factor=1.0,
                    total_iters=decay_steps,
                )
                scheduler = SequentialLR(
                    self.optimizer,
                    schedulers=[warmup_scheduler, constant_scheduler],
                    milestones=[warmup_steps],
                )
            else:
                scheduler = ConstantLR(
                    self.optimizer,
                    factor=1.0,
                    total_iters=total_steps,
                )
        else:
            raise ValueError(f"不支持的调度器类型: {self.train_config.lr_scheduler_type}")
        
        return scheduler
    
    def _train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            batch: 数据批次
            
        Returns:
            损失和指标字典
        """
        # 移动数据到设备
        query_input_ids = batch["query_input_ids"].to(self.device)
        query_attention_mask = batch["query_attention_mask"].to(self.device)
        pos_input_ids = batch["pos_input_ids"].to(self.device)
        pos_attention_mask = batch["pos_attention_mask"].to(self.device)
        
        # 检查是否有负样本
        neg_embeddings = None
        if "neg_input_ids" in batch:
            neg_input_ids = batch["neg_input_ids"].to(self.device)
            neg_attention_mask = batch["neg_attention_mask"].to(self.device)
        
        # 混合精度训练
        if self.scaler is not None:
            with torch.cuda.amp.autocast():
                # 编码
                query_embeddings = self.model(query_input_ids, query_attention_mask)
                pos_embeddings = self.model(pos_input_ids, pos_attention_mask)
                
                if "neg_input_ids" in batch:
                    neg_embeddings = self.model(neg_input_ids, neg_attention_mask)
                
                # 计算损失
                loss = self.loss_fn(query_embeddings, pos_embeddings, neg_embeddings)
        else:
            # 编码
            query_embeddings = self.model(query_input_ids, query_attention_mask)
            pos_embeddings = self.model(pos_input_ids, pos_attention_mask)
            
            if "neg_input_ids" in batch:
                neg_embeddings = self.model(neg_input_ids, neg_attention_mask)
            
            # 计算损失
            loss = self.loss_fn(query_embeddings, pos_embeddings, neg_embeddings)
        
        # 梯度累积
        loss = loss / self.train_config.gradient_accumulation_steps
        
        return {"loss": loss}
    
    def _backward_step(self, loss: torch.Tensor):
        """
        反向传播
        
        Args:
            loss: 损失值
        """
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
    
    def _optimizer_step(self):
        """优化器步骤"""
        # 梯度裁剪
        if self.train_config.gradient_clipping is not None:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.train_config.gradient_clipping,
            )
        
        # 优化器更新
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        # 学习率调度
        self.scheduler.step()
        
        # 清零梯度
        self.optimizer.zero_grad()
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            epoch: 当前epoch
            
        Returns:
            epoch平均指标
        """
        self.model.train()
        self.current_epoch = epoch
        
        total_loss = 0.0
        num_batches = 0
        accumulation_counter = 0
        
        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {epoch}",
            leave=True,
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # 前向传播
            step_output = self._train_step(batch)
            loss = step_output["loss"]
            
            # 反向传播
            self._backward_step(loss)
            
            accumulation_counter += 1
            
            # 梯度累积完成后更新
            if accumulation_counter >= self.train_config.gradient_accumulation_steps:
                self._optimizer_step()
                accumulation_counter = 0
                self.global_step += 1
                
                # 记录梯度信息
                if self.train_config.log_gradients:
                    self.metrics_logger.log_gradients(self.global_step, self.model)
            
            # 累计损失
            total_loss += loss.item() * self.train_config.gradient_accumulation_steps
            num_batches += 1
            
            # 更新进度条
            current_lr = self.scheduler.get_last_lr()[0]
            progress_bar.set_postfix({
                "loss": f"{loss.item() * self.train_config.gradient_accumulation_steps:.4f}",
                "lr": f"{current_lr:.2e}",
            })
            
            # 日志记录
            if self.global_step % self.train_config.logging_steps == 0:
                self.metrics_logger.log(
                    step=self.global_step,
                    epoch=epoch,
                    metrics={
                        "loss": loss.item() * self.train_config.gradient_accumulation_steps,
                        "learning_rate": current_lr,
                    },
                    phase="train",
                )
            
            # 保存检查点（在save_steps时保存，并先进行验证获取val_loss）
            if self.global_step % self.train_config.save_steps == 0 and self.global_step > 0:
                current_train_loss = total_loss / num_batches
                
                # 如果有验证集，先进行验证
                val_loss = None
                if self.val_dataloader is not None:
                    val_metrics = self.evaluate()
                    val_loss = val_metrics.get("val_loss")
                    self.model.train()  # 切回训练模式
                    
                    # 早停检查
                    if self.early_stopping is not None:
                        if self.early_stopping(val_loss, epoch):
                            self.logger.info("早停触发，停止训练")
                            return {"train_loss": current_train_loss, "early_stopped": True}
                
                # 保存检查点
                self._save_checkpoint(
                    epoch=epoch,
                    train_loss=current_train_loss,
                    val_loss=val_loss,
                )
            
            # 单独的验证步骤（在非保存步时进行验证）
            elif (self.val_dataloader is not None and 
                  self.global_step % self.train_config.eval_steps == 0 and 
                  self.global_step > 0):
                val_metrics = self.evaluate()
                self.model.train()  # 切回训练模式
                
                # 早停检查
                if self.early_stopping is not None:
                    if self.early_stopping(val_metrics["val_loss"], epoch):
                        self.logger.info("早停触发，停止训练")
                        return {"train_loss": total_loss / num_batches, "early_stopped": True}
        
        avg_loss = total_loss / num_batches
        self.logger.info(f"Epoch {epoch} 完成, 平均损失: {avg_loss:.4f}")
        
        return {"train_loss": avg_loss}
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """
        验证模型
        
        Returns:
            验证指标
        """
        if self.val_dataloader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(self.val_dataloader, desc="Evaluating", leave=False):
            # 移动数据到设备
            query_input_ids = batch["query_input_ids"].to(self.device)
            query_attention_mask = batch["query_attention_mask"].to(self.device)
            pos_input_ids = batch["pos_input_ids"].to(self.device)
            pos_attention_mask = batch["pos_attention_mask"].to(self.device)
            
            # 编码
            query_embeddings = self.model(query_input_ids, query_attention_mask)
            pos_embeddings = self.model(pos_input_ids, pos_attention_mask)
            
            # 负样本
            neg_embeddings = None
            if "neg_input_ids" in batch:
                neg_input_ids = batch["neg_input_ids"].to(self.device)
                neg_attention_mask = batch["neg_attention_mask"].to(self.device)
                neg_embeddings = self.model(neg_input_ids, neg_attention_mask)
            
            # 计算损失
            loss = self.loss_fn(query_embeddings, pos_embeddings, neg_embeddings)
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / (num_batches + 1e-5)
        
        # 记录验证指标
        self.metrics_logger.log(
            step=self.global_step,
            epoch=self.current_epoch,
            metrics={"val_loss": avg_loss},
            phase="val",
        )
        
        self.logger.info(f"验证损失: {avg_loss:.4f}")
        
        return {"val_loss": avg_loss}
    
    def _save_checkpoint(
        self, 
        epoch: int, 
        train_loss: float, 
        val_loss: Optional[float] = None,
        save_optimizer: bool = True,
    ):
        """
        保存检查点
        命名格式: {model_name}_checkpoint/{step}_{lr}_{train_loss}_{valid_loss}_{time}
        
        Args:
            epoch: 当前epoch
            train_loss: 训练损失
            val_loss: 验证损失（可选）
            save_optimizer: 是否保存优化器状态
        """
        # 获取模型名称（从路径中提取）
        model_name = Path(self.config.model.model_name_or_path).name
        
        # 获取当前学习率
        current_lr = self.scheduler.get_last_lr()[0]
        
        # 格式化数值
        lr_str = f"{current_lr:.2e}".replace(".", "p").replace("-", "m").replace("+", "")
        train_loss_str = f"{train_loss:.4f}".replace(".", "p")
        val_loss_str = f"{val_loss:.4f}".replace(".", "p") if val_loss is not None else "none"
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 构建检查点目录名
        # 格式: {model_name}_checkpoint/{step}_{lr}_{train_loss}_{valid_loss}_{time}
        checkpoint_name = f"{self.global_step}_{lr_str}_{train_loss_str}_{val_loss_str}_{time_str}"
        checkpoint_base_dir = os.path.join(
            self.train_config.output_dir, 
            f"{model_name}_checkpoint"
        )
        checkpoint_dir = os.path.join(checkpoint_base_dir, checkpoint_name)
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 保存模型
        self.model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)
        self._copy_extra_tokenizer_files(checkpoint_dir)
        
        # 保存训练状态
        training_state = {
            'epoch': epoch,
            'step': self.global_step,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'learning_rate': current_lr,
        }
        if save_optimizer:
            training_state['optimizer'] = self.optimizer.state_dict()
            training_state['scheduler'] = self.scheduler.state_dict()
        
        torch.save(training_state, os.path.join(checkpoint_dir, 'training_state.pt'))
        
        # 保存指标到json
        import json
        metrics = {
            'step': self.global_step,
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'learning_rate': current_lr,
            'timestamp': time_str,
        }
        with open(os.path.join(checkpoint_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"检查点已保存: {checkpoint_dir}")
        
        # 管理检查点数量
        self._cleanup_old_checkpoints(checkpoint_base_dir)
        
        return checkpoint_dir
    
    def _cleanup_old_checkpoints(self, checkpoint_base_dir: str):
        """
        清理旧的检查点，只保留最新的N个
        
        Args:
            checkpoint_base_dir: 检查点基础目录
        """
        if not os.path.exists(checkpoint_base_dir):
            return
        
        # 获取所有检查点目录
        checkpoints = []
        for name in os.listdir(checkpoint_base_dir):
            path = os.path.join(checkpoint_base_dir, name)
            if os.path.isdir(path):
                # 获取修改时间
                mtime = os.path.getmtime(path)
                checkpoints.append((path, mtime))
        
        # 按修改时间排序（最新的在前）
        checkpoints.sort(key=lambda x: x[1], reverse=True)
        
        # 删除超出限制的检查点
        max_checkpoints = self.train_config.save_total_limit
        if len(checkpoints) > max_checkpoints:
            import shutil
            for path, _ in checkpoints[max_checkpoints:]:
                shutil.rmtree(path)
                self.logger.info(f"已删除旧检查点: {path}")
    
    def train(self) -> Dict[str, Any]:
        """
        完整训练流程
        
        Returns:
            训练结果
        """
        self.logger.info("="*50)
        self.logger.info("开始训练")
        self.logger.info(f"训练配置: {self.train_config}")
        self.logger.info("="*50)
        
        best_val_loss = float('inf')
        
        for epoch in range(self.train_config.epochs):
            # 训练一个epoch
            train_metrics = self.train_epoch(epoch)
            
            # 检查是否早停
            if train_metrics.get("early_stopped", False):
                break
            
            # epoch结束后验证
            val_loss = None
            if self.val_dataloader is not None:
                val_metrics = self.evaluate()
                val_loss = val_metrics["val_loss"]
                
                # 保存最佳模型
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self._save_best_model()
                
                # 早停检查
                if self.early_stopping is not None:
                    if self.early_stopping(val_loss, epoch):
                        self.logger.info("早停触发，停止训练")
                        break
            
            # 保存每个epoch的检查点
            self._save_checkpoint(
                epoch=epoch,
                train_loss=train_metrics["train_loss"],
                val_loss=val_loss,
            )
        
        # 保存最终模型
        self._save_final_model()
        
        # 保存指标
        self.metrics_logger.save()
        
        self.logger.info("="*50)
        self.logger.info("训练完成")
        self.logger.info("="*50)
        
        return {
            "best_val_loss": best_val_loss if self.val_dataloader else None,
            "total_steps": self.global_step,
            "epochs_trained": self.current_epoch + 1,
        }
    
    def _copy_extra_tokenizer_files(self, output_dir: str):
        """复制额外的 tokenizer 文件（如 sentencepiece.bpe.model）"""
        import shutil
        
        # 获取原模型路径
        original_model_path = self.config.model.model_name_or_path
        
        # 需要复制的额外文件
        extra_files = ['sentencepiece.bpe.model', 'spiece.model']
        
        for filename in extra_files:
            src_path = os.path.join(original_model_path, filename)
            dst_path = os.path.join(output_dir, filename)
            if os.path.exists(src_path) and not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
                self.logger.info(f"已复制: {filename}")
    
    def _save_best_model(self):
        """保存最佳模型"""
        best_model_dir = os.path.join(self.train_config.output_dir, "best_model")
        self.model.save_pretrained(best_model_dir)
        self.tokenizer.save_pretrained(best_model_dir)
        self._copy_extra_tokenizer_files(best_model_dir)
        self.logger.info(f"最佳模型已保存: {best_model_dir}")
    
    def _save_final_model(self):
        """保存最终模型"""
        final_model_dir = os.path.join(self.train_config.output_dir, "final_model")
        self.model.save_pretrained(final_model_dir)
        self.tokenizer.save_pretrained(final_model_dir)
        self._copy_extra_tokenizer_files(final_model_dir)
        self.logger.info(f"最终模型已保存: {final_model_dir}")

