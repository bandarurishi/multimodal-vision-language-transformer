"""
Multi-Modal Foundation Model Trainer and Optimization Engine.

Features:
- PyTorch Automatic Mixed Precision (AMP) for high GPU throughput
- Cosine Annealing with Linear Warmup learning rate schedule
- AdamW optimizer with decoupled weight decay
- Exponential Moving Average (EMA) model weights
- Gradient clipping & Gradient accumulation
- Multi-task training orchestration (Contrastive, MAE, VQA, Captioning).
"""

import math
import os
import time
from typing import Callable, Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.model_config import TrainingConfig
from src.engine.losses import (
    InfoNCELoss,
    MAEReconstructionLoss,
    CausalLanguageModelingLoss,
)
from src.models.foundation_model import MultiModalFoundationModel


class ExponentialMovingAverage:
    """Exponential Moving Average of model parameters for stabilization."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply_to(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name])


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Creates a learning rate scheduler with linear warmup and cosine decay."""

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class MultiModalTrainer:
    """Production MultiModal Trainer supporting multiple pretraining and fine-tuning regimes."""

    def __init__(
        self,
        model: MultiModalFoundationModel,
        config: Optional[TrainingConfig] = None,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
    ):
        self.config = config or TrainingConfig()
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        # Device determination
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self.model.to(self.device)

        # Loss Functions
        self.info_nce_loss = InfoNCELoss(label_smoothing=self.config.label_smoothing)
        self.mae_loss = MAEReconstructionLoss(norm_pix_loss=True)
        self.clm_loss = CausalLanguageModelingLoss(
            ignore_index=self.model.tokenizer.token2id[self.model.tokenizer.PAD_TOKEN],
            label_smoothing=self.config.label_smoothing,
        )

        # Optimizer: separate decay for weight matrices vs biases & norms
        self.optimizer = self._build_optimizer()

        # Mixed Precision Scaler
        use_cuda = self.device.type == "cuda"
        self.use_amp = self.config.use_amp and use_cuda
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Exponential Moving Average
        self.ema = ExponentialMovingAverage(self.model, decay=self.config.ema_decay)

        # History tracking
        self.history: List[Dict[str, float]] = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name or "pos_embed" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            optim_groups, lr=self.config.learning_rate, betas=(0.9, 0.98), eps=1e-8
        )

    def train_epoch(
        self,
        epoch: int,
        mode: str = "contrastive",
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        progress_callback: Optional[Callable[[Dict[str, float]], None]] = None,
    ) -> Dict[str, float]:
        """
        Train for a single epoch.
        Supported modes: 'contrastive', 'mae', 'vqa', 'caption', 'joint'
        """
        self.model.train()
        total_loss = 0.0
        step_count = 0
        epoch_metrics: Dict[str, float] = {}

        if self.train_dataloader is None:
            raise ValueError("train_dataloader must be provided for training.")

        pbar = tqdm(self.train_dataloader, desc=f"Epoch {epoch} [{mode.upper()}]")
        self.optimizer.zero_grad()

        for step, batch in enumerate(pbar):
            images = batch["image"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                if mode == "contrastive":
                    input_ids = batch["text_ids"].to(self.device)
                    outputs = self.model.forward_contrastive(images, input_ids)
                    loss = outputs["loss"]
                    loss_dict = {
                        "loss": loss.item(),
                        "loss_i2t": outputs["loss_i2t"].item(),
                        "acc_i2t": outputs["acc_i2t"].item(),
                    }

                elif mode == "mae":
                    outputs = self.model.forward_mae(images)
                    loss = outputs["loss"]
                    loss_dict = {"loss": loss.item()}

                elif mode == "vqa":
                    question_ids = batch["question_ids"].to(self.device)
                    answer_ids = batch["answer_ids"].to(self.device)
                    outputs = self.model.forward_vqa(images, question_ids, answer_ids)
                    loss = outputs["loss"]
                    loss_dict = {"loss": loss.item()}

                elif mode == "caption":
                    caption_ids = batch["caption_ids"].to(self.device)
                    outputs = self.model.forward_caption(images, caption_ids)
                    loss = outputs["loss"]
                    loss_dict = {"loss": loss.item()}

                else:  # Joint Multitask
                    # Composite loss: Contrastive + MAE + Captioning
                    input_ids = batch.get("text_ids", batch.get("caption_ids")).to(self.device)
                    out_c = self.model.forward_contrastive(images, input_ids)
                    out_mae = self.model.forward_mae(images)
                    loss = out_c["loss"] + 0.5 * out_mae["loss"]
                    loss_dict = {
                        "loss": loss.item(),
                        "loss_c": out_c["loss"].item(),
                        "loss_mae": out_mae["loss"].item(),
                    }

                # Normalize loss for gradient accumulation
                loss = loss / self.config.gradient_accumulation_steps

            # Backward pass with AMP
            self.scaler.scale(loss).backward()

            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                if lr_scheduler is not None:
                    lr_scheduler.step()

                self.ema.update(self.model)

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            step_count += 1

            for k, v in loss_dict.items():
                epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

            pbar.set_postfix({k: f"{v:.4f}" for k, v in loss_dict.items()})

            if progress_callback is not None and step % 10 == 0:
                progress_callback(loss_dict)

        avg_metrics = {k: v / max(1, step_count) for k, v in epoch_metrics.items()}
        avg_metrics["epoch"] = epoch
        avg_metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        return avg_metrics

    def fit(
        self,
        epochs: int = 5,
        mode: str = "contrastive",
        save_dir: str = "models/checkpoints",
        progress_callback: Optional[Callable[[Dict[str, float]], None]] = None,
    ) -> List[Dict[str, float]]:
        """Run full training loop over specified epochs."""
        os.makedirs(save_dir, exist_ok=True)
        total_steps = epochs * len(self.train_dataloader) if self.train_dataloader else epochs * 10
        warmup_steps = self.config.warmup_epochs * (
            len(self.train_dataloader) if self.train_dataloader else 10
        )

        scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        print(f"\n[*] Starting MultiModal Training [{mode.upper()}] on {self.device}...")
        for ep in range(1, epochs + 1):
            t0 = time.time()
            metrics = self.train_epoch(
                ep, mode=mode, lr_scheduler=scheduler, progress_callback=progress_callback
            )
            elapsed = time.time() - t0
            metrics["epoch_time_seconds"] = elapsed
            self.history.append(metrics)
            print(f"[+] Epoch {ep}/{epochs} Finished in {elapsed:.2f}s | Metrics: {metrics}")

            # Save checkpoint
            ckpt_path = os.path.join(save_dir, f"checkpoint_{mode}_epoch_{ep}.pt")
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "metrics": metrics,
                    "config": self.model.config,
                },
                ckpt_path,
            )

        return self.history
