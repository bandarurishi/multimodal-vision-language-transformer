"""
Unit Tests for Losses, LoRA PEFT, and Training Engine.
"""

import pytest
import torch

from config.model_config import LoRAConfig, TrainingConfig
from src.data.dataset import build_dataloaders
from src.engine.losses import (
    CausalLanguageModelingLoss,
    InfoNCELoss,
    MAEReconstructionLoss,
)
from src.engine.trainer import MultiModalTrainer
from src.models.peft_lora import (
    apply_lora_to_model,
    get_trainable_parameters_summary,
    merge_lora_weights,
)
from src.models.zoo import get_tiny_config
from src.models.foundation_model import MultiModalFoundationModel


def test_infonce_loss():
    loss_fn = InfoNCELoss()
    v_embed = torch.randn(4, 128)
    t_embed = torch.randn(4, 128)
    logit_scale = torch.tensor(14.0)

    loss, metrics = loss_fn(v_embed, t_embed, logit_scale)
    assert not torch.isnan(loss)
    assert "loss_contrastive" in metrics
    assert "acc_i2t" in metrics


def test_mae_loss():
    loss_fn = MAEReconstructionLoss(norm_pix_loss=True)
    pred = torch.randn(2, 196, 768)
    target = torch.randn(2, 196, 768)
    mask = torch.ones(2, 196)
    mask[:, :49] = 0  # 75% masked

    loss, metrics = loss_fn(pred, target, mask)
    assert not torch.isnan(loss)
    assert "loss_mae" in metrics
    assert "psnr" in metrics


def test_clm_loss():
    loss_fn = CausalLanguageModelingLoss()
    logits = torch.randn(2, 16, 500)
    labels = torch.randint(0, 500, (2, 16))

    loss, metrics = loss_fn(logits, labels)
    assert not torch.isnan(loss)
    assert "loss_clm" in metrics
    assert "token_accuracy" in metrics


def test_lora_injection_and_merging():
    cfg = get_tiny_config()
    model = MultiModalFoundationModel(cfg)

    # Pre-LoRA trainable summary
    pre_summary = get_trainable_parameters_summary(model)
    assert pre_summary["trainable_percentage"] == 100.0

    # Inject LoRA
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    model, post_summary = apply_lora_to_model(model, config=lora_cfg)

    assert post_summary["trainable_percentage"] < 10.0
    assert post_summary["num_lora_layers"] > 0

    # Forward pass works with LoRA
    imgs = torch.randn(2, 3, 224, 224)
    _, cls_repr, _, _ = model.encode_image(imgs)
    assert cls_repr.shape == (2, cfg.vision.embed_dim)

    # Merge LoRA weights
    merge_lora_weights(model)


def test_trainer_single_epoch():
    cfg = get_tiny_config()
    model = MultiModalFoundationModel(cfg)

    train_loader, val_loader, _ = build_dataloaders(num_samples=16, batch_size=4)
    train_cfg = TrainingConfig(
        batch_size=4,
        max_epochs=1,
        learning_rate=1e-3,
        use_amp=False,
        device="cpu",
    )

    trainer = MultiModalTrainer(
        model=model,
        config=train_cfg,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
    )

    metrics = trainer.train_epoch(epoch=1, mode="contrastive")
    assert "loss" in metrics
    assert metrics["epoch"] == 1
