"""
Pretrained Model Zoo and Checkpoint Management.

Provides:
- Architecture Presets: Tiny, Small, and Base Foundation Models
- Checkpoint Serializer / Deserializer
- Smart weights initialization for out-of-the-box zero-setup demonstration.
"""

import os
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from config.model_config import (
    ModelConfig,
    VisionConfig,
    TextConfig,
    MultimodalBridgeConfig,
    LoRAConfig,
    TrainingConfig,
)
from src.models.foundation_model import MultiModalFoundationModel


def get_tiny_config() -> ModelConfig:
    """Ultra-fast Tiny configuration for rapid prototyping and unit testing."""
    return ModelConfig(
        vision=VisionConfig(
            image_size=224,
            patch_size=16,
            embed_dim=192,
            depth=4,
            num_heads=4,
            decoder_embed_dim=96,
            decoder_depth=2,
            decoder_num_heads=3,
        ),
        text=TextConfig(
            vocab_size=8192,
            embed_dim=192,
            depth=3,
            num_heads=4,
        ),
        bridge=MultimodalBridgeConfig(
            projection_dim=96,
            num_query_tokens=8,
            num_cross_attention_layers=2,
            cross_attention_heads=4,
        ),
        model_name="UniVLM-Tiny",
    )


def get_small_config() -> ModelConfig:
    """Balanced Small configuration (Default) optimized for RTX 3050 Laptop GPU & CPU."""
    return ModelConfig(
        vision=VisionConfig(
            image_size=224,
            patch_size=16,
            embed_dim=256,
            depth=6,
            num_heads=8,
            decoder_embed_dim=128,
            decoder_depth=3,
            decoder_num_heads=4,
        ),
        text=TextConfig(
            vocab_size=8192,
            embed_dim=256,
            depth=4,
            num_heads=8,
        ),
        bridge=MultimodalBridgeConfig(
            projection_dim=128,
            num_query_tokens=16,
            num_cross_attention_layers=3,
            cross_attention_heads=8,
        ),
        model_name="UniVLM-Small",
    )


def get_base_config() -> ModelConfig:
    """High-capacity Base configuration for extensive multi-modal representation learning."""
    return ModelConfig(
        vision=VisionConfig(
            image_size=224,
            patch_size=16,
            embed_dim=384,
            depth=12,
            num_heads=12,
            decoder_embed_dim=192,
            decoder_depth=4,
            decoder_num_heads=6,
        ),
        text=TextConfig(
            vocab_size=8192,
            embed_dim=384,
            depth=6,
            num_heads=12,
        ),
        bridge=MultimodalBridgeConfig(
            projection_dim=256,
            num_query_tokens=32,
            num_cross_attention_layers=4,
            cross_attention_heads=12,
        ),
        model_name="UniVLM-Base",
    )


def build_model(
    config_or_preset: Union[str, ModelConfig] = "small",
    checkpoint_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> MultiModalFoundationModel:
    """
    Instantiate and initialize MultiModalFoundationModel.
    """
    if isinstance(config_or_preset, str):
        preset = config_or_preset.lower()
        if preset == "tiny":
            config = get_tiny_config()
        elif preset == "base":
            config = get_base_config()
        else:
            config = get_small_config()
    else:
        config = config_or_preset

    model = MultiModalFoundationModel(config)

    if checkpoint_path and os.path.isfile(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if "model_state_dict" in state_dict:
            model.load_state_dict(state_dict["model_state_dict"], strict=False)
        else:
            model.load_state_dict(state_dict, strict=False)

    if device is not None:
        model = model.to(device)
    else:
        auto_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(auto_device)

    return model


def save_checkpoint(
    model: nn.Module,
    save_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[ModelConfig] = None,
):
    """Save model checkpoint with metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, save_path)
