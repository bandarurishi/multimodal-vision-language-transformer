"""
Parameter-Efficient Fine-Tuning (PEFT) with Low-Rank Adaptation (LoRA).

Implements:
1. LoRALinear: Low-Rank Adapter layer replacing nn.Linear (W = W_0 + (alpha / r) * B * A)
2. apply_lora_to_model: Automatic LoRA injection into Attention/MLP projections
3. merge_lora_weights: Fuses LoRA weights into base weights for zero-overhead deployment
4. get_trainable_parameters_summary: Parameter efficiency profiling.
"""

import math
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn

from config.model_config import LoRAConfig


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) Linear Layer.
    Ref: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (ICLR 2022).
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # Freeze base layer parameters
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        if r > 0:
            # Down-projection A (in_features -> r) initialized with Gaussian
            self.lora_A = nn.Linear(in_features, r, bias=False)
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))

            # Up-projection B (r -> out_features) initialized with zeros
            self.lora_B = nn.Linear(r, out_features, bias=False)
            nn.init.zeros_(self.lora_B.weight)

            self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
            self.merged = False
        else:
            self.lora_A = None
            self.lora_B = None
            self.lora_dropout = None
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.r > 0 and not self.merged:
            lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
            return base_out + lora_out
        return base_out

    def merge(self):
        """Merge LoRA adapter weights directly into base weight matrix."""
        if self.r > 0 and not self.merged:
            # W_merged = W_0 + (alpha / r) * (B @ A)
            delta_w = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
            self.base_layer.weight.data += delta_w
            self.merged = True

    def unmerge(self):
        """Unmerge LoRA adapter weights from base weight matrix."""
        if self.r > 0 and self.merged:
            delta_w = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
            self.base_layer.weight.data -= delta_w
            self.merged = False


def apply_lora_to_model(
    model: nn.Module,
    config: Optional[LoRAConfig] = None,
    target_modules: Optional[List[str]] = None,
) -> Tuple[nn.Module, Dict[str, int]]:
    """
    Inject LoRA adapters into specified target modules across the model.
    Freezes all non-LoRA parameters.
    """
    cfg = config or LoRAConfig()
    target_names = set(target_modules or cfg.target_modules)

    # 1. Freeze all existing parameters
    for param in model.parameters():
        param.requires_grad = False

    # 2. Find and replace target nn.Linear layers
    lora_count = 0
    for name, module in model.named_modules():
        for child_name, child_module in list(module.named_children()):
            if isinstance(child_module, nn.Linear) and any(
                target in child_name for target in target_names
            ):
                lora_layer = LoRALinear(
                    base_layer=child_module,
                    r=cfg.r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                )
                setattr(module, child_name, lora_layer)
                lora_count += 1

    summary = get_trainable_parameters_summary(model)
    summary["num_lora_layers"] = lora_count
    return model, summary


def merge_lora_weights(model: nn.Module) -> nn.Module:
    """Recursively find and merge all LoRALinear layers in model."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
    return model


def get_trainable_parameters_summary(model: nn.Module) -> Dict[str, Union[int, float]]:
    """Calculate total, trainable, frozen parameters and trainable percentage."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    trainable_pct = (trainable_params / total_params * 100.0) if total_params > 0 else 0.0

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_percentage": round(trainable_pct, 4),
    }
