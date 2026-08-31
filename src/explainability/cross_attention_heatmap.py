"""
Cross-Modal Attention Heatmap & Token-to-Patch Saliency Visualizer.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.explainability.attention_rollout import overlay_attention_map


def compute_cross_attention_map(
    cross_attentions: List[torch.Tensor],
    token_index: int = -1,
    grid_size: int = 14,
) -> np.ndarray:
    """
    Extract token-to-patch cross-attention heatmap for a specific generated word.
    cross_attentions: List of (1, num_heads, seq_len, num_visual_tokens)
    """
    # Average across all decoder layers and heads
    layer_maps = []
    for layer_attn in cross_attentions:
        # layer_attn: (1, num_heads, seq_len, N_visual)
        attn_mean = layer_attn.squeeze(0).mean(dim=0)  # (seq_len, N_visual)
        token_attn = attn_mean[token_index]  # (N_visual,)
        layer_maps.append(token_attn)

    fused = torch.stack(layer_maps, dim=0).mean(dim=0).cpu().numpy()  # (N_visual,)

    # If N_visual is smaller than grid_size*grid_size (e.g. Perceiver query tokens),
    # interpolate or reshape
    if len(fused) == grid_size * grid_size:
        heatmap = fused.reshape(grid_size, grid_size)
    else:
        # Interpolate 1D query token weights across spatial 2D grid
        grid_vals = np.interp(
            np.linspace(0, len(fused) - 1, grid_size * grid_size),
            np.arange(len(fused)),
            fused,
        )
        heatmap = grid_vals.reshape(grid_size, grid_size)

    # Normalize
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap
