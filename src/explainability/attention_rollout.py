"""
Vision Transformer Attention Rollout Explainability Engine.

Implements the Attention Rollout algorithm (Abnar & Zuidema, ACL 2020)
accounting for residual connections and multi-layer attention flow.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def compute_attention_rollout(
    all_attentions: List[torch.Tensor],
    discard_ratio: float = 0.9,
    head_fusion: str = "mean",
) -> np.ndarray:
    """
    Compute attention rollout across all transformer layers.
    Args:
        all_attentions: List of (1, num_heads, N, N) attention matrices from each layer.
        discard_ratio: Top attention threshold to retain (filters noise).
        head_fusion: 'mean', 'max', or 'min' across attention heads.
    Returns:
        mask: 2D numpy array (grid_size, grid_size) of attention weights.
    """
    # Result starts as Identity matrix
    N = all_attentions[0].shape[-1]
    result = torch.eye(N)

    with torch.no_grad():
        for attn in all_attentions:
            attn = attn.squeeze(0)  # (num_heads, N, N)

            if head_fusion == "mean":
                attn_fused = attn.mean(dim=0)  # (N, N)
            elif head_fusion == "max":
                attn_fused = attn.max(dim=0)[0]
            elif head_fusion == "min":
                attn_fused = attn.min(dim=0)[0]
            else:
                attn_fused = attn.mean(dim=0)

            # Drop lowest attention weights
            flat = attn_fused.view(-1)
            _, indices = torch.topk(flat, int(flat.size(0) * discard_ratio), largest=False)
            attn_fused.view(-1)[indices] = 0

            # Add identity matrix to account for residual connections
            I = torch.eye(N).to(attn_fused.device)
            a = (attn_fused + I) / 2.0
            a = a / a.sum(dim=-1, keepdim=True)

            result = torch.matmul(a.cpu(), result)

    # Look at the CLS token attending to all image patches (skip CLS self-attention)
    cls_attention = result[0, 1:]  # (num_patches,)
    grid_size = int(math_sqrt := len(cls_attention) ** 0.5)
    mask = cls_attention.reshape(grid_size, grid_size).numpy()

    # Normalize to [0, 1]
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask


def overlay_attention_map(
    pil_image: Image.Image,
    attention_mask: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "jet",
) -> Image.Image:
    """
    Overlay a 2D attention mask on top of the original PIL image.
    """
    import matplotlib.cm as cm

    # Resize attention mask to image dimensions
    mask_img = Image.fromarray((attention_mask * 255).astype(np.uint8))
    mask_img = mask_img.resize(pil_image.size, resample=Image.BICUBIC)
    mask_arr = np.array(mask_img) / 255.0

    # Apply colormap
    import matplotlib
    if hasattr(matplotlib, "colormaps"):
        cmap = matplotlib.colormaps[colormap]
    else:
        cmap = cm.get_cmap(colormap)
    heatmap_colored = (cmap(mask_arr)[:, :, :3] * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap_colored)

    # Blend original and heatmap
    blended = Image.blend(pil_image.convert("RGB"), heatmap_img, alpha=alpha)
    return blended
