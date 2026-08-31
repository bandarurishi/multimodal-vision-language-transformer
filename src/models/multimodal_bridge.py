"""
Multimodal Bridge: Cross-Attention Fusion, Perceiver Resampler, and Contrastive Projections.

Implements:
1. ContrastiveProjection: L2-normalized projection heads with learnable temperature (InfoNCE / CLIP-style)
2. PerceiverResampler / Q-Former: Learnable visual query tokens compressing visual features into fixed multi-modal prefix tokens
3. ImageTextMatchingHead: Binary classification head for cross-modal alignment scoring.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import MultimodalBridgeConfig
from src.models.vit import MultiHeadAttention, MLP


class ContrastiveProjection(nn.Module):
    """
    Dual-Encoder Contrastive Alignment Projection with learnable logit scale.
    """

    def __init__(
        self,
        vision_dim: int = 256,
        text_dim: int = 256,
        proj_dim: int = 128,
        initial_temperature: float = 0.07,
        learnable_temperature: bool = True,
    ):
        super().__init__()
        self.vision_proj = nn.Sequential(
            nn.Linear(vision_dim, proj_dim, bias=False),
            nn.LayerNorm(proj_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, proj_dim, bias=False),
            nn.LayerNorm(proj_dim),
        )

        # Logit scale: initialize to ln(1 / tau)
        init_scale = math.log(1.0 / initial_temperature)
        if learnable_temperature:
            self.logit_scale = nn.Parameter(torch.tensor(init_scale))
        else:
            self.register_buffer("logit_scale", torch.tensor(init_scale))

    def forward(
        self, vision_feat: torch.Tensor, text_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        vision_feat: (B_v, vision_dim)
        text_feat: (B_t, text_dim)
        returns:
            v_norm: (B_v, proj_dim) L2 normalized
            t_norm: (B_t, proj_dim) L2 normalized
            logit_scale: scalar multiplier (clamped to max 100 for numerical stability)
        """
        v_proj = self.vision_proj(vision_feat)
        t_proj = self.text_proj(text_feat)

        v_norm = F.normalize(v_proj, p=2, dim=-1)
        t_norm = F.normalize(t_proj, p=2, dim=-1)

        scale = torch.clamp(self.logit_scale.exp(), max=100.0)
        return v_norm, t_norm, scale


class PerceiverResamplerLayer(nn.Module):
    """A single layer of Perceiver Resampler combining Cross-Attention and Self-Attention."""

    def __init__(self, embed_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        # Cross-attention: Queries attend to visual patches (Keys/Values)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads)

        # Self-attention among queries
        self.norm_self = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads)

        # Feed-forward
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = MLP(in_features=embed_dim, hidden_features=int(embed_dim * mlp_ratio))

    def forward(self, queries: torch.Tensor, visual_tokens: torch.Tensor) -> torch.Tensor:
        # Cross-Attention
        q_norm = self.norm_q(queries)
        kv_norm = self.norm_kv(visual_tokens)
        queries = queries + self.cross_attn(q_norm, context=kv_norm)

        # Self-Attention
        queries = queries + self.self_attn(self.norm_self(queries))

        # MLP
        queries = queries + self.mlp(self.norm_mlp(queries))
        return queries


class PerceiverResampler(nn.Module):
    """
    Perceiver Resampler / Q-Former Bridge.
    Uses learnable query tokens to extract a fixed number of rich multimodal tokens
    from variable-length visual patch embeddings.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_query_tokens: int = 16,
        num_layers: int = 3,
        num_heads: int = 8,
    ):
        super().__init__()
        self.num_query_tokens = num_query_tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, embed_dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)

        self.layers = nn.ModuleList([
            PerceiverResamplerLayer(embed_dim=embed_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        """
        visual_tokens: (B, N_patches, D)
        returns: (B, num_query_tokens, D) compressed visual prefix tokens
        """
        B = visual_tokens.shape[0]
        queries = self.query_tokens.expand(B, -1, -1)  # (B, num_queries, D)

        for layer in self.layers:
            queries = layer(queries, visual_tokens)

        return self.norm(queries)


class ImageTextMatchingHead(nn.Module):
    """Image-Text Matching (ITM) Binary Classification Head."""

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, 2),  # 2 classes: 0 (mismatch), 1 (match)
        )

    def forward(self, vision_cls: torch.Tensor, text_cls: torch.Tensor) -> torch.Tensor:
        """
        vision_cls: (B, D)
        text_cls: (B, D)
        returns: (B, 2) logits
        """
        fused = torch.cat([vision_cls, text_cls], dim=-1)
        return self.classifier(fused)
