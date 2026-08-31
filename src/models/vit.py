"""
Vision Transformer (ViT) and Masked Autoencoder (MAE) Self-Supervised Backbone.

Implements:
1. PatchEmbedding & 2D Position Encodings (Learnable & Sinusoidal 2D)
2. Multi-Head Self-Attention (MHSA) with Attention Map Retention
3. Transformer Encoder Block (Pre-LN, Residual Connections, GeLU MLP)
4. VisionTransformer (ViT-Tiny/Small/Base)
5. MaskedAutoencoderViT (He et al., MAE 75% random masking & reconstruction)
"""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import VisionConfig


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False) -> torch.Tensor:
    """
    Generate 2D sinusoidal position embeddings.
    Args:
        embed_dim: Output dimension of embeddings (must be even).
        grid_size: Height/width grid count (e.g. 14 for 224x224 with patch 16).
        cls_token: Whether to prepend a zero embedding for CLS token.
    Returns:
        pos_embed: Tensor of shape (1, (1 +) grid_size*grid_size, embed_dim)
    """
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.meshgrid(grid_w, grid_h, indexing="ij")
    grid = torch.stack(grid, dim=0)  # (2, grid_size, grid_size)
    grid = grid.reshape([2, 1, grid_size, grid_size])

    def get_1d_sincos_pos_embed_from_grid(dim: int, pos: torch.Tensor) -> torch.Tensor:
        assert dim % 2 == 0
        omega = torch.arange(dim // 2, dtype=torch.float32)
        omega /= dim / 2.0
        omega = 1.0 / (10000.0 ** omega)  # (D/2,)

        pos = pos.reshape(-1)  # (M,)
        out = torch.einsum("m,d->md", pos, omega)  # (M, D/2)
        emb_sin = torch.sin(out)
        emb_cos = torch.cos(out)
        return torch.cat([emb_sin, emb_cos], dim=1)  # (M, D)

    dim_each = embed_dim // 2
    emb_h = get_1d_sincos_pos_embed_from_grid(dim_each, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(dim_each, grid[1])  # (H*W, D/2)
    pos_embed = torch.cat([emb_h, emb_w], dim=1)  # (H*W, D)

    if cls_token:
        pos_embed = torch.cat([torch.zeros([1, embed_dim]), pos_embed], dim=0)
    return pos_embed.unsqueeze(0)  # (1, N, D)


class PatchEmbedding(nn.Module):
    """2D Image to Patch Embedding."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        returns: (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        assert H == self.image_size and W == self.image_size, (
            f"Input image size ({H}x{W}) doesn't match model expected size ({self.image_size}x{self.image_size})."
        )
        # (B, C, H, W) -> (B, embed_dim, grid, grid) -> (B, embed_dim, num_patches) -> (B, num_patches, embed_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class MultiHeadAttention(nn.Module):
    """Multi-Head Self-Attention with Attention Map Retention for Explainability."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.last_attn_weights: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        x: (B, N_q, D)
        context: (B, N_kv, D) optional for cross-attention. If None, self-attention is performed.
        attn_mask: (B, 1, N_q, N_kv) or (1, 1, N_q, N_kv)
        """
        B, N_q, D = x.shape
        kv = context if context is not None else x
        N_kv = kv.shape[1]

        q = self.q_proj(x).reshape(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N_q, D_h)
        k = self.k_proj(kv).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, N_kv, D_h)
        v = self.v_proj(kv).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, N_kv, D_h)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N_q, N_kv)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        self.last_attn_weights = attn.detach()

        out = torch.matmul(attn, v)  # (B, H, N_q, D_h)
        out = out.transpose(1, 2).reshape(B, N_q, D)  # (B, N_q, D)
        out = self.out_proj(out)
        out = self.proj_drop(out)

        if return_attn:
            return out, attn
        return out


class MLP(nn.Module):
    """Feed-Forward Network with GeLU Activation."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Standard Pre-LN Transformer Encoder Block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_features = int(embed_dim * mlp_ratio)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=hidden_features,
            drop=drop,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        normed_x = self.norm1(x)
        if return_attn:
            attn_out, attn_weights = self.attn(normed_x, return_attn=True)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attn_weights
        else:
            x = x + self.attn(normed_x)
            x = x + self.mlp(self.norm2(x))
            return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT) Encoder.
    Outputs sequence of patch embeddings and aggregated CLS token representation.
    """

    def __init__(self, config: Optional[VisionConfig] = None):
        super().__init__()
        self.config = config or VisionConfig()

        self.patch_embed = PatchEmbedding(
            image_size=self.config.image_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
            embed_dim=self.config.embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, self.config.embed_dim))
            if self.config.use_cls_token
            else None
        )

        total_tokens = num_patches + (1 if self.config.use_cls_token else 0)

        if self.config.pos_embed_type == "sinusoidal":
            pos_embed = get_2d_sincos_pos_embed(
                self.config.embed_dim,
                self.patch_embed.grid_size,
                cls_token=self.config.use_cls_token,
            )
            self.register_buffer("pos_embed", pos_embed)
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, self.config.embed_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(p=self.config.drop_rate)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                mlp_ratio=self.config.mlp_ratio,
                qkv_bias=self.config.qkv_bias,
                drop=self.config.drop_rate,
                attn_drop=self.config.attn_drop_rate,
            )
            for _ in range(self.config.depth)
        ])

        self.norm = nn.LayerNorm(self.config.embed_dim)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        return_all_attentions: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Args:
            x: (B, 3, H, W) input image tensor
            return_all_attentions: bool, returns list of attention maps across layers
        Returns:
            last_hidden_state: (B, N, embed_dim) patch sequence
            cls_repr: (B, embed_dim) CLS token or mean pooled representation
            attentions: list of (B, num_heads, N, N) attention matrices if requested
        """
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)

        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, embed_dim)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        all_attns = []
        for blk in self.blocks:
            if return_all_attentions:
                x, attn = blk(x, return_attn=True)
                all_attns.append(attn)
            else:
                x = blk(x)

        x = self.norm(x)

        if self.cls_token is not None:
            cls_repr = x[:, 0]
            patch_repr = x[:, 1:]
        else:
            cls_repr = x.mean(dim=1)
            patch_repr = x

        return x, cls_repr, all_attns if return_all_attentions else None


class MaskedAutoencoderViT(nn.Module):
    """
    Masked Autoencoder (MAE) with VisionTransformer Backbone.
    Implements self-supervised 75% patch masking, visible-only patch encoding,
    lightweight decoding, and per-patch pixel reconstruction.
    Ref: He et al., "Masked Autoencoders Are Scalable Vision Learners" (CVPR 2022).
    """

    def __init__(self, config: Optional[VisionConfig] = None):
        super().__init__()
        self.config = config or VisionConfig()

        # -------------------------------------------------------------
        # 1. MAE Encoder (ViT Backbone)
        # -------------------------------------------------------------
        self.patch_embed = PatchEmbedding(
            image_size=self.config.image_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
            embed_dim=self.config.embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches
        self.grid_size = self.patch_embed.grid_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.config.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.config.embed_dim))

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                mlp_ratio=self.config.mlp_ratio,
                qkv_bias=self.config.qkv_bias,
            )
            for _ in range(self.config.depth)
        ])
        self.norm = nn.LayerNorm(self.config.embed_dim)

        # -------------------------------------------------------------
        # 2. MAE Lightweight Decoder
        # -------------------------------------------------------------
        self.decoder_embed = nn.Linear(self.config.embed_dim, self.config.decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.config.decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, self.config.decoder_embed_dim)
        )

        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=self.config.decoder_embed_dim,
                num_heads=self.config.decoder_num_heads,
                mlp_ratio=self.config.mlp_ratio,
                qkv_bias=self.config.qkv_bias,
            )
            for _ in range(self.config.decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(self.config.decoder_embed_dim)

        # Reconstruction prediction head: outputs (patch_size * patch_size * in_channels) per patch
        patch_dim = (self.config.patch_size ** 2) * self.config.in_channels
        self.decoder_pred = nn.Linear(self.config.decoder_embed_dim, patch_dim, bias=True)

        self._init_weights()

    def _init_weights(self):
        # 2D Sinusoidal init for positional embeddings
        pos_embed = get_2d_sincos_pos_embed(
            self.config.embed_dim, self.grid_size, cls_token=True
        )
        self.pos_embed.data.copy_(pos_embed)

        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.config.decoder_embed_dim, self.grid_size, cls_token=True
        )
        self.decoder_pos_embed.data.copy_(decoder_pos_embed)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convert images (B, 3, H, W) to flattened patches (B, N, patch_size^2 * 3).
        """
        p = self.config.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        patches = x.reshape(imgs.shape[0], h * w, p * p * 3)
        return patches

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Convert flattened patches (B, N, patch_size^2 * 3) back to images (B, 3, H, W).
        """
        p = self.config.patch_size
        h = w = int(patches.shape[1] ** 0.5)
        assert h * w == patches.shape[1]
        x = patches.reshape(patches.shape[0], h, w, p, p, 3)
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(patches.shape[0], 3, h * p, w * p)
        return imgs

    def random_masking(
        self, x: torch.Tensor, mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform per-sample random masking by shuffling patch indices.
        Args:
            x: (B, N, D)
            mask_ratio: float, e.g. 0.75
        Returns:
            x_masked: (B, len_keep, D) visible patches only
            mask: (B, N) binary mask, 0 is keep, 1 is remove
            ids_restore: (B, N) indices to restore original sequence order
        """
        B, N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))

        # Generate uniform random noise for random permutation
        noise = torch.rand(B, N, device=x.device)

        # Sort noise for each sample to get shuffle / restore indices
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # Keep the first len_keep subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # Generate binary mask: 0 is keep, 1 is masked out
        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0
        # Unshuffle mask to match original patch positions
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(
        self, x: torch.Tensor, mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Embed patches
        x = self.patch_embed(x)  # (B, N, D)

        # Add positional embedding (without cls token first)
        x = x + self.pos_embed[:, 1:, :]

        # Masking: keep unmasked patches only
        x, mask, ids_restore = self.random_masking(x, mask_ratio)

        # Append CLS token with its positional embedding
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Apply Transformer Encoder blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        # Project encoder latent to decoder dimension
        x = self.decoder_embed(x)

        # Extract CLS token and visible tokens
        cls_token = x[:, :1, :]
        x_visible = x[:, 1:, :]

        # Pad with mask tokens for the masked positions
        B, len_keep, D = x_visible.shape
        N = ids_restore.shape[1]
        num_masked = N - len_keep

        mask_tokens = self.mask_token.repeat(B, num_masked, 1)
        x_full = torch.cat([x_visible, mask_tokens], dim=1)  # (B, N, D)

        # Unshuffle to original spatial patch order
        x_full = torch.gather(
            x_full, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D)
        )

        # Append CLS token
        x = torch.cat([cls_token, x_full], dim=1)

        # Add decoder positional embedding
        x = x + self.decoder_pos_embed

        # Apply Decoder Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # Predict patch pixel values (remove CLS token)
        pred = self.decoder_pred(x[:, 1:, :])
        return pred

    def forward_loss(
        self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute MSE loss only on masked patches.
        imgs: (B, 3, H, W)
        pred: (B, N, patch_size^2 * 3)
        mask: (B, N), 0 is keep, 1 is remove
        """
        target = self.patchify(imgs)

        if self.config.norm_pix_loss:
            # Per-patch normalization for higher quality edge and texture reconstruction
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6) ** 0.5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # (B, N) MSE per patch

        # Mean loss computed on masked patches only
        loss = (loss * mask).sum() / (mask.sum() + 1e-6)
        return loss, target

    def forward(
        self, imgs: torch.Tensor, mask_ratio: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            loss: scalar reconstruction MSE loss
            pred: (B, N, patch_size^2 * 3) predicted patch pixels
            mask: (B, N) binary patch mask (1=masked, 0=visible)
            target: (B, N, patch_size^2 * 3) ground truth patches
        """
        if mask_ratio is None:
            mask_ratio = self.config.mask_ratio

        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss, target = self.forward_loss(imgs, pred, mask)

        return loss, pred, mask, target
