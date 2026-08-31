"""
Unit Tests for Vision Transformer (ViT) and Masked Autoencoder (MAE).
"""

import pytest
import torch

from config.model_config import VisionConfig
from src.models.vit import (
    MaskedAutoencoderViT,
    MultiHeadAttention,
    PatchEmbedding,
    TransformerBlock,
    VisionTransformer,
    get_2d_sincos_pos_embed,
)


def test_patch_embedding():
    patch_embed = PatchEmbedding(image_size=224, patch_size=16, in_channels=3, embed_dim=256)
    x = torch.randn(2, 3, 224, 224)
    out = patch_embed(x)
    assert out.shape == (2, 196, 256), f"Expected (2, 196, 256), got {out.shape}"


def test_2d_sincos_pos_embed():
    pos_embed = get_2d_sincos_pos_embed(embed_dim=256, grid_size=14, cls_token=True)
    assert pos_embed.shape == (1, 197, 256)


def test_multi_head_attention():
    mha = MultiHeadAttention(embed_dim=256, num_heads=8)
    x = torch.randn(2, 20, 256)
    out, attn = mha(x, return_attn=True)
    assert out.shape == (2, 20, 256)
    assert attn.shape == (2, 8, 20, 20)
    # Cross-attention
    context = torch.randn(2, 50, 256)
    cross_out, cross_attn = mha(x, context=context, return_attn=True)
    assert cross_out.shape == (2, 20, 256)
    assert cross_attn.shape == (2, 8, 20, 50)


def test_transformer_block():
    block = TransformerBlock(embed_dim=256, num_heads=8, mlp_ratio=4.0)
    x = torch.randn(2, 30, 256)
    out = block(x)
    assert out.shape == (2, 30, 256)


def test_vision_transformer_forward():
    cfg = VisionConfig(image_size=224, patch_size=16, embed_dim=256, depth=4, num_heads=8)
    vit = VisionTransformer(cfg)
    imgs = torch.randn(2, 3, 224, 224)
    last_hidden, cls_repr, attns = vit(imgs, return_all_attentions=True)

    assert last_hidden.shape == (2, 197, 256)
    assert cls_repr.shape == (2, 256)
    assert len(attns) == 4
    assert attns[0].shape == (2, 8, 197, 197)


def test_masked_autoencoder_vit():
    cfg = VisionConfig(
        image_size=224,
        patch_size=16,
        embed_dim=256,
        depth=4,
        num_heads=8,
        mask_ratio=0.75,
        decoder_embed_dim=128,
        decoder_depth=2,
    )
    mae = MaskedAutoencoderViT(cfg)
    imgs = torch.randn(2, 3, 224, 224)
    loss, pred, mask, target = mae(imgs)

    assert loss.dim() == 0  # Scalar loss
    assert not torch.isnan(loss)
    assert pred.shape == (2, 196, 16 * 16 * 3)
    assert mask.shape == (2, 196)
    assert target.shape == (2, 196, 16 * 16 * 3)
    # Check that roughly 75% patches are masked
    masked_pct = mask.float().mean().item()
    assert abs(masked_pct - 0.75) < 0.05
