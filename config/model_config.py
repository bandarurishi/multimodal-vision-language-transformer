"""
Configuration schemas for Multi-Modal Vision-Language Transformer & Self-Supervised Foundation Model.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class VisionConfig:
    """Configuration for Vision Transformer (ViT) and MAE Backbone."""
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    embed_dim: int = 256            # Flexible: 192 (Tiny), 256 (Small), 384 (Base-Lite), 768 (Base)
    depth: int = 6                  # Number of transformer encoder blocks
    num_heads: int = 8              # Number of attention heads
    mlp_ratio: float = 4.0          # MLP expansion ratio
    qkv_bias: bool = True
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    use_cls_token: bool = True
    pos_embed_type: str = "learnable"  # 'learnable' or 'sinusoidal'
    # MAE Self-Supervised Configuration
    mask_ratio: float = 0.75        # 75% patch masking ratio (He et al., 2022)
    decoder_embed_dim: int = 128    # Lightweight MAE decoder embedding dimension
    decoder_depth: int = 3          # Lightweight MAE decoder depth
    decoder_num_heads: int = 4      # Decoder attention heads
    norm_pix_loss: bool = True      # Normalize pixel values per patch for MAE loss


@dataclass
class TextConfig:
    """Configuration for Text Transformer Encoder and Autoregressive Decoder."""
    vocab_size: int = 8192          # Subword vocabulary size
    max_position_embeddings: int = 128
    embed_dim: int = 256
    depth: int = 4
    num_heads: int = 8
    mlp_ratio: float = 4.0
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    mask_token_id: int = 4


@dataclass
class MultimodalBridgeConfig:
    """Configuration for Cross-Attention Multimodal Bridge & Contrastive Projection."""
    projection_dim: int = 128       # Shared latent contrastive embedding dimension
    initial_temperature: float = 0.07 # InfoNCE temperature scale (tau)
    learnable_temperature: bool = True
    # Perceiver Resampler / Q-Former Bridge
    num_query_tokens: int = 16      # Fixed number of visual query tokens for cross-attention
    num_cross_attention_layers: int = 3
    cross_attention_heads: int = 8


@dataclass
class LoRAConfig:
    """Configuration for Low-Rank Adaptation (LoRA) Parameter-Efficient Fine-Tuning."""
    r: int = 8                      # Low rank dimension
    lora_alpha: float = 16.0        # Scaling factor alpha
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "out_proj", "fc1", "fc2"]
    )
    merge_weights: bool = False


@dataclass
class TrainingConfig:
    """Configuration for Training and Optimization Engine."""
    batch_size: int = 16
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    max_epochs: int = 10
    grad_clip_norm: float = 1.0
    use_amp: bool = True            # Automatic Mixed Precision
    gradient_accumulation_steps: int = 1
    ema_decay: float = 0.999
    label_smoothing: float = 0.1
    save_dir: str = "models/checkpoints"
    device: str = "auto"            # 'auto', 'cuda', 'cpu'


@dataclass
class ModelConfig:
    """Unified Multimodal Foundation Model Configuration."""
    vision: VisionConfig = field(default_factory=VisionConfig)
    text: TextConfig = field(default_factory=TextConfig)
    bridge: MultimodalBridgeConfig = field(default_factory=MultimodalBridgeConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model_name: str = "UniVLM-Foundation-v1"
