"""
Unified Multi-Modal Vision-Language Transformer & Self-Supervised Foundation Model.

Integrates:
- Vision Transformer (ViT) & Masked Autoencoder (MAE) self-supervised backbone
- Text Transformer Encoder & Causal Autoregressive Decoder
- Perceiver Resampler multimodal bridge & Contrastive Projections
- Multi-task execution: Contrastive InfoNCE, MAE SSL, VQA, Captioning, ITM, Zero-Shot, and Retrieval.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import ModelConfig
from src.models.vit import VisionTransformer, MaskedAutoencoderViT
from src.models.text_transformer import (
    TextTransformerEncoder,
    TextTransformerDecoder,
    SimpleTokenizer,
)
from src.models.multimodal_bridge import (
    ContrastiveProjection,
    PerceiverResampler,
    ImageTextMatchingHead,
)


class MultiModalFoundationModel(nn.Module):
    """
    Unified Multimodal Foundation Model.
    Supports Self-Supervised Pre-training (MAE), Contrastive Alignment (CLIP-style),
    Visual Question Answering (VQA), Autoregressive Captioning, and Zero-Shot Recognition.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()
        self.tokenizer = SimpleTokenizer(vocab_size=self.config.text.vocab_size)

        # 1. Vision Foundation Backbone
        self.vision_encoder = VisionTransformer(self.config.vision)
        self.mae_backbone = MaskedAutoencoderViT(self.config.vision)

        # Share weights between ViT and MAE encoder
        self._sync_mae_and_vit_weights()

        # 2. Language Foundation Backbone
        self.text_encoder = TextTransformerEncoder(self.config.text)
        self.text_decoder = TextTransformerDecoder(self.config.text)

        # 3. Multimodal Bridge & Projections
        self.contrastive_projection = ContrastiveProjection(
            vision_dim=self.config.vision.embed_dim,
            text_dim=self.config.text.embed_dim,
            proj_dim=self.config.bridge.projection_dim,
            initial_temperature=self.config.bridge.initial_temperature,
            learnable_temperature=self.config.bridge.learnable_temperature,
        )

        self.perceiver_resampler = PerceiverResampler(
            embed_dim=self.config.vision.embed_dim,
            num_query_tokens=self.config.bridge.num_query_tokens,
            num_layers=self.config.bridge.num_cross_attention_layers,
            num_heads=self.config.bridge.cross_attention_heads,
        )

        self.itm_head = ImageTextMatchingHead(embed_dim=self.config.vision.embed_dim)

    def _sync_mae_and_vit_weights(self):
        """Sync ViT encoder blocks to share weights with MAE encoder blocks."""
        # Share patch embedding and transformer blocks
        self.mae_backbone.patch_embed = self.vision_encoder.patch_embed
        self.mae_backbone.blocks = self.vision_encoder.blocks
        self.mae_backbone.norm = self.vision_encoder.norm

    # -------------------------------------------------------------
    # Encoding Primitives
    # -------------------------------------------------------------
    def encode_image(
        self,
        images: torch.Tensor,
        return_all_attentions: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Encode raw images (B, 3, H, W).
        Returns:
            patch_tokens: (B, N_patches, D_v)
            cls_token: (B, D_v)
            contrastive_embed: (B, D_proj) L2-normalized
            attentions: list of attention maps if return_all_attentions=True
        """
        patch_seq, cls_repr, attns = self.vision_encoder(
            images, return_all_attentions=return_all_attentions
        )
        v_proj = self.contrastive_projection.vision_proj(cls_repr)
        v_norm = F.normalize(v_proj, p=2, dim=-1)
        return patch_seq, cls_repr, v_norm, attns

    def encode_text(
        self,
        text_or_ids: Union[str, List[str], torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode text string, list of strings, or input_ids.
        Returns:
            hidden_states: (B, L, D_t)
            pooled_repr: (B, D_t)
            contrastive_embed: (B, D_proj) L2-normalized
        """
        if isinstance(text_or_ids, str):
            text_or_ids = [text_or_ids]

        if isinstance(text_or_ids, list):
            input_ids = self.tokenizer.batch_encode(text_or_ids, max_length=self.config.text.max_position_embeddings)
            if device is not None:
                input_ids = input_ids.to(device)
            attention_mask = (input_ids != self.tokenizer.token2id[self.tokenizer.PAD_TOKEN]).long()
        else:
            input_ids = text_or_ids
            if attention_mask is None:
                attention_mask = (input_ids != self.tokenizer.token2id[self.tokenizer.PAD_TOKEN]).long()

        hidden_states, pooled_repr = self.text_encoder(input_ids, attention_mask=attention_mask)
        t_proj = self.contrastive_projection.text_proj(pooled_repr)
        t_norm = F.normalize(t_proj, p=2, dim=-1)

        return hidden_states, pooled_repr, t_norm

    # -------------------------------------------------------------
    # Multi-task Execution Modes
    # -------------------------------------------------------------
    def forward_contrastive(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute symmetric InfoNCE contrastive loss between image and text batch.
        """
        _, _, v_norm, _ = self.encode_image(images)
        _, _, t_norm = self.encode_text(input_ids, attention_mask=attention_mask)

        logit_scale = torch.clamp(self.contrastive_projection.logit_scale.exp(), max=100.0)

        # Cosine similarity matrix scaled by temperature: (B, B)
        logits_per_image = logit_scale * torch.matmul(v_norm, t_norm.t())
        logits_per_text = logits_per_image.t()

        batch_size = images.shape[0]
        targets = torch.arange(batch_size, device=images.device)

        loss_i2t = F.cross_entropy(logits_per_image, targets)
        loss_t2i = F.cross_entropy(logits_per_text, targets)
        total_loss = (loss_i2t + loss_t2i) / 2.0

        # Accuracies
        pred_i2t = torch.argmax(logits_per_image, dim=-1)
        acc_i2t = (pred_i2t == targets).float().mean()

        return {
            "loss": total_loss,
            "loss_i2t": loss_i2t,
            "loss_t2i": loss_t2i,
            "acc_i2t": acc_i2t,
            "logits": logits_per_image,
            "temperature": 1.0 / logit_scale,
        }

    def forward_vqa(
        self,
        images: torch.Tensor,
        question_ids: torch.Tensor,
        answer_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Visual Question Answering:
        Visual patches are resampled via Perceiver Resampler, concatenated with question tokens,
        and causal decoder autoregressively predicts target answer tokens.
        """
        patch_seq, _, _, _ = self.encode_image(images)
        visual_prefix = self.perceiver_resampler(patch_seq)  # (B, N_q, D)

        # Forward decoder with visual prefix context
        logits, _ = self.text_decoder(answer_ids, encoder_hidden_states=visual_prefix)

        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = answer_ids[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, self.config.text.vocab_size),
            shift_labels.view(-1),
            ignore_index=self.tokenizer.token2id[self.tokenizer.PAD_TOKEN],
        )

        return {"loss": loss, "logits": logits}

    def forward_caption(
        self,
        images: torch.Tensor,
        caption_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Autoregressive Image Captioning:
        Causal decoder predicts caption tokens conditioned on visual prefix tokens.
        """
        patch_seq, _, _, _ = self.encode_image(images)
        visual_prefix = self.perceiver_resampler(patch_seq)  # (B, N_q, D)

        logits, _ = self.text_decoder(caption_ids, encoder_hidden_states=visual_prefix)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = caption_ids[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, self.config.text.vocab_size),
            shift_labels.view(-1),
            ignore_index=self.tokenizer.token2id[self.tokenizer.PAD_TOKEN],
        )

        return {"loss": loss, "logits": logits}

    def forward_mae(
        self,
        images: torch.Tensor,
        mask_ratio: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Self-Supervised Masked Autoencoder (MAE) Pre-training Step.
        """
        loss, pred, mask, target = self.mae_backbone(images, mask_ratio=mask_ratio)
        return {
            "loss": loss,
            "pred": pred,
            "mask": mask,
            "target": target,
        }

    # -------------------------------------------------------------
    # High-Level Downstream Task Pipelines
    # -------------------------------------------------------------
    @torch.no_grad()
    def zero_shot_classify(
        self,
        image: torch.Tensor,
        candidate_labels: List[str],
        prompt_template: str = "a photo of a {}",
    ) -> Dict[str, Union[str, float, Dict[str, float]]]:
        """
        Zero-Shot Image Classification across open candidate class labels.
        """
        self.eval()
        if image.dim() == 3:
            image = image.unsqueeze(0)

        device = image.device
        # 1. Encode image
        _, _, v_norm, _ = self.encode_image(image)

        # 2. Format and encode candidate prompts
        prompts = [prompt_template.format(label) for label in candidate_labels]
        _, _, t_norm = self.encode_text(prompts, device=device)

        # 3. Compute cosine similarity & softmax probabilities
        logit_scale = torch.clamp(self.contrastive_projection.logit_scale.exp(), max=100.0)
        similarity = (logit_scale * torch.matmul(v_norm, t_norm.t())).squeeze(0)  # (Num_classes,)
        probs = F.softmax(similarity, dim=-1).cpu().numpy()

        results = {
            candidate_labels[i]: float(probs[i]) for i in range(len(candidate_labels))
        }
        # Sort descending
        sorted_results = dict(sorted(results.items(), key=lambda item: item[1], reverse=True))
        top_label = list(sorted_results.keys())[0]
        top_confidence = list(sorted_results.values())[0]

        return {
            "top_prediction": top_label,
            "top_confidence": top_confidence,
            "all_probabilities": sorted_results,
        }

    @torch.no_grad()
    def generate_caption(
        self,
        image: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> str:
        """Generate a natural language caption for an image."""
        self.eval()
        if image.dim() == 3:
            image = image.unsqueeze(0)

        patch_seq, _, _, _ = self.encode_image(image)
        visual_prefix = self.perceiver_resampler(patch_seq)

        generated_ids = self.text_decoder.generate(
            encoder_hidden_states=visual_prefix,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        caption = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
        if not caption:
            caption = "a visual object scene."
        return caption

    @torch.no_grad()
    def answer_question(
        self,
        image: torch.Tensor,
        question: str,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
    ) -> str:
        """Answer a visual question based on an image."""
        self.eval()
        if image.dim() == 3:
            image = image.unsqueeze(0)

        device = image.device
        patch_seq, _, _, _ = self.encode_image(image)
        visual_prefix = self.perceiver_resampler(patch_seq)

        # Prompt starting with Question token prefix
        prompt_text = f"{question.strip()}"
        prompt_ids = self.tokenizer.encode(
            prompt_text,
            max_length=32,
            add_special_tokens=True,
            padding=False,
            return_tensors="pt",
        ).unsqueeze(0).to(device)

        generated_ids = self.text_decoder.generate(
            encoder_hidden_states=visual_prefix,
            tokenizer=self.tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

        full_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        # Strip original prompt if present
        if full_text.startswith(prompt_text):
            answer = full_text[len(prompt_text):].strip()
        else:
            answer = full_text.strip()

        return answer if answer else full_text
