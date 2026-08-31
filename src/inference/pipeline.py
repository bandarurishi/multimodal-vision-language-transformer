"""
Unified Multimodal Inference Pipeline.

Integrates:
- Zero-Shot Open-Vocabulary Classification & Retrieval
- Visual Question Answering (VQA) with Reasoning
- Autoregressive Image Captioning
- Self-Supervised MAE Masked Reconstruction Visualizer
- Cross-Modal Explainability Maps & Attention Rollouts.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from config.model_config import ModelConfig
from src.data.transforms import denormalize_image, pil_to_tensor
from src.explainability.attention_rollout import compute_attention_rollout, overlay_attention_map
from src.models.foundation_model import MultiModalFoundationModel
from src.models.zoo import build_model


class MultiModalPipeline:
    """Unified user-facing inference pipeline for all multimodal capabilities."""

    def __init__(
        self,
        model_or_preset: Union[str, MultiModalFoundationModel] = "small",
        checkpoint_path: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        if isinstance(model_or_preset, MultiModalFoundationModel):
            self.model = model_or_preset
            self.device = device or next(self.model.parameters()).device
        else:
            self.model = build_model(
                config_or_preset=model_or_preset,
                checkpoint_path=checkpoint_path,
                device=device,
            )
            self.device = next(self.model.parameters()).device

        self.model.eval()

    def zero_shot_classify(
        self,
        image: Union[Image.Image, torch.Tensor],
        candidate_labels: List[str],
        prompt_template: str = "a photo of a {}",
        generate_explanation: bool = True,
    ) -> Dict:
        """
        Predict open-vocabulary zero-shot class probabilities and attention rollout heatmap.
        """
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(denormalize_image(image))
        tensor_img = pil_to_tensor(pil_img).to(self.device)

        with torch.no_grad():
            res = self.model.zero_shot_classify(
                tensor_img, candidate_labels=candidate_labels, prompt_template=prompt_template
            )

            explanation_img = None
            if generate_explanation:
                _, _, _, attns = self.model.encode_image(tensor_img, return_all_attentions=True)
                if attns:
                    rollout_mask = compute_attention_rollout(attns)
                    explanation_img = overlay_attention_map(pil_img, rollout_mask)

        res["explanation_image"] = explanation_img
        return res

    def answer_question(
        self,
        image: Union[Image.Image, torch.Tensor],
        question: str,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        generate_explanation: bool = True,
    ) -> Dict:
        """Answer a visual question with confidence and attention visualization."""
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(denormalize_image(image))
        tensor_img = pil_to_tensor(pil_img).to(self.device)

        with torch.no_grad():
            answer = self.model.answer_question(
                tensor_img, question=question, max_new_tokens=max_new_tokens, temperature=temperature
            )

            explanation_img = None
            if generate_explanation:
                _, _, _, attns = self.model.encode_image(tensor_img, return_all_attentions=True)
                if attns:
                    rollout_mask = compute_attention_rollout(attns)
                    explanation_img = overlay_attention_map(pil_img, rollout_mask)

        return {
            "question": question,
            "answer": answer,
            "explanation_image": explanation_img,
        }

    def generate_caption(
        self,
        image: Union[Image.Image, torch.Tensor],
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        generate_explanation: bool = True,
    ) -> Dict:
        """Autoregressive caption generation with attention visualization."""
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(denormalize_image(image))
        tensor_img = pil_to_tensor(pil_img).to(self.device)

        with torch.no_grad():
            caption = self.model.generate_caption(
                tensor_img,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            explanation_img = None
            if generate_explanation:
                _, _, _, attns = self.model.encode_image(tensor_img, return_all_attentions=True)
                if attns:
                    rollout_mask = compute_attention_rollout(attns)
                    explanation_img = overlay_attention_map(pil_img, rollout_mask)

        return {
            "caption": caption,
            "explanation_image": explanation_img,
        }

    def reconstruct_mae(
        self,
        image: Union[Image.Image, torch.Tensor],
        mask_ratio: float = 0.75,
    ) -> Dict:
        """
        Self-Supervised MAE Image Reconstruction.
        Returns:
            original_image: PIL.Image
            masked_image: PIL.Image (showing unmasked patches, masked patches grayed out)
            reconstructed_image: PIL.Image
            reconstruction_mse: float
            reconstruction_psnr_db: float
        """
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(denormalize_image(image))
        tensor_img = pil_to_tensor(pil_img).to(self.device)

        with torch.no_grad():
            out = self.model.forward_mae(tensor_img, mask_ratio=mask_ratio)
            loss_val = out["loss"].item()
            pred_patches = out["pred"]  # (1, N, P*P*3)
            mask = out["mask"]          # (1, N), 1=masked, 0=visible

            # Reconstruct image from predicted patches
            reconstructed_tensor = self.model.mae_backbone.unpatchify(pred_patches)

            # Create masked visualization
            p = self.model.config.vision.patch_size
            target_patches = self.model.mae_backbone.patchify(tensor_img)
            # Replace masked patches with neutral gray in the masked visualization
            masked_patches = target_patches.clone()
            masked_patches[mask.bool()] = 0.5  # Neutral gray
            masked_tensor = self.model.mae_backbone.unpatchify(masked_patches)

            # Convert to PIL
            orig_pil = Image.fromarray(denormalize_image(tensor_img))
            masked_pil = Image.fromarray(denormalize_image(masked_tensor))
            recon_pil = Image.fromarray(denormalize_image(reconstructed_tensor))

            psnr = 10.0 * np.log10(1.0 / max(loss_val, 1e-8))

        return {
            "original_image": orig_pil,
            "masked_image": masked_pil,
            "reconstructed_image": recon_pil,
            "mask_ratio": mask_ratio,
            "loss_mse": round(loss_val, 4),
            "psnr_db": round(float(psnr), 2),
        }
