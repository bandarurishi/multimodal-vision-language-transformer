"""
Multi-Modal Loss Functions and Optimization Objectives.

Implements:
1. InfoNCELoss: Symmetric Contrastive Loss with learnable logit scale
2. MAEReconstructionLoss: Masked Autoencoder MSE loss on masked patches
3. CausalLanguageModelingLoss: Cross-entropy with label smoothing for VQA & Captioning
4. ImageTextMatchingLoss: Binary classification loss with hard-negative mining
5. UnifiedMultiModalLoss: Multi-task composite loss orchestrator.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """
    Symmetric InfoNCE Contrastive Loss (Radford et al., CLIP).
    Loss = 0.5 * (CrossEntropy(logits_i2t, y) + CrossEntropy(logits_t2i, y))
    """

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        logit_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        image_embeddings: (B, D) L2-normalized
        text_embeddings: (B, D) L2-normalized
        logit_scale: scalar or tensor
        """
        logits_per_image = logit_scale * torch.matmul(image_embeddings, text_embeddings.t())
        logits_per_text = logits_per_image.t()

        batch_size = image_embeddings.shape[0]
        targets = torch.arange(batch_size, device=image_embeddings.device)

        loss_i2t = F.cross_entropy(logits_per_image, targets, label_smoothing=self.label_smoothing)
        loss_t2i = F.cross_entropy(logits_per_text, targets, label_smoothing=self.label_smoothing)
        loss = (loss_i2t + loss_t2i) / 2.0

        with torch.no_grad():
            pred_i2t = torch.argmax(logits_per_image, dim=-1)
            pred_t2i = torch.argmax(logits_per_text, dim=-1)
            acc_i2t = (pred_i2t == targets).float().mean().item()
            acc_t2i = (pred_t2i == targets).float().mean().item()

        metrics = {
            "loss_contrastive": loss.item(),
            "loss_i2t": loss_i2t.item(),
            "loss_t2i": loss_t2i.item(),
            "acc_i2t": acc_i2t,
            "acc_t2i": acc_t2i,
        }
        return loss, metrics


class MAEReconstructionLoss(nn.Module):
    """
    Masked Autoencoder (MAE) Reconstruction Loss.
    Computes MSE only over masked patches with per-patch normalization.
    """

    def __init__(self, norm_pix_loss: bool = True):
        super().__init__()
        self.norm_pix_loss = norm_pix_loss

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        pred: (B, N, patch_dim)
        target: (B, N, patch_dim)
        mask: (B, N) binary mask (1=masked, 0=visible)
        """
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target_normed = (target - mean) / (var + 1e-6) ** 0.5
        else:
            target_normed = target

        loss = (pred - target_normed) ** 2
        loss = loss.mean(dim=-1)  # (B, N)
        masked_loss = (loss * mask).sum() / (mask.sum() + 1e-6)

        # Compute Peak Signal-to-Noise Ratio (PSNR) metric approximation
        with torch.no_grad():
            mse_val = masked_loss.item()
            psnr = 10.0 * torch.log10(1.0 / torch.tensor(max(mse_val, 1e-8))).item()

        metrics = {
            "loss_mae": mse_val,
            "psnr": psnr,
            "masked_patches_ratio": mask.mean().item(),
        }
        return masked_loss, metrics


class CausalLanguageModelingLoss(nn.Module):
    """
    Causal Language Modeling (CLM) Loss with Label Smoothing for VQA & Captioning.
    """

    def __init__(self, ignore_index: int = 0, label_smoothing: float = 0.1):
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        logits: (B, L, vocab_size)
        labels: (B, L)
        """
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        vocab_size = shift_logits.shape[-1]
        loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )

        with torch.no_grad():
            preds = torch.argmax(shift_logits, dim=-1)
            valid_mask = shift_labels != self.ignore_index
            correct = (preds == shift_labels) & valid_mask
            token_acc = correct.sum().float() / (valid_mask.sum().float() + 1e-6)
            perplexity = torch.exp(loss.clamp(max=20.0)).item()

        metrics = {
            "loss_clm": loss.item(),
            "token_accuracy": token_acc.item(),
            "perplexity": perplexity,
        }
        return loss, metrics


class ImageTextMatchingLoss(nn.Module):
    """
    Image-Text Matching (ITM) Loss with Within-Batch Hard-Negative Mining.
    """

    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        itm_logits_pos: torch.Tensor,
        itm_logits_neg: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        itm_logits_pos: (B, 2) logits for matched pairs (ground truth = 1)
        itm_logits_neg: (B, 2) logits for unmatched negative pairs (ground truth = 0)
        """
        B = itm_logits_pos.shape[0]
        pos_targets = torch.ones(B, dtype=torch.long, device=itm_logits_pos.device)
        neg_targets = torch.zeros(B, dtype=torch.long, device=itm_logits_neg.device)

        all_logits = torch.cat([itm_logits_pos, itm_logits_neg], dim=0)
        all_targets = torch.cat([pos_targets, neg_targets], dim=0)

        loss = self.criterion(all_logits, all_targets)

        with torch.no_grad():
            preds = torch.argmax(all_logits, dim=-1)
            acc = (preds == all_targets).float().mean().item()

        metrics = {"loss_itm": loss.item(), "acc_itm": acc}
        return loss, metrics
