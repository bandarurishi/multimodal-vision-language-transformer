"""
Vision Transforms and Augmentation Pipelines for Self-Supervised and Multimodal Learning.
"""

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224) -> T.Compose:
    """Standard training transforms with RandomResizedCrop and Flip."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(image_size: int = 224) -> T.Compose:
    """Standard evaluation transforms."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_ssl_mae_transforms(image_size: int = 224) -> T.Compose:
    """Self-supervised learning transforms with heavy color jitter & crops."""
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert normalized PyTorch image tensor (3, H, W) or (1, 3, H, W)
    back to uint8 RGB numpy array (H, W, 3).
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    tensor = tensor.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0.0, 1.0)
    arr = tensor.permute(1, 2, 0).numpy()
    return (arr * 255.0).astype(np.uint8)


def pil_to_tensor(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Convert a PIL Image to a normalized model input tensor (1, 3, H, W)."""
    transform = get_eval_transforms(image_size)
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0)
    return tensor
