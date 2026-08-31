"""
PyTorch Dataset and Dynamic Batch Collation for Multi-Modal Foundation Model.

Supports:
- Image + Caption pairs for Contrastive and Generative Captioning
- Image + Question + Answer pairs for Visual Question Answering (VQA)
- Raw Image tensors for Self-Supervised Masked Autoencoding (MAE).
"""

from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.synthetic_data import generate_synthetic_dataset
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.models.text_transformer import SimpleTokenizer


class MultiModalDataset(Dataset):
    """Unified Multimodal Dataset."""

    def __init__(
        self,
        samples: Optional[List[Dict]] = None,
        transform: Optional[Callable] = None,
        tokenizer: Optional[SimpleTokenizer] = None,
        max_seq_length: int = 64,
        is_train: bool = True,
    ):
        self.samples = samples or []
        self.transform = transform or (
            get_train_transforms() if is_train else get_eval_transforms()
        )
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        item = self.samples[idx]

        # Load image
        if "image" in item and isinstance(item["image"], Image.Image):
            image = item["image"]
        elif "image_path" in item:
            image = Image.open(item["image_path"]).convert("RGB")
        else:
            # Fallback blank image
            image = Image.new("RGB", (224, 224), (200, 200, 200))

        if image.mode != "RGB":
            image = image.convert("RGB")

        image_tensor = self.transform(image)

        # Text Caption
        caption = item.get("caption", f"A photo of a {item.get('label', 'object')}.")
        caption_ids = self.tokenizer.encode(
            caption,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            padding=True,
            return_tensors="pt",
        )

        # VQA question / answer
        qa_pairs = item.get("qa_pairs", [])
        if qa_pairs:
            qa = qa_pairs[idx % len(qa_pairs)]
            question_text = qa["question"]
            answer_text = qa["answer"]
        else:
            question_text = f"What is in the image?"
            answer_text = f"It is a {item.get('label', 'object')}."

        question_ids = self.tokenizer.encode(
            question_text,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            padding=True,
            return_tensors="pt",
        )

        answer_ids = self.tokenizer.encode(
            answer_text,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            padding=True,
            return_tensors="pt",
        )

        return {
            "image": image_tensor,
            "text_ids": caption_ids,
            "caption_ids": caption_ids,
            "caption_text": caption,
            "question_ids": question_ids,
            "question_text": question_text,
            "answer_ids": answer_ids,
            "answer_text": answer_text,
            "label": item.get("label", "unknown"),
            "category": item.get("category", "general"),
            "id": item.get("id", idx),
        }


def collate_multimodal_batch(batch: List[Dict]) -> Dict[str, Union[torch.Tensor, List]]:
    """Collate individual items into a batched dictionary."""
    images = torch.stack([b["image"] for b in batch], dim=0)
    text_ids = torch.stack([b["text_ids"] for b in batch], dim=0)
    caption_ids = torch.stack([b["caption_ids"] for b in batch], dim=0)
    question_ids = torch.stack([b["question_ids"] for b in batch], dim=0)
    answer_ids = torch.stack([b["answer_ids"] for b in batch], dim=0)

    captions = [b["caption_text"] for b in batch]
    questions = [b["question_text"] for b in batch]
    answers = [b["answer_text"] for b in batch]
    labels = [b["label"] for b in batch]
    categories = [b["category"] for b in batch]

    return {
        "image": images,
        "text_ids": text_ids,
        "caption_ids": caption_ids,
        "caption_text": captions,
        "question_ids": question_ids,
        "question_text": questions,
        "answer_ids": answer_ids,
        "answer_text": answers,
        "labels": labels,
        "categories": categories,
    }


def build_dataloaders(
    num_samples: int = 150,
    batch_size: int = 16,
    train_split: float = 0.8,
    num_workers: int = 0,
    save_dir: Optional[str] = "data/synthetic_multimodal",
) -> Tuple[DataLoader, DataLoader, SimpleTokenizer]:
    """
    Generate synthetic data and create training & validation dataloaders.
    """
    raw_samples = generate_synthetic_dataset(num_samples=num_samples, save_dir=save_dir)
    tokenizer = SimpleTokenizer()

    num_train = int(len(raw_samples) * train_split)
    train_samples = raw_samples[:num_train]
    val_samples = raw_samples[num_train:]

    train_dataset = MultiModalDataset(
        samples=train_samples,
        transform=get_train_transforms(),
        tokenizer=tokenizer,
        is_train=True,
    )
    val_dataset = MultiModalDataset(
        samples=val_samples,
        transform=get_eval_transforms(),
        tokenizer=tokenizer,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_multimodal_batch,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_multimodal_batch,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, tokenizer
