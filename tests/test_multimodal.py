"""
Unit Tests for Text Transformer, Perceiver Bridge, and Multimodal Foundation Model.
"""

import pytest
import torch

from config.model_config import ModelConfig
from src.models.foundation_model import MultiModalFoundationModel
from src.models.multimodal_bridge import (
    ContrastiveProjection,
    ImageTextMatchingHead,
    PerceiverResampler,
)
from src.models.text_transformer import (
    SimpleTokenizer,
    TextTransformerDecoder,
    TextTransformerEncoder,
)
from src.models.zoo import get_tiny_config


def test_simple_tokenizer():
    tokenizer = SimpleTokenizer(vocab_size=1000)
    text = "A red circle on blue background."
    encoded = tokenizer.encode(text, max_length=16, add_special_tokens=True, padding=True)
    assert len(encoded) == 16
    assert encoded[0] == tokenizer.token2id[tokenizer.BOS_TOKEN]

    decoded = tokenizer.decode(encoded, skip_special_tokens=True)
    assert "red" in decoded or "circle" in decoded


def test_text_encoder():
    encoder = TextTransformerEncoder()
    input_ids = torch.randint(0, 1000, (2, 16))
    hidden, pooled = encoder(input_ids)
    assert hidden.shape == (2, 16, 256)
    assert pooled.shape == (2, 256)


def test_text_decoder_and_generation():
    decoder = TextTransformerDecoder()
    tokenizer = SimpleTokenizer()
    input_ids = torch.randint(0, 1000, (2, 10))
    visual_context = torch.randn(2, 16, 256)

    logits, _ = decoder(input_ids, encoder_hidden_states=visual_context)
    assert logits.shape == (2, 10, decoder.config.vocab_size)

    # Autoregressive generate
    generated = decoder.generate(
        encoder_hidden_states=visual_context,
        tokenizer=tokenizer,
        max_new_tokens=8,
    )
    assert generated.shape[0] == 2
    assert generated.shape[1] >= 2


def test_perceiver_resampler():
    resampler = PerceiverResampler(embed_dim=256, num_query_tokens=16, num_layers=2)
    visual_tokens = torch.randn(2, 196, 256)
    out = resampler(visual_tokens)
    assert out.shape == (2, 16, 256)


def test_multimodal_foundation_model():
    cfg = get_tiny_config()
    model = MultiModalFoundationModel(cfg)

    imgs = torch.randn(2, 3, 224, 224)
    text_ids = torch.randint(0, 1000, (2, 16))

    # 1. Contrastive mode
    out_c = model.forward_contrastive(imgs, text_ids)
    assert "loss" in out_c
    assert not torch.isnan(out_c["loss"])

    # 2. VQA mode
    out_vqa = model.forward_vqa(imgs, question_ids=text_ids, answer_ids=text_ids)
    assert "loss" in out_vqa

    # 3. Caption mode
    out_cap = model.forward_caption(imgs, caption_ids=text_ids)
    assert "loss" in out_cap

    # 4. MAE mode
    out_mae = model.forward_mae(imgs)
    assert "loss" in out_mae
    assert "pred" in out_mae

    # 5. Zero-shot inference
    zs_res = model.zero_shot_classify(imgs[0], candidate_labels=["circle", "square", "car"])
    assert "top_prediction" in zs_res
    assert "top_confidence" in zs_res
