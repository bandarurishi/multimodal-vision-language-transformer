"""
Unit and Integration Tests for Inference Pipeline and FastAPI REST Server.
"""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.server import app, get_pipeline
from src.data.synthetic_data import generate_geometric_sample
from src.inference.pipeline import MultiModalPipeline


@pytest.fixture
def client():
    return TestClient(app)


def test_pipeline_zero_shot_and_vqa():
    pipe = MultiModalPipeline(model_or_preset="tiny")
    sample = generate_geometric_sample(seed=123)
    img = sample["image"]

    # Zero shot
    res_zs = pipe.zero_shot_classify(
        image=img,
        candidate_labels=["circle", "square", "triangle", "star", "hexagon"],
        generate_explanation=True,
    )
    assert "top_prediction" in res_zs
    assert "top_confidence" in res_zs
    assert res_zs["explanation_image"] is not None

    # VQA
    res_vqa = pipe.answer_question(
        image=img,
        question="What shape is this?",
        max_new_tokens=16,
        generate_explanation=True,
    )
    assert "answer" in res_vqa
    assert len(res_vqa["answer"]) > 0

    # Caption
    res_cap = pipe.generate_caption(
        image=img,
        max_new_tokens=16,
        generate_explanation=False,
    )
    assert "caption" in res_cap
    assert len(res_cap["caption"]) > 0

    # MAE Reconstruction
    res_mae = pipe.reconstruct_mae(image=img, mask_ratio=0.75)
    assert res_mae["reconstructed_image"] is not None
    assert "loss_mse" in res_mae
    assert "psnr_db" in res_mae


def test_api_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "total_parameters" in data


def test_api_predict_zero_shot(client):
    sample = generate_geometric_sample(seed=456)
    buf = io.BytesIO()
    sample["image"].save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/api/v1/predict/zero-shot",
        files={"image": ("test.png", buf, "image/png")},
        data={"candidate_labels": "circle, square, triangle, star, car"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "top_prediction" in data
    assert "top_confidence" in data
    assert "latency_ms" in data


def test_api_predict_vqa(client):
    sample = generate_geometric_sample(seed=789)
    buf = io.BytesIO()
    sample["image"].save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/api/v1/predict/vqa",
        files={"image": ("test.png", buf, "image/png")},
        data={"question": "What shape is this?", "max_tokens": 16},
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data


def test_api_mae_reconstruct(client):
    sample = generate_geometric_sample(seed=101)
    buf = io.BytesIO()
    sample["image"].save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/api/v1/ssl/reconstruct",
        files={"image": ("test.png", buf, "image/png")},
        data={"mask_ratio": 0.75},
    )
    assert response.status_code == 200
    data = response.json()
    assert "masked_image_base64" in data
    assert "reconstructed_image_base64" in data
    assert "psnr_db" in data
