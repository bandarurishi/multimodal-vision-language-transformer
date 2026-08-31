"""
FastAPI REST API Server for Multi-Modal Foundation Model.

Provides RESTful endpoints for:
- Zero-shot classification
- Visual Question Answering (VQA)
- Image Captioning
- Self-Supervised MAE Reconstruction
- Parameter-Efficient Fine-Tuning (LoRA)
- Benchmarking and Model Diagnostics.
"""

import base64
import io
import time
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image

from config.model_config import LoRAConfig
from src.inference.pipeline import MultiModalPipeline
from src.models.peft_lora import apply_lora_to_model, get_trainable_parameters_summary


# Initialize FastAPI application
app = FastAPI(
    title="Multi-Modal Vision-Language Foundation Model API",
    description="Enterprise REST API for Zero-Shot Recognition, VQA, Autoregressive Captioning, and Self-Supervised MAE Reconstruction.",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Pipeline Singleton
_pipeline: Optional[MultiModalPipeline] = None


def get_pipeline() -> MultiModalPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MultiModalPipeline(model_or_preset="small")
    return _pipeline


# Request / Response Schemas
class HealthResponse(BaseModel):
    status: str
    model_name: str
    device: str
    cuda_available: bool
    gpu_name: Optional[str]
    total_parameters: int
    trainable_parameters: int


class ZeroShotResponse(BaseModel):
    top_prediction: str
    top_confidence: float
    all_probabilities: Dict[str, float]
    latency_ms: float


class VQAResponse(BaseModel):
    question: str
    answer: str
    latency_ms: float


class CaptionResponse(BaseModel):
    caption: str
    latency_ms: float


class MAEReconstructionResponse(BaseModel):
    mask_ratio: float
    loss_mse: float
    psnr_db: float
    masked_image_base64: str
    reconstructed_image_base64: str
    latency_ms: float


class LoRAApplyRequest(BaseModel):
    r: int = Field(default=8, ge=1, le=64)
    lora_alpha: float = Field(default=16.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: List[str] = Field(default=["q_proj", "v_proj", "out_proj"])


class LoRAApplyResponse(BaseModel):
    success: bool
    summary: Dict[str, float]
    message: str


def image_to_base64(img: Image.Image) -> str:
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Diagnostics"])
def health_check():
    """System health check and hardware diagnostics."""
    pipe = get_pipeline()
    params = get_trainable_parameters_summary(pipe.model)
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None

    return HealthResponse(
        status="healthy",
        model_name=pipe.model.config.model_name,
        device=str(pipe.device),
        cuda_available=cuda_avail,
        gpu_name=gpu_name,
        total_parameters=params["total_params"],
        trainable_parameters=params["trainable_params"],
    )


@app.post("/api/v1/predict/zero-shot", response_model=ZeroShotResponse, tags=["Inference"])
async def zero_shot_classification(
    image: UploadFile = File(...),
    candidate_labels: str = Form("circle, square, triangle, star, car, tree, house, chart"),
    prompt_template: str = Form("a photo of a {}"),
):
    """Zero-shot open-vocabulary image classification."""
    try:
        t0 = time.time()
        pipe = get_pipeline()
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")

        labels = [l.strip() for l in candidate_labels.split(",") if l.strip()]
        if not labels:
            raise HTTPException(status_code=400, detail="At least one candidate label is required.")

        res = pipe.zero_shot_classify(
            image=pil_img,
            candidate_labels=labels,
            prompt_template=prompt_template,
            generate_explanation=False,
        )
        latency = (time.time() - t0) * 1000.0

        return ZeroShotResponse(
            top_prediction=res["top_prediction"],
            top_confidence=res["top_confidence"],
            all_probabilities=res["all_probabilities"],
            latency_ms=round(latency, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/vqa", response_model=VQAResponse, tags=["Inference"])
async def visual_question_answering(
    image: UploadFile = File(...),
    question: str = Form("What object or shape is in the image?"),
    max_tokens: int = Form(32),
):
    """Visual Question Answering on an uploaded image."""
    try:
        t0 = time.time()
        pipe = get_pipeline()
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")

        res = pipe.answer_question(
            image=pil_img,
            question=question,
            max_new_tokens=max_tokens,
            generate_explanation=False,
        )
        latency = (time.time() - t0) * 1000.0

        return VQAResponse(
            question=res["question"],
            answer=res["answer"],
            latency_ms=round(latency, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/caption", response_model=CaptionResponse, tags=["Inference"])
async def generate_caption(
    image: UploadFile = File(...),
    max_tokens: int = Form(32),
    temperature: float = Form(0.8),
):
    """Autoregressive caption generation conditioned on visual context."""
    try:
        t0 = time.time()
        pipe = get_pipeline()
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")

        res = pipe.generate_caption(
            image=pil_img,
            max_new_tokens=max_tokens,
            temperature=temperature,
            generate_explanation=False,
        )
        latency = (time.time() - t0) * 1000.0

        return CaptionResponse(
            caption=res["caption"],
            latency_ms=round(latency, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/ssl/reconstruct", response_model=MAEReconstructionResponse, tags=["Self-Supervised MAE"])
async def mae_reconstruction(
    image: UploadFile = File(...),
    mask_ratio: float = Form(0.75),
):
    """Self-supervised Masked Autoencoder patch reconstruction."""
    try:
        t0 = time.time()
        pipe = get_pipeline()
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")

        res = pipe.reconstruct_mae(image=pil_img, mask_ratio=mask_ratio)
        latency = (time.time() - t0) * 1000.0

        return MAEReconstructionResponse(
            mask_ratio=res["mask_ratio"],
            loss_mse=res["loss_mse"],
            psnr_db=res["psnr_db"],
            masked_image_base64=image_to_base64(res["masked_image"]),
            reconstructed_image_base64=image_to_base64(res["reconstructed_image"]),
            latency_ms=round(latency, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/train/lora", response_model=LoRAApplyResponse, tags=["Fine-Tuning"])
def apply_lora(req: LoRAApplyRequest):
    """Inject Low-Rank Adaptation (LoRA) adapters into the active foundation model."""
    try:
        pipe = get_pipeline()
        cfg = LoRAConfig(
            r=req.r,
            lora_alpha=req.lora_alpha,
            lora_dropout=req.lora_dropout,
            target_modules=req.target_modules,
        )
        _, summary = apply_lora_to_model(pipe.model, config=cfg)

        return LoRAApplyResponse(
            success=True,
            summary=summary,
            message=f"LoRA adapters successfully injected with rank r={req.r}.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
