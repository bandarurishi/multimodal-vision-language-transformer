"""
Streamlit Web Dashboard for Multi-Modal Vision-Language Transformer & Foundation Model.
"""

import io
import time
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from config.model_config import LoRAConfig, TrainingConfig
from src.data.dataset import build_dataloaders
from src.data.synthetic_data import (
    generate_chart_document_sample,
    generate_geometric_sample,
    generate_object_sample,
)
from src.data.transforms import denormalize_image, pil_to_tensor
from src.engine.evaluator import MultiModalEvaluator
from src.engine.trainer import MultiModalTrainer
from src.explainability.attention_rollout import (
    compute_attention_rollout,
    overlay_attention_map,
)
from src.inference.pipeline import MultiModalPipeline
from src.models.peft_lora import (
    apply_lora_to_model,
    get_trainable_parameters_summary,
    merge_lora_weights,
)
from src.models.zoo import build_model


# Page Configuration
st.set_page_config(
    page_title="MultiModal Vision-Language Foundation Model Studio",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 12px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline():
    """Load cached multimodal pipeline."""
    return MultiModalPipeline(model_or_preset="small")


# Sidebar Settings
st.sidebar.title("🌌 UniVLM Foundation")
st.sidebar.markdown("**Vision-Language Transformer & SSL Model**")

pipeline = load_pipeline()
device_info = f"🚀 **Device:** `{pipeline.device}`"
if torch.cuda.is_available():
    device_info += f" ({torch.cuda.get_device_name(0)})"
st.sidebar.markdown(device_info)

param_info = get_trainable_parameters_summary(pipeline.model)
st.sidebar.metric("Total Parameters", f"{param_info['total_params']:,}")
st.sidebar.metric("Trainable %", f"{param_info['trainable_percentage']:.2f}%")

st.sidebar.markdown("---")
st.sidebar.subheader("🎨 Preset Sample Generator")
sample_type = st.sidebar.selectbox("Choose sample to load:", ["Geometric Shape", "Natural Object", "Business Chart"])

if "current_image" not in st.session_state:
    st.session_state.current_image = generate_geometric_sample(seed=42)["image"]

if st.sidebar.button("Generate & Load Sample"):
    if sample_type == "Geometric Shape":
        sample = generate_geometric_sample()
    elif sample_type == "Natural Object":
        sample = generate_object_sample()
    else:
        sample = generate_chart_document_sample()
    st.session_state.current_image = sample["image"]
    st.sidebar.success(f"Loaded: {sample['label']}")

st.markdown("<div class='main-header'>🌌 Multi-Modal Vision-Language Transformer Studio</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Self-Supervised Learning (MAE), Contrastive Alignment (InfoNCE), VQA, Generative Captioning & LoRA PEFT</div>", unsafe_allow_html=True)

# Main Navigation Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🎯 Zero-Shot Classifier",
    "💬 Visual Q&A",
    "📝 Image Captioning",
    "🔬 SSL MAE Playground",
    "🔍 Explainability Studio",
    "⚡ LoRA & Fine-Tuning",
    "📊 Benchmarks & Hardware",
])


# Shared Image Loader Function
def get_active_image() -> Image.Image:
    uploaded = st.file_uploader("Or Upload Custom Image (PNG/JPG):", type=["png", "jpg", "jpeg"], key="img_uploader")
    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        st.session_state.current_image = img
    return st.session_state.current_image


# =========================================================================
# TAB 1: Zero-Shot Classification
# =========================================================================
with tab1:
    st.subheader("🎯 Open-Vocabulary Zero-Shot Classification")
    col1, col2 = st.columns([1, 1.2])

    with col1:
        active_img = get_active_image()
        st.image(active_img, caption="Target Input Image", use_container_width=True)

    with col2:
        candidate_labels_str = st.text_input(
            "Candidate Class Labels (comma-separated):",
            value="circle, square, triangle, star, hexagon, tree, house, sun, car, cup, bar chart, pie chart",
        )
        prompt_template = st.text_input("Prompt Template:", value="a photo of a {}")
        show_attn = st.checkbox("Overlay Attention Rollout Map", value=True)

        if st.button("Run Zero-Shot Classification", type="primary"):
            labels = [l.strip() for l in candidate_labels_str.split(",") if l.strip()]
            with st.spinner("Classifying image across prompt embeddings..."):
                t0 = time.time()
                res = pipeline.zero_shot_classify(
                    active_img, candidate_labels=labels, prompt_template=prompt_template, generate_explanation=show_attn
                )
                latency = (time.time() - t0) * 1000.0

            st.success(f"**Top Prediction:** `{res['top_prediction']}` ({res['top_confidence'] * 100:.1f}% confidence in {latency:.1f}ms)")

            # Probabilities Chart
            prob_df = pd.DataFrame(
                list(res["all_probabilities"].items())[:8], columns=["Class", "Probability"]
            )
            prob_df["Probability (%)"] = prob_df["Probability"] * 100.0
            st.bar_chart(prob_df.set_index("Class")["Probability (%)"])

            if show_attn and res.get("explanation_image"):
                st.image(res["explanation_image"], caption="ViT Attention Rollout Saliency", use_container_width=True)


# =========================================================================
# TAB 2: Visual Question Answering (VQA)
# =========================================================================
with tab2:
    st.subheader("💬 Visual Question Answering & Reasoning")
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.image(get_active_image(), caption="Context Image", use_container_width=True)

    with col2:
        question_text = st.text_input(
            "Ask a question about the image:",
            value="What object or shape is depicted in the center?",
        )
        vqa_temp = st.slider("Temperature:", min_value=0.1, max_value=1.5, value=0.7, step=0.05, key="vqa_temp")
        vqa_tokens = st.slider("Max Tokens:", min_value=8, max_value=64, value=32, key="vqa_tokens")

        if st.button("Generate Answer", type="primary"):
            with st.spinner("Processing visual features with Perceiver Resampler & Causal Decoder..."):
                t0 = time.time()
                res = pipeline.answer_question(
                    get_active_image(),
                    question=question_text,
                    max_new_tokens=vqa_tokens,
                    temperature=vqa_temp,
                    generate_explanation=True,
                )
                latency = (time.time() - t0) * 1000.0

            st.markdown(
                f"""
                <div class='metric-card'>
                    <h4>💡 Model Response:</h4>
                    <p style='font-size: 1.2rem; font-weight: 600; color: #1E3A8A;'>{res['answer']}</p>
                    <small>⏱️ Latency: {latency:.1f}ms</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if res.get("explanation_image"):
                st.image(res["explanation_image"], caption="Visual Attention Focus", use_container_width=True)


# =========================================================================
# TAB 3: Autoregressive Image Captioning
# =========================================================================
with tab3:
    st.subheader("📝 Generative Image Captioning")
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.image(get_active_image(), caption="Input Image", use_container_width=True)

    with col2:
        cap_temp = st.slider("Sampling Temperature:", 0.1, 1.5, 0.8, 0.05, key="cap_temp")
        cap_top_p = st.slider("Nucleus Sampling (Top-p):", 0.1, 1.0, 0.9, 0.05, key="cap_top_p")
        cap_top_k = st.slider("Top-K Filtering:", 0, 100, 40, key="cap_top_k")
        cap_max_tokens = st.slider("Max Caption Length:", 8, 64, 32, key="cap_len")

        if st.button("Generate Caption", type="primary"):
            with st.spinner("Autoregressively generating caption tokens..."):
                t0 = time.time()
                res = pipeline.generate_caption(
                    get_active_image(),
                    max_new_tokens=cap_max_tokens,
                    temperature=cap_temp,
                    top_k=cap_top_k,
                    top_p=cap_top_p,
                    generate_explanation=True,
                )
                latency = (time.time() - t0) * 1000.0

            st.markdown(
                f"""
                <div class='metric-card'>
                    <h4>📖 Generated Caption:</h4>
                    <p style='font-size: 1.25rem; font-weight: 600; color: #047857;'>"{res['caption']}"</p>
                    <small>⏱️ Latency: {latency:.1f}ms</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if res.get("explanation_image"):
                st.image(res["explanation_image"], caption="Visual Saliency Map", use_container_width=True)


# =========================================================================
# TAB 4: SSL Masked Autoencoder (MAE) Playground
# =========================================================================
with tab4:
    st.subheader("🔬 Self-Supervised Masked Autoencoder (MAE) Playground")
    st.markdown(
        "Explore how the Vision Transformer reconstructs missing image content from as few as 25% visible patches (75% random masking) using self-supervised masked image modeling."
    )

    mask_ratio = st.slider(
        "Patch Masking Ratio (Fraction of patches hidden):",
        min_value=0.10,
        max_value=0.90,
        value=0.75,
        step=0.05,
    )

    if st.button("Run MAE Masking & Reconstruction", type="primary"):
        with st.spinner("Encoding visible patches and decoding reconstruction..."):
            res = pipeline.reconstruct_mae(get_active_image(), mask_ratio=mask_ratio)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(res["original_image"], caption="1. Original Ground Truth", use_container_width=True)
        with c2:
            st.image(res["masked_image"], caption=f"2. Masked Input ({int(mask_ratio * 100)}% Hidden)", use_container_width=True)
        with c3:
            st.image(res["reconstructed_image"], caption="3. MAE Reconstructed Output", use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Masking Ratio", f"{int(mask_ratio * 100)}%")
        m2.metric("Reconstruction MSE", f"{res['loss_mse']:.4f}")
        m3.metric("Peak SNR (PSNR)", f"{res['psnr_db']:.2f} dB")


# =========================================================================
# TAB 5: Explainability Studio
# =========================================================================
with tab5:
    st.subheader("🔍 Vision Transformer Attention Rollout & Saliency")
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.image(get_active_image(), caption="Target Image", use_container_width=True)

    with col2:
        colormap = st.selectbox("Heatmap Colormap:", ["jet", "viridis", "plasma", "inferno", "magma"])
        discard_ratio = st.slider("Discard Lowest Attention Ratio:", 0.5, 0.99, 0.90, 0.01)
        head_fusion = st.selectbox("Head Fusion Strategy:", ["mean", "max", "min"])
        overlay_alpha = st.slider("Overlay Transparency (Alpha):", 0.1, 0.9, 0.5, 0.05)

        if st.button("Compute Multi-Layer Attention Rollout", type="primary"):
            tensor_img = pil_to_tensor(get_active_image()).to(pipeline.device)
            with torch.no_grad():
                _, _, _, attns = pipeline.model.encode_image(tensor_img, return_all_attentions=True)
                rollout = compute_attention_rollout(
                    attns, discard_ratio=discard_ratio, head_fusion=head_fusion
                )
                blended = overlay_attention_map(
                    get_active_image(), rollout, alpha=overlay_alpha, colormap=colormap
                )

            st.image(blended, caption=f"Attention Rollout ({colormap.upper()})", use_container_width=True)


# =========================================================================
# TAB 6: LoRA Fine-Tuning Studio
# =========================================================================
with tab6:
    st.subheader("⚡ Parameter-Efficient Fine-Tuning (PEFT) with LoRA")
    st.markdown("Inject Low-Rank Adaptation (LoRA) adapters and fine-tune on synthetic multimodal data.")

    c1, c2 = st.columns(2)
    with c1:
        lora_r = st.slider("LoRA Rank (r):", min_value=2, max_value=32, value=8, step=2)
        lora_alpha = st.slider("LoRA Alpha (scaling):", min_value=4.0, max_value=64.0, value=16.0, step=4.0)
        target_mods = st.multiselect(
            "Target Projection Modules:",
            ["q_proj", "v_proj", "out_proj", "fc1", "fc2"],
            default=["q_proj", "v_proj", "out_proj"],
        )

        if st.button("Inject LoRA Adapters"):
            cfg = LoRAConfig(r=lora_r, lora_alpha=lora_alpha, target_modules=target_mods)
            _, summary = apply_lora_to_model(pipeline.model, config=cfg)
            st.success(f"LoRA Injected! Trainable params: {summary['trainable_params']:,} ({summary['trainable_percentage']:.2f}%)")

    with c2:
        st.markdown("#### 🏃 Live Training Runner")
        train_epochs = st.slider("Epochs to train:", 1, 5, 2)
        train_mode = st.selectbox("Training Objective:", ["contrastive", "mae", "vqa", "caption", "joint"])

        if st.button("Start Fine-Tuning Run", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            chart_placeholder = st.empty()

            train_loader, val_loader, _ = build_dataloaders(num_samples=60, batch_size=8)
            trainer = MultiModalTrainer(
                model=pipeline.model,
                config=TrainingConfig(learning_rate=3e-4, max_epochs=train_epochs),
                train_dataloader=train_loader,
                val_dataloader=val_loader,
            )

            loss_history = []
            for ep in range(1, train_epochs + 1):
                status_text.text(f"Training Epoch {ep}/{train_epochs} [{train_mode.upper()}]...")
                metrics = trainer.train_epoch(ep, mode=train_mode)
                loss_history.append(metrics["loss"])
                progress_bar.progress(ep / train_epochs)
                chart_placeholder.line_chart(pd.DataFrame({"Training Loss": loss_history}))

            status_text.success("🎉 Fine-Tuning Completed Successfully!")


# =========================================================================
# TAB 7: Benchmark & Hardware Diagnostics
# =========================================================================
with tab7:
    st.subheader("📊 Benchmark Suite & Hardware Diagnostics")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 💻 Compute Hardware")
        st.write(f"- **Device:** `{pipeline.device}`")
        if torch.cuda.is_available():
            st.write(f"- **GPU Model:** `{torch.cuda.get_device_name(0)}`")
            st.write(f"- **VRAM Available:** `{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB`")
            st.write(f"- **CUDA Version:** `{torch.version.cuda}`")
        else:
            st.write("- **Mode:** CPU Execution")

        st.markdown("#### 📐 Model Complexity")
        st.write(f"- **Architecture:** `{pipeline.model.config.model_name}`")
        st.write(f"- **Vision Embedding Dim:** `{pipeline.model.config.vision.embed_dim}`")
        st.write(f"- **Text Embedding Dim:** `{pipeline.model.config.text.embed_dim}`")
        st.write(f"- **Cross-Attention Heads:** `{pipeline.model.config.bridge.cross_attention_heads}`")

    with c2:
        st.markdown("#### ⚡ Throughput & Latency Profiler")
        if st.button("Run Speed Benchmark"):
            evaluator = MultiModalEvaluator(pipeline.model)
            with st.spinner("Benchmarking batched throughput on active hardware..."):
                bench = evaluator.benchmark_speed_and_throughput(batch_size=8, num_iters=15)

            st.metric("Throughput (FPS)", f"{bench['fps']} img/s")
            st.metric("Latency per Image", f"{bench['latency_ms_per_image']} ms")
            if bench['peak_vram_mb'] > 0:
                st.metric("Peak VRAM Used", f"{bench['peak_vram_mb']} MB")
