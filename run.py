"""
Unified CLI Entry Point for Multi-Modal Vision-Language Transformer & Foundation Model.

Subcommands:
  ui            Launch interactive Streamlit web dashboard
  api           Launch FastAPI REST API server
  train         Train foundation model (contrastive, mae, vqa, caption, or joint)
  eval          Run comprehensive benchmark evaluations
  demo          Run quick multimodal inference demo in terminal
  test          Run full pytest test suite
"""

import argparse
import os
import subprocess
import sys

import torch

from src.data.dataset import build_dataloaders
from src.data.synthetic_data import generate_geometric_sample
from src.engine.evaluator import MultiModalEvaluator
from src.engine.trainer import MultiModalTrainer
from src.inference.pipeline import MultiModalPipeline
from src.models.zoo import build_model


def cmd_ui():
    """Launch Streamlit Dashboard."""
    print("[*] Launching Streamlit Web Dashboard at http://localhost:8501 ...")
    cmd = [sys.executable, "-m", "streamlit", "run", "ui/app.py", "--server.port", "8501"]
    subprocess.run(cmd)


def cmd_api(port: int = 8000, host: str = "0.0.0.0"):
    """Launch FastAPI REST API."""
    print(f"[*] Launching FastAPI REST API at http://{host}:{port} (Swagger docs at /docs) ...")
    cmd = [sys.executable, "-m", "uvicorn", "api.server:app", "--host", host, "--port", str(port), "--reload"]
    subprocess.run(cmd)


def cmd_test():
    """Run PyTest test suite."""
    print("[*] Running PyTest Test Suite...")
    cmd = [sys.executable, "-m", "pytest", "tests/", "-v", "-s", "-p", "no:anyio"]
    res = subprocess.run(cmd)
    sys.exit(res.returncode)


def cmd_train(epochs: int = 3, mode: str = "contrastive", quick: bool = False):
    """Run model training."""
    num_samples = 40 if quick else 120
    batch_size = 8 if quick else 16
    print(f"[*] Generating synthetic dataset ({num_samples} samples)...")
    train_loader, val_loader, _ = build_dataloaders(
        num_samples=num_samples, batch_size=batch_size
    )

    preset = "tiny" if quick else "small"
    model = build_model(preset)

    trainer = MultiModalTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
    )
    print(f"[*] Training [{mode.upper()}] for {epochs} epochs on {trainer.device}...")
    trainer.fit(epochs=epochs, mode=mode)
    print("[+] Training complete!")


def cmd_eval():
    """Run benchmark evaluation."""
    print("[*] Evaluating MultiModal Foundation Model...")
    pipe = MultiModalPipeline("small")
    evaluator = MultiModalEvaluator(pipe.model)

    print("\n[+] 1. Profiling Speed & Throughput...")
    speed = evaluator.benchmark_speed_and_throughput(batch_size=8, num_iters=15)
    print(f"   - FPS: {speed['fps']} images/sec")
    print(f"   - Latency per Image: {speed['latency_ms_per_image']} ms")
    print(f"   - Device: {speed['device']}")
    if speed["peak_vram_mb"] > 0:
        print(f"   - Peak VRAM: {speed['peak_vram_mb']} MB")

    print("\n[+] 2. Evaluating Self-Supervised MAE Reconstruction...")
    _, val_loader, _ = build_dataloaders(num_samples=30, batch_size=6)
    mae_eval = evaluator.evaluate_mae_reconstruction(val_loader, mask_ratio=0.75)
    print(f"   - MAE Mask Ratio: {int(mae_eval['mae_mask_ratio'] * 100)}%")
    print(f"   - Reconstruction MSE: {mae_eval['reconstruction_mse']}")
    print(f"   - PSNR: {mae_eval['reconstruction_psnr_db']} dB")

    print("\n[+] 3. Evaluating Cross-Modal Retrieval...")
    ret_eval = evaluator.evaluate_retrieval(val_loader, max_samples=30)
    print(f"   - Image-to-Text Recall@1: {ret_eval['i2t_recall@1']}%")
    print(f"   - Text-to-Image Recall@1: {ret_eval['t2i_recall@1']}%")
    print(f"   - Mean Recall: {ret_eval['mean_recall']}%")


def cmd_demo():
    """Run terminal multimodal inference demo."""
    print("\n" + "=" * 60)
    print("[*] Multi-Modal Foundation Model Terminal Demo")
    print("=" * 60)

    pipe = MultiModalPipeline("small")
    sample = generate_geometric_sample(seed=777)
    img = sample["image"]
    print(f"\n[Generated Sample]: Ground Truth Label = '{sample['label']}'")

    print("\n1. Zero-Shot Open-Vocabulary Classification:")
    labels = ["circle", "square", "triangle", "star", "hexagon", "car", "tree"]
    zs = pipe.zero_shot_classify(img, candidate_labels=labels, generate_explanation=False)
    print(f"   Top Prediction: '{zs['top_prediction']}' (Confidence: {zs['top_confidence']*100:.1f}%)")
    print(f"   Top 3 Probabilities:")
    for k, v in list(zs["all_probabilities"].items())[:3]:
        print(f"     - {k:10s}: {v*100:.1f}%")

    print("\n2. Visual Question Answering (VQA):")
    vqa = pipe.answer_question(img, question="What shape is this?", generate_explanation=False)
    print(f"   Question: {vqa['question']}")
    print(f"   Answer:   {vqa['answer']}")

    print("\n3. Generative Image Captioning:")
    cap = pipe.generate_caption(img, max_new_tokens=24, generate_explanation=False)
    print(f"   Caption: \"{cap['caption']}\"")

    print("\n4. Self-Supervised MAE Reconstruction (75% Masked):")
    mae = pipe.reconstruct_mae(img, mask_ratio=0.75)
    print(f"   Mask Ratio:        {int(mae['mask_ratio']*100)}%")
    print(f"   Reconstruction MSE:{mae['loss_mse']}")
    print(f"   Peak SNR (PSNR):   {mae['psnr_db']} dB")
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Modal Vision-Language Transformer & Foundation Model Engine"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # UI
    subparsers.add_parser("ui", help="Launch Streamlit Web UI")

    # API
    api_parser = subparsers.add_parser("api", help="Launch FastAPI REST API server")
    api_parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    api_parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address (default: 0.0.0.0)")

    # Train
    train_parser = subparsers.add_parser("train", help="Train foundation model")
    train_parser.add_argument("--epochs", type=int, default=3, help="Epochs to train")
    train_parser.add_argument(
        "--mode",
        type=str,
        default="contrastive",
        choices=["contrastive", "mae", "vqa", "caption", "joint"],
        help="Training objective",
    )
    train_parser.add_argument("--quick", action="store_true", help="Quick run with smaller dataset")

    # Eval
    subparsers.add_parser("eval", help="Run benchmark evaluation")

    # Demo
    subparsers.add_parser("demo", help="Run multimodal inference terminal demo")

    # Test
    subparsers.add_parser("test", help="Run test suite")

    args = parser.parse_args()

    if args.command == "ui":
        cmd_ui()
    elif args.command == "api":
        cmd_api(port=args.port, host=args.host)
    elif args.command == "train":
        cmd_train(epochs=args.epochs, mode=args.mode, quick=args.quick)
    elif args.command == "eval":
        cmd_eval()
    elif args.command == "demo":
        cmd_demo()
    elif args.command == "test":
        cmd_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
