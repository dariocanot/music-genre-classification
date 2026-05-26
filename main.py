"""
main.py – Quick 5-epoch ANN sanity check on FMA-small with wandb tracking.

Usage
─────
    python main.py                        # default settings
    python main.py --epochs 10            # override epochs
    python main.py --data_dir ./data      # custom data path
    python main.py --no_wandb             # offline / no wandb

This script:
  1. Logs into wandb
  2. Builds an AudioANN via utils.make()
  3. Trains for 5 epochs, logging every metric to wandb
  4. Runs validation and logs a confusion matrix
  5. Prints a classification report as a quick sanity-check conclusion
"""

import os
import random
import argparse

import numpy as np
import torch
import wandb

from train import train
from test import test
from utils.utils import make


# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────
def model_pipeline(cfg: dict, data_dir: str = "./data", use_wandb: bool = True):
    """
    End-to-end pipeline: init wandb → build model → train → evaluate.
    """
    init_kwargs = dict(project="fma-genre-classification", config=cfg)
    if not use_wandb:
        init_kwargs["mode"] = "disabled"

    with wandb.init(**init_kwargs):
        config = wandb.config

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n[*] Device: {device}")

        # ── Build everything ──
        model, train_loader, val_loader, criterion, optimizer = make(
            config, data_dir=data_dir, device=device
        )

        # Genre labels for the confusion matrix
        genre_labels = list(train_loader.dataset.mapping)
        print(f"[+] Training samples : {len(train_loader.dataset):,}")
        print(f"[+] Validation samples: {len(val_loader.dataset):,}")
        print(f"[+] Genres ({len(genre_labels)}): {genre_labels}\n")

        # ── Train ──
        history = train(
            model, train_loader, val_loader,
            criterion, optimizer, config,
            device=device,
            genre_labels=genre_labels,
        )

        # ── Final test set evaluation ──
        print("\n-- Test-set evaluation --")
        test(model, val_loader, device=device, save=False)

    return model, history


# ──────────────────────────────────────────────
# Entry-point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Quick ANN sanity-check on FMA-small")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Number of training epochs (default: 5)")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size (default: 128)")
    parser.add_argument("--learning_rate", type=float, default=1e-3,
                        help="Adam learning rate (default: 1e-3)")
    parser.add_argument("--dropout", type=float, default=0.3,
                        help="Dropout probability (default: 0.3)")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Path to preprocessed FMA data")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable wandb logging")
    args = parser.parse_args()

    seed_everything(42)

    config = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        model_type="ann",
        dataset="FMA-small",
        architecture="AudioANN-512-256-128",
        augment=False,  # keep augmentation off for this quick sanity check
    )

    print("=" * 60)
    print("  FMA Genre Classification – ANN Sanity Check (5 epochs)")
    print("=" * 60)

    # Login (will use WANDB_API_KEY env var or cached creds)
    if not args.no_wandb:
        wandb.login()

    model, history = model_pipeline(
        config, data_dir=args.data_dir, use_wandb=not args.no_wandb
    )

    # ── Quick conclusion to stdout ──
    print("\n" + "=" * 60)
    print("  CONCLUSION")
    print("=" * 60)
    print(f"  Final train loss : {history['train_loss'][-1]:.4f}")
    print(f"  Final train acc  : {history['train_acc'][-1]:.4f}")
    print(f"  Final val loss   : {history['val_loss'][-1]:.4f}")
    print(f"  Final val acc    : {history['val_acc'][-1]:.4f}")

    val_acc = history["val_acc"][-1]
    if val_acc > 0.40:
        verdict = ("[OK] The dataset is well-behaved. The ANN already exceeds "
                    "random-chance (12.5%) by a healthy margin after only "
                    "5 epochs, indicating that the mel-spectrogram features "
                    "carry discriminative information across genres.")
    elif val_acc > 0.20:
        verdict = ("[WARN] Moderate learning signal detected. The ANN is above "
                    "chance but accuracy is modest; a CNN or CRNN architecture "
                    "is recommended to exploit spectro-temporal structure.")
    else:
        verdict = ("[FAIL] The model struggles to learn. Check preprocessing, "
                    "label distribution, and data integrity.")

    print(f"\n  {verdict}")
    print("=" * 60)
