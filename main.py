"""
main.py – Train & evaluate the SingleCNN on FMA-small mel-spectrogram data.

Usage
─────
    python main.py                              # defaults (./data)
    python main.py --data_dir ./data            # explicit data path
    python main.py --epochs 40 --batch_size 32  # override hyper-params
    python main.py --no_wandb                   # disable wandb tracking

This script:
  1. (Optionally) logs into wandb
  2. Loads pre-split FMA mel-spectrogram NPZ files from --data_dir
  3. Builds a SingleCNN via utils.make()
  4. Trains for the configured number of epochs
  5. Evaluates on the held-out test set and prints a classification report
"""

import os
import random
import argparse

import numpy as np
import torch

from train import train
from test import test
from utils.utils import make

# Optional wandb import
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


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
def model_pipeline(cfg: dict, data_dir: str = "./data",
                   use_wandb: bool = True):
    """
    End-to-end: init wandb → build model → train → evaluate on test set.
    """
    if use_wandb and _WANDB_AVAILABLE:
        run = wandb.init(project="music-genre-cnn", config=cfg)
        config = wandb.config
    else:
        # Create a simple namespace so the rest of the code works identically
        class _Cfg:
            pass
        config = _Cfg()
        for k, v in cfg.items():
            setattr(config, k, v)
        run = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Device: {device}")

    # ── Build everything ──
    (model, train_loader, val_loader, test_loader,
     criterion, optimizer, mapping) = make(config, data_dir=data_dir,
                                           device=device)

    genre_labels = list(mapping)
    print(f"[+] Training samples  : {len(train_loader.dataset):,}")
    print(f"[+] Validation samples: {len(val_loader.dataset):,}")
    print(f"[+] Test samples      : {len(test_loader.dataset):,}")
    print(f"[+] Genres ({len(genre_labels)}): {genre_labels}\n")

    # ── Train ──
    history = train(
        model, train_loader, val_loader,
        criterion, optimizer, config,
        device=device,
        genre_labels=genre_labels,
    )

    # ── Test-set evaluation ──
    print("\n── Test-set evaluation ──")
    test(model, test_loader, device=device, genre_labels=genre_labels)

    if run is not None:
        run.finish()

    return model, history


# ──────────────────────────────────────────────
# Entry-point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train SingleCNN for music genre classification (FMA-small)")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Path to directory with fma_mel_*.npz files (default: ./data)")
    parser.add_argument("--epochs", type=int, default=40,
                        help="Number of training epochs (default: 40)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Adam learning rate (default: 1e-4)")
    parser.add_argument("--dropout", type=float, default=0.3,
                        help="Dropout probability (default: 0.3)")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable wandb logging")
    parser.add_argument("--augment", action="store_true", default=True,
                        help="Enable training data augmentation (default: True)")
    parser.add_argument("--no_augment", action="store_true",
                        help="Disable training data augmentation")
    args = parser.parse_args()

    seed_everything(42)

    config = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        augment=not args.no_augment,
        dataset="FMA-small",
        architecture="SingleCNN",
    )

    print("=" * 60)
    print("  Music Genre Classification – SingleCNN (FMA-small)")
    print("=" * 60)

    use_wandb = not args.no_wandb
    if use_wandb and _WANDB_AVAILABLE:
        wandb.login()

    model, history = model_pipeline(
        config, data_dir=args.data_dir, use_wandb=use_wandb,
    )

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Final train loss : {history['train_loss'][-1]:.4f}")
    print(f"  Final train acc  : {history['train_acc'][-1]:.4f}")
    print(f"  Final val loss   : {history['val_loss'][-1]:.4f}")
    print(f"  Final val acc    : {history['val_acc'][-1]:.4f}")
    print("=" * 60)
