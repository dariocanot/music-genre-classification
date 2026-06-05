"""
main.py – Train and evaluate the ImprovedCNN + SE Attention model on GTZAN data.

Usage
─────
    python main.py                                   # defaults (ImprovedCNN, data in ./data)
    python main.py --data_dir ./data                 # explicit data path
    python main.py --epochs 100 --batch_size 32      # override hyper-params
    python main.py --architecture SingleCNN          # use baseline architecture
    python main.py --no_wandb                        # disable wandb tracking
    python main.py --test_only --checkpoint ./best_model.pth  # evaluate only

This script:
  1. (Optionally) logs into wandb for experiment tracking
  2. Loads pre-split mel-spectrogram NPZ files from --data_dir
  3. Builds an ImprovedCNN+SE (or SingleCNN) model via utils.make()
  4. Trains with cosine LR annealing (5-epoch warmup) + early stopping (patience=15)
  5. Evaluates on the held-out test set at segment-level and track-level (hard + soft vote)
  6. Prints full classification reports
"""

import os
import random
import argparse

import numpy as np
import torch

from train import train
from test.test import test, test_with_track_voting
from utils import utils

# Optional wandb import
try:
    import wandb
    # Some environments may have a placeholder wandb without the full API.
    if not (hasattr(wandb, 'init') and hasattr(wandb, 'login')):
        _WANDB_AVAILABLE = False
    else:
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
     criterion, optimizer, mapping) = utils.make(config, data_dir=data_dir,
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
    test_track_ids = test_loader.dataset.track_ids
    test_with_track_voting(
        model, test_loader, device=device,
        genre_labels=genre_labels, track_ids=test_track_ids,
    )

    if run is not None:
        run.finish()

    return model, history


# ──────────────────────────────────────────────
# Entry-point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CNN for music genre classification (GTZAN / FMA)")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Path to directory with gtzan_mel_*.npz or fma_mel_*.npz files (default: ./data)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Max number of training epochs (default: 100)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--learning_rate", type=float, default=1e-3,
                        help="Initial Adam learning rate (default: 1e-3)")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help="Adam weight decay / L2 regularisation (default: 1e-4)")
    parser.add_argument("--dropout", type=float, default=0.25,
                        help="Dropout probability (default: 0.25)")
    parser.add_argument("--early_stop_patience", type=int, default=15,
                        help="Early stopping patience in epochs (default: 15)")
    parser.add_argument("--architecture", type=str, default="ImprovedCNN",
                        choices=["ImprovedCNN", "SingleCNN"],
                        help="Model architecture (default: ImprovedCNN)")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="Label smoothing factor for CrossEntropyLoss (default: 0.1)")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable wandb logging")
    parser.add_argument("--augment", action="store_true", default=True,
                        help="Enable training data augmentation (default: True)")
    parser.add_argument("--no_augment", action="store_true",
                        help="Disable training data augmentation")
    parser.add_argument("--mixup_alpha", type=float, default=0.0,
                        help="Mixup interpolation alpha (0 to disable, default: 0.0)")
    args = parser.parse_args()

    seed_everything(35)

    config = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        early_stop_patience=args.early_stop_patience,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        augment=not args.no_augment,
        dataset="GTZAN",
        architecture=args.architecture,
    )

    print("\n")
    print(f"  Music Genre Classification - {args.architecture} (GTZAN)")
    print("\n")

    use_wandb = not args.no_wandb
    if use_wandb and _WANDB_AVAILABLE:
        try:
            # Some wandb installations (or mocks) may not expose login()
            # Guard the call to avoid hard crashes in CI or constrained envs.
            if hasattr(wandb, 'login'):
                wandb.login()
        except Exception:
            pass

    model, history = model_pipeline(
        config, data_dir=args.data_dir, use_wandb=use_wandb,
    )

    # ── Summary ──
    print("\n")
    print("  TRAINING SUMMARY")
    print("\n")
    print(f"  Final train loss : {history['train_loss'][-1]:.4f}")
    print(f"  Final train acc  : {history['train_acc'][-1]:.4f}")
    print(f"  Final val loss   : {history['val_loss'][-1]:.4f}")
    print(f"  Final val acc    : {history['val_acc'][-1]:.4f}")
    best_val = max(history['val_acc'])
    best_ep  = history['val_acc'].index(best_val) + 1
    print(f"  Best val acc     : {best_val:.4f}  (epoch {best_ep})")
    print("\n")
