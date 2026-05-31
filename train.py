"""
train.py  --  Training pipeline for the SimpleCNN on FMA-Small mel-spectrograms.

Usage:
    python train.py                          # default: 50 epochs, bs=32, lr=1e-3, augment ON
    python train.py --epochs 30 --lr 1e-4    # override any hyperparameter
    python train.py --no_augment             # disable augmentation

What this script does:
    1. Initialises a Weights & Biases run (offline-safe) and logs every metric.
    2. Trains SimpleCNN with a cosine-annealing LR schedule.
    3. Tracks best validation accuracy and saves the best checkpoint.
    4. After training, loads the best checkpoint and evaluates on the TEST split.
    5. Prints a full performance recap:  per-class precision / recall / F1,
       overall accuracy, confusion matrix, and training curves summary.

Outputs:
    best_simple_cnn.pth     -- best model weights (by val accuracy)
    wandb/                  -- local W&B logs (synced if online)
"""

import os
import random
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm
from sklearn.metrics import classification_report, confusion_matrix

import wandb

from utils.utils import make, get_data, make_loader

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────────────────────────────────────
# Training helpers
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run a single training epoch. Returns average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Evaluate model on a data loader.
    Returns:
        segment_loss: average cross entropy loss per segment
        segment_acc: average accuracy per segment
        track_acc: average accuracy per track (averaging segment probabilities)
        all_preds: numpy array of all segment predictions
        all_labels: numpy array of all segment ground truth labels
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Softmax probabilities for track-level aggregation
        probs = torch.softmax(outputs, dim=1)
        all_probs.extend(probs.cpu().numpy())

    segment_loss = running_loss / total
    segment_acc = correct / total
    
    # Calculate Track-Level Accuracy
    track_acc = segment_acc  # Fallback
    dataset = loader.dataset
    if hasattr(dataset, "track_ids") and len(all_probs) == len(dataset.track_ids):
        track_ids = dataset.track_ids
        unique_tracks = np.unique(track_ids)
        track_correct = 0
        
        for tid in unique_tracks:
            # Gather indices of segments belonging to this track ID
            idxs = np.where(track_ids == tid)[0]
            
            # Average segment probabilities
            avg_probs = np.mean([all_probs[i] for i in idxs], axis=0)
            track_pred = np.argmax(avg_probs)
            
            # The ground truth label for all segments of this track is identical
            track_true = dataset.y[idxs[0]]
            
            if track_pred == track_true:
                track_correct += 1
                
        track_acc = track_correct / len(unique_tracks)

    return segment_loss, segment_acc, track_acc, np.array(all_preds), np.array(all_labels)


# ──────────────────────────────────────────────────────────────────────────────
# Performance recap
# ──────────────────────────────────────────────────────────────────────────────

def print_recap(history, test_loss, test_acc, test_track_acc, test_preds, test_labels, genre_names, elapsed):
    """Print a comprehensive recap of training results, including segment and track metrics."""

    sep = "=" * 70
    print("\n" + sep)
    print("  TRAINING PERFORMANCE RECAP")
    print(sep)

    # -- Training history summary --
    print("\n--- Training History ---")
    print(f"  {'Epoch':>5}  {'Train Loss':>11}  {'Train Acc':>10}  {'Val Loss':>9}  {'Val Acc':>8}  {'Val Track Acc':>14}  {'LR':>10}")
    for h in history:
        print(f"  {h['epoch']:>5d}  {h['train_loss']:>11.4f}  {h['train_acc']:>9.2%}  "
              f"{h['val_loss']:>9.4f}  {h['val_acc']:>7.2%}  {h['val_track_acc']:>13.2%}  {h['lr']:>10.2e}")

    best_epoch = max(history, key=lambda h: h["val_acc"])
    best_track_epoch = max(history, key=lambda h: h["val_track_acc"])
    print(f"\n  Best validation accuracy (Segment): {best_epoch['val_acc']:.2%}  (epoch {best_epoch['epoch']})")
    print(f"  Best validation accuracy (Track):   {best_track_epoch['val_track_acc']:.2%}  (epoch {best_track_epoch['epoch']})")

    # -- Test set results --
    print("\n--- Test Set Evaluation ---")
    print(f"  Test Loss:                {test_loss:.4f}")
    print(f"  Test Accuracy (Segment):  {test_acc:.2%}")
    print(f"  Test Accuracy (Track):    {test_track_acc:.2%}")

    # -- Per-class metrics --
    print("\n--- Per-Class Metrics (Test Set - Segment Level) ---")
    report = classification_report(
        test_labels, test_preds,
        target_names=genre_names,
        digits=3,
        zero_division=0
    )
    print(report)

    # -- Confusion matrix --
    cm = confusion_matrix(test_labels, test_preds)
    print("--- Confusion Matrix (Test Set - Segment Level) ---")
    # Header row
    header = "          " + "  ".join(f"{g[:5]:>5}" for g in genre_names)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>5d}" for v in row)
        print(f"  {genre_names[i][:7]:>7}  {row_str}")

    # -- Timing --
    print(f"\n  Total training time: {elapsed / 60:.1f} min")

    print(sep)
    print("  END OF RECAP")
    print(sep + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train SimpleCNN on FMA-Small mel-spectrograms"
    )
    parser.add_argument("--model_type",  type=str,   default="improved",
                        choices=["simple", "baseline", "ann", "improved"],
                        help="Model architecture")
    parser.add_argument("--epochs",      type=int,   default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size",  type=int,   default=32,
                        help="Batch size")
    parser.add_argument("--lr",          type=float, default=1e-3,
                        help="Initial learning rate")
    parser.add_argument("--dropout",     type=float, default=0.3,
                        help="Dropout rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help="Weight decay (L2 penalty)")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="Label smoothing (0 = disabled)")
    parser.add_argument("--patience",     type=int,   default=20,
                        help="Early stopping patience")
    parser.add_argument("--data_dir",    type=str,   default="./data",
                        help="Path to preprocessed data")
    parser.add_argument("--no_augment",  action="store_true",
                        help="Disable augmentation")
    parser.add_argument("--wandb_mode",  type=str,   default="online",
                        choices=["online", "offline", "disabled"],
                        help="W&B logging mode")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── W&B initialisation ──
    try:
        wandb.login(anonymous="allow")
    except Exception:
        pass

    run = wandb.init(
        project="fma-music-genre-classification",
        config={
            "model_type":    args.model_type,
            "epochs":        args.epochs,
            "batch_size":    args.batch_size,
            "learning_rate": args.lr,
            "dropout":       args.dropout,
            "weight_decay":  args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "patience":      args.patience,
            "augment":       not args.no_augment,
            "dataset":       "FMA-Small",
            "architecture":  "SimpleCNN" if args.model_type == "simple" else args.model_type,
        },
        mode=args.wandb_mode,
    )
    config = wandb.config

    # ── Build model, loaders, criterion, optimizer ──
    model, train_loader, val_loader, criterion, optimizer = make(
        config, data_dir=args.data_dir, device=device
    )

    # Watch model gradients / weights in W&B
    wandb.watch(model, criterion, log="all", log_freq=50)

    # CosineAnnealingLR — smooth LR decay from initial lr to eta_min
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,   # Total epochs
        eta_min=1e-5           # Minimum learning rate
    )

    # ── Training loop ──
    history = []
    best_val_acc = 0.0
    checkpoint_path = f"best_{config.model_type}_cnn.pth"
    patience = config.patience
    epochs_no_improve = 0

    print(f"\nStarting training for {config.epochs} epochs (model: {config.model_type})...")
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        # Train one epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Evaluate on validation set (returns segment loss, segment acc, track acc, preds, labels)
        val_loss, val_acc, val_track_acc, _, _ = evaluate(model, val_loader, criterion, device)

        # Step scheduler every epoch
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Log to W&B
        wandb.log({
            "epoch":        epoch,
            "train_loss":   train_loss,
            "train_acc":    train_acc,
            "val_loss":     val_loss,
            "val_acc":      val_acc,
            "val_track_acc": val_track_acc,
            "learning_rate": current_lr,
        })

        # Save best checkpoint & early stopping tracker
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            epochs_no_improve = 0
            marker = " <-- best"
        else:
            epochs_no_improve += 1
            marker = ""

        print(
            f"Epoch {epoch:>3d}/{config.epochs}  |  "
            f"Train {train_loss:.4f} / {train_acc:.2%}  |  "
            f"Val {val_loss:.4f} / {val_acc:.2%} (Track {val_track_acc:.2%})  |  "
            f"LR {current_lr:.2e}{marker}"
        )

        history.append({
            "epoch":         epoch,
            "train_loss":    train_loss,
            "train_acc":     train_acc,
            "val_loss":      val_loss,
            "val_acc":       val_acc,
            "val_track_acc": val_track_acc,
            "lr":            current_lr,
        })

        # Check for Early Stopping
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping triggered: No validation improvement for {patience} consecutive epochs.")
            break

    elapsed = time.time() - start_time

    # ── Test evaluation ──
    print(f"\nLoading best checkpoint ({checkpoint_path}) for test evaluation...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))

    test_dataset = get_data(args.data_dir, split="test")
    test_loader = make_loader(test_dataset, batch_size=args.batch_size, shuffle=False)
    genre_names = list(test_dataset.mapping)

    test_loss, test_acc, test_track_acc, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device
    )

    # Log final test metrics to W&B
    wandb.log({
        "test_loss": test_loss, 
        "test_accuracy": test_acc,
        "test_track_accuracy": test_track_acc
    })

    # Log confusion matrix to W&B
    wandb.log({
        "confusion_matrix": wandb.plot.confusion_matrix(
            probs=None,
            y_true=test_labels.tolist(),
            preds=test_preds.tolist(),
            class_names=genre_names,
        )
    })

    # ── Print full recap ──
    print_recap(history, test_loss, test_acc, test_track_acc, test_preds, test_labels, genre_names, elapsed)

    wandb.finish()
    print(f"Best checkpoint saved to: {os.path.abspath(checkpoint_path)}")


if __name__ == "__main__":
    main()
