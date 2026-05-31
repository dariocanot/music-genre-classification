"""
evaluate_all.py  --  Evaluate all saved model checkpoints on the FMA test set.

Usage (on the VM):
    python evaluate_all.py
    python evaluate_all.py --data_dir ./data --batch_size 64
"""

import os
import glob
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from utils.utils import get_data, make_loader
# Import model architectures safely to handle any that might be missing in models.py
try:
    from models.models import AudioANN
except ImportError:
    AudioANN = None

try:
    from models.models import ImprovedCNN
except ImportError:
    ImprovedCNN = None

try:
    from models.models import SimpleCNN
except ImportError:
    SimpleCNN = None

try:
    from models.models import BaselineCNN
except ImportError:
    BaselineCNN = None



@torch.no_grad()
def evaluate_checkpoint(model, loader, device):
    """Evaluate a model on a data loader, returning segment and track accuracy."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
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
        probs = torch.softmax(outputs, dim=1)
        all_probs.extend(probs.cpu().numpy())

    segment_loss = running_loss / total
    segment_acc = correct / total

    # Track-level accuracy
    track_acc = segment_acc
    dataset = loader.dataset
    if hasattr(dataset, "track_ids") and len(all_probs) == len(dataset.track_ids):
        track_ids = dataset.track_ids
        unique_tracks = np.unique(track_ids)
        track_correct = 0
        for tid in unique_tracks:
            idxs = np.where(track_ids == tid)[0]
            avg_probs = np.mean([all_probs[i] for i in idxs], axis=0)
            track_pred = np.argmax(avg_probs)
            track_true = dataset.y[idxs[0]]
            if track_pred == track_true:
                track_correct += 1
        track_acc = track_correct / len(unique_tracks)

    return segment_loss, segment_acc, track_acc, np.array(all_preds), np.array(all_labels)


def try_load_model(checkpoint_path, input_shape, classes, device):
    """Try loading a checkpoint with different model architectures."""
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # List of (name, constructor) to try
    candidates = []
    if ImprovedCNN is not None:
        candidates.append(("ImprovedCNN", lambda: ImprovedCNN(input_shape, classes=classes, dropout=0.3)))
    if AudioANN is not None:
        candidates.append(("AudioANN", lambda: AudioANN((input_shape[1], input_shape[2]), classes=classes)))
    if SimpleCNN is not None:
        candidates.append(("SimpleCNN", lambda: SimpleCNN(input_shape, classes=classes, dropout=0.3)))
    if BaselineCNN is not None:
        candidates.append(("BaselineCNN", lambda: BaselineCNN(input_shape, classes=classes)))

    for name, constructor in candidates:
        try:
            model = constructor()
            model.load_state_dict(state_dict, strict=True)
            model = model.to(device)
            return model, name
        except Exception:
            continue

    # If strict=True fails, try strict=False as last resort
    for name, constructor in candidates:
        try:
            model = constructor()
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device)
            return model, f"{name} (partial load)"
        except Exception:
            continue

    return None, "FAILED"


def main():
    parser = argparse.ArgumentParser(description="Evaluate all saved checkpoints")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test data
    test_dataset = get_data(args.data_dir, split="test")
    test_loader = make_loader(test_dataset, batch_size=args.batch_size, shuffle=False)
    genre_names = list(test_dataset.mapping)
    classes = len(genre_names)

    x_sample, _ = test_dataset[0]
    input_shape = x_sample.shape  # (1, frames, mel_bands)

    print(f"Test set: {len(test_dataset)} segments, {classes} classes")
    print(f"Genres: {genre_names}")
    print(f"Input shape: {input_shape}\n")

    # Find all checkpoints
    checkpoints = sorted(glob.glob("best_*.pth"))
    if not checkpoints:
        print("ERROR: No checkpoint files (best_*.pth) found!")
        return

    print(f"Found {len(checkpoints)} checkpoints: {checkpoints}\n")
    sep = "=" * 75

    results_summary = []

    for ckpt_path in checkpoints:
        print(sep)
        print(f"  EVALUATING: {ckpt_path}")
        print(sep)

        model, arch_name = try_load_model(ckpt_path, input_shape, classes, device)
        if model is None:
            print(f"  FAILED to load {ckpt_path} with any known architecture.\n")
            continue

        print(f"  Architecture: {arch_name}")
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {param_count:,}")

        loss, seg_acc, track_acc, preds, labels = evaluate_checkpoint(
            model, test_loader, device
        )

        print(f"\n  Test Loss:              {loss:.4f}")
        print(f"  Segment Accuracy:       {seg_acc:.2%}")
        print(f"  Track Accuracy:         {track_acc:.2%}")

        print(f"\n  --- Per-Class Metrics (Segment Level) ---")
        report = classification_report(
            labels, preds, target_names=genre_names, digits=3, zero_division=0
        )
        print(report)

        cm = confusion_matrix(labels, preds)
        print("  --- Confusion Matrix ---")
        header = "          " + "  ".join(f"{g[:6]:>6}" for g in genre_names)
        print(header)
        for i, row in enumerate(cm):
            row_str = "  ".join(f"{v:>6d}" for v in row)
            print(f"  {genre_names[i][:8]:>8}  {row_str}")

        results_summary.append({
            "checkpoint": ckpt_path,
            "architecture": arch_name,
            "params": param_count,
            "test_loss": loss,
            "segment_acc": seg_acc,
            "track_acc": track_acc,
        })
        print()

    # Final comparison table
    print("\n" + sep)
    print("  COMPARISON SUMMARY")
    print(sep)
    print(f"  {'Checkpoint':<28} {'Architecture':<20} {'Params':>10} {'Seg Acc':>9} {'Track Acc':>10} {'Loss':>8}")
    print(f"  {'-'*26}  {'-'*18}  {'-'*8}  {'-'*7}  {'-'*8}  {'-'*6}")
    for r in results_summary:
        print(f"  {r['checkpoint']:<28} {r['architecture']:<20} {r['params']:>10,} {r['segment_acc']:>8.2%} {r['track_acc']:>9.2%} {r['test_loss']:>8.4f}")

    best = max(results_summary, key=lambda x: x["track_acc"])
    print(f"\n  🏆 Best model: {best['checkpoint']} — Track Accuracy: {best['track_acc']:.2%}")
    print(sep + "\n")


if __name__ == "__main__":
    main()
