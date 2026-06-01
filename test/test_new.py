"""
test.py – Evaluation utilities for the music genre classifier.

Provides:
  • test()                  – segment-level accuracy (existing)
  • test_with_track_voting() – segment-level + track-level soft/hard voting
  • full_report()           – sklearn classification_report with per-genre metrics
"""

import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def test(model, test_loader, device="cuda", genre_labels=None, save=False):
    """
    Run inference on *test_loader* and print / log accuracy.

    Parameters
    ----------
    model : nn.Module
    test_loader : DataLoader
    device : str or torch.device
    genre_labels : list[str] or None
        If provided, a classification report is also printed.
    save : bool
        If True, export the model as ONNX and log to wandb.

    Returns
    -------
    accuracy : float
    """
    use_wandb = _WANDB_AVAILABLE and wandb.run is not None

    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total
    print(f"\nTest accuracy on {total} samples: {accuracy:.4%}")

    if use_wandb:
        wandb.log({"test_accuracy": accuracy})

    # Optional: detailed per-class report
    if genre_labels is not None:
        full_report(all_labels, all_preds, genre_labels)

    # Optional: save model as ONNX
    if save:
        dummy_input = torch.randn(1, *next(iter(test_loader))[0].shape[1:]).to(device)
        onnx_path = "model.onnx"
        torch.onnx.export(
            model, dummy_input, onnx_path,
            export_params=True,
            opset_version=10,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input":  {0: "batch_size"},
                "output": {0: "batch_size"},
            },
        )
        print(f"Model saved to {onnx_path}")
        if use_wandb:
            wandb.save(onnx_path)

    model.train()
    return accuracy


# ──────────────────────────────────────────────────────────────────────────────
# Track-Level Voting
# ──────────────────────────────────────────────────────────────────────────────
#
# Each 30-second track was split into 10 × 3-second segments during
# preprocessing.  Segment-level evaluation treats each clip independently,
# but a single ambiguous segment (e.g. a guitar solo in a blues track that
# looks like rock) can drag down accuracy.
#
# Track-level voting groups all segments belonging to the same track and
# produces ONE prediction per track:
#
#   • Soft vote  – average the softmax probability vectors, then argmax.
#                  A confident "blues 90%" segment outweighs a shaky
#                  "rock 51%" segment.  Generally more accurate.
#
#   • Hard vote  – each segment casts one vote for its predicted class,
#                  majority wins.  Simple and robust.
#
# This only changes evaluation — training is unaffected.
# ──────────────────────────────────────────────────────────────────────────────


def test_with_track_voting(model, test_loader, device="cuda",
                           genre_labels=None, track_ids=None):
    """
    Evaluate the model at both segment-level and track-level.

    Parameters
    ----------
    model : nn.Module
    test_loader : DataLoader
        Must have shuffle=False so segment order matches track_ids.
    device : str or torch.device
    genre_labels : list[str] or None
        Genre names for classification reports.
    track_ids : array-like or None
        Array of track IDs parallel to the dataset.  Segments sharing
        the same track_id are grouped for voting.  If None, only
        segment-level results are reported.

    Returns
    -------
    dict with keys 'segment_acc', 'track_acc_soft', 'track_acc_hard'
    """
    use_wandb = _WANDB_AVAILABLE and hasattr(wandb, 'run') and (wandb.run is not None)

    model.eval()
    all_probs = []      # softmax probabilities per segment
    all_preds = []      # argmax predictions per segment
    all_labels = []     # ground-truth labels per segment

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            probs = F.softmax(outputs, dim=1)       # (B, num_classes)
            _, predicted = torch.max(outputs, 1)

            all_probs.append(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)   # (N, num_classes)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Segment-level accuracy ──
    seg_correct = (all_preds == all_labels).sum()
    seg_total = len(all_labels)
    seg_acc = seg_correct / seg_total
    print(f"\n{'='*60}")
    print(f"  SEGMENT-LEVEL  ({seg_total} segments)")
    print(f"{'='*60}")
    print(f"  Accuracy: {seg_acc:.4%}")

    if genre_labels is not None:
        full_report(all_labels, all_preds, genre_labels)

    results = {'segment_acc': seg_acc}

    # ── Track-level voting ──
    if track_ids is not None and len(track_ids) == len(all_labels):
        unique_tracks = np.unique(track_ids)
        n_tracks = len(unique_tracks)

        # Group by track
        track_to_indices = defaultdict(list)
        for i, tid in enumerate(track_ids):
            track_to_indices[tid].append(i)

        track_labels_true = []
        track_preds_soft = []
        track_preds_hard = []

        for tid in unique_tracks:
            indices = track_to_indices[tid]

            # True label (same for all segments of this track)
            true_label = all_labels[indices[0]]
            track_labels_true.append(true_label)

            # Soft vote: average softmax probabilities → argmax
            avg_probs = all_probs[indices].mean(axis=0)
            track_preds_soft.append(np.argmax(avg_probs))

            # Hard vote: majority of segment-level predictions
            segment_preds = all_preds[indices]
            counts = np.bincount(segment_preds, minlength=all_probs.shape[1])
            track_preds_hard.append(np.argmax(counts))

        track_labels_true = np.array(track_labels_true)
        track_preds_soft = np.array(track_preds_soft)
        track_preds_hard = np.array(track_preds_hard)

        soft_acc = (track_preds_soft == track_labels_true).sum() / n_tracks
        hard_acc = (track_preds_hard == track_labels_true).sum() / n_tracks

        print(f"\n{'='*60}")
        print(f"  TRACK-LEVEL SOFT VOTE  ({n_tracks} tracks)")
        print(f"{'='*60}")
        print(f"  Accuracy: {soft_acc:.4%}")

        if genre_labels is not None:
            full_report(track_labels_true, track_preds_soft, genre_labels)

        print(f"\n{'='*60}")
        print(f"  TRACK-LEVEL HARD VOTE  ({n_tracks} tracks)")
        print(f"{'='*60}")
        print(f"  Accuracy: {hard_acc:.4%}")

        if genre_labels is not None:
            full_report(track_labels_true, track_preds_hard, genre_labels)

        results['track_acc_soft'] = soft_acc
        results['track_acc_hard'] = hard_acc

        if use_wandb and hasattr(wandb, 'log'):
            wandb.log({
                "test_accuracy": seg_acc,
                "track_accuracy_soft": soft_acc,
                "track_accuracy_hard": hard_acc,
            })
    else:
        if use_wandb and hasattr(wandb, 'log'):
            wandb.log({"test_accuracy": seg_acc})

    model.train()
    return results


def full_report(y_true, y_pred, genre_labels):
    """
    Print a sklearn classification report + confusion matrix.
    """
    from sklearn.metrics import classification_report, confusion_matrix

    print("\n── Classification Report ──")
    print(classification_report(y_true, y_pred, target_names=genre_labels,
                                zero_division=0))

    print("── Confusion Matrix ──")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
