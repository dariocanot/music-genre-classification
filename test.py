"""
test.py – Evaluation utilities for the SingleCNN music genre classifier.

Provides:
  • test()       – runs inference on a DataLoader, prints accuracy, logs to wandb
  • full_report() – prints a sklearn classification_report with per-genre metrics
"""

import torch
import numpy as np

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