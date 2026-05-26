"""
test.py – Evaluation utilities for the FMA genre classifier.
"""

import wandb
import torch


def test(model, test_loader, device="cuda", save: bool = False):
    """
    Run inference on a DataLoader and log accuracy to wandb.

    Parameters
    ----------
    model : nn.Module
    test_loader : DataLoader
    device : str
    save : bool
        If True, export the model as ONNX and log to wandb.
    """
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f"Accuracy of the model on {total} samples: {accuracy:.4%}")
    wandb.log({"test_accuracy": accuracy})

    if save:
        # Save the model in ONNX format
        dummy_input = torch.randn(1, *next(iter(test_loader))[0].shape[1:]).to(device)
        torch.onnx.export(
            model, dummy_input, "model.onnx",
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
        wandb.save("model.onnx")

    model.train()
    return accuracy