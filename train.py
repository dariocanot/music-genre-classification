"""
train.py – Training loop for the SingleCNN music genre classifier.

Supports optional wandb logging.  When wandb is disabled the training
still works identically; metrics are simply printed to stdout.
"""

import torch
from tqdm.auto import tqdm

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def train(model, train_loader, val_loader, criterion, optimizer,
          config, device="cuda", genre_labels=None):
    """
    Train *model* for *config.epochs* epochs and return a history dict.

    Parameters
    ----------
    model : nn.Module
    train_loader, val_loader : DataLoader
    criterion : loss function
    optimizer : torch.optim.Optimizer
    config : namespace with at least `epochs`
    device : str or torch.device
    genre_labels : list[str] or None
        Genre names for confusion-matrix logging (optional).

    Returns
    -------
    history : dict with keys 'train_loss', 'train_acc', 'val_loss', 'val_acc'
    """
    use_wandb = _WANDB_AVAILABLE and wandb.run is not None

    if use_wandb:
        wandb.watch(model, criterion, log="all", log_freq=10)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in tqdm(range(config.epochs), desc="Epochs"):
        # ── Training phase ──
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # ── Validation phase ──
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch+1:3d}/{config.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            })

    return history


def evaluate(model, loader, criterion, device="cuda"):
    """
    Compute loss and accuracy on *loader* without gradient computation.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy