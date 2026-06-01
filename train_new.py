"""
train.py – Training loop for the music genre classifier.

Supports:
  • Learning rate scheduling (ReduceLROnPlateau — drops LR when val_loss stalls)
  • Early stopping (restores best model weights when val_acc stops improving)
  • Optional wandb logging
"""

import copy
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
    use_wandb = _WANDB_AVAILABLE and hasattr(wandb, 'run') and (wandb.run is not None)

    if use_wandb and hasattr(wandb, 'watch'):
        wandb.watch(model, criterion, log="all", log_freq=10)

    # ── Learning rate scheduler ──
    # Reduces LR by factor of 0.5 when val_loss has not improved for
    # `patience` consecutive epochs, helping the model converge more finely
    # in later training stages.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5,
    )

    # ── Early stopping state ──
    patience = getattr(config, "early_stop_patience", 10)
    best_val_acc = 0.0
    best_epoch = 0
    best_model_state = None
    epochs_no_improve = 0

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

        # Step the LR scheduler based on validation loss
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Current learning rate
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"Epoch {epoch+1:3d}/{config.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"lr={current_lr:.1e}"
        )

        if use_wandb and hasattr(wandb, 'log'):
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "learning_rate": current_lr,
            })

        # ── Early stopping check ──
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\n[Early Stop] No val_acc improvement for {patience} epochs. "
                  f"Best val_acc={best_val_acc:.4f} at epoch {best_epoch}.")
            break

    # ── Restore best model ──
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n[Checkpoint] Restored best model from epoch {best_epoch} "
              f"(val_acc={best_val_acc:.4f})")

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