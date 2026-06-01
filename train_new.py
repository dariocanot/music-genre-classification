"""
train.py – Training loop for the music genre classifier.

Supports:
  • CosineAnnealingLR with linear warmup for smooth LR decay
  • Mixup training to improve inter-class decision boundaries
  • Early stopping (restores best model weights when val_acc stops improving)
  • Gradient clipping for training stability
  • Optional wandb logging
"""

import copy
import numpy as np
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
    # CosineAnnealingLR provides a smooth LR decay that keeps the LR
    # productive for longer compared to ReduceLROnPlateau (which can
    # crash the LR to near-zero too early). A 5-epoch linear warmup
    # stabilises the initial training phase.
    warmup_epochs = 5
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs - warmup_epochs, eta_min=1e-6,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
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

            # Mixup: blend pairs of training examples to smooth decision
            # boundaries between confusing genres (rock/pop, disco/country)
            mixup_alpha = getattr(config, 'mixup_alpha', 0.3)
            if mixup_alpha > 0:
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                index = torch.randperm(images.size(0)).to(device)
                mixed_images = lam * images + (1 - lam) * images[index]
                labels_b = labels[index]

                # Forward on mixed inputs
                outputs = model(mixed_images)
                loss = lam * criterion(outputs, labels) + (1 - lam) * criterion(outputs, labels_b)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            # For accuracy tracking, use the original (non-mixed) forward pass
            if mixup_alpha > 0:
                with torch.no_grad():
                    clean_outputs = model(images)
                _, preds = torch.max(clean_outputs, 1)
            else:
                _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # ── Validation phase ──
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Step the LR scheduler (epoch-based, not loss-based)
        scheduler.step()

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
            # Save best checkpoint to disk
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  ✓ New best model saved (val_acc={val_acc:.4f})")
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