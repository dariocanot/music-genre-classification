"""
train.py – Training loop with wandb logging for the FMA genre classifier.

Logs per-epoch:
  • training loss  (running average)
  • training accuracy
  • validation loss
  • validation accuracy
  • learning rate
  • confusion matrix (as wandb table, final epoch)
"""

import time
import numpy as np
import torch
import wandb
from tqdm.auto import tqdm
from sklearn.metrics import confusion_matrix, classification_report


# ──────────────────────────────────────────────
# Core training helpers
# ──────────────────────────────────────────────
def train_batch(images, labels, model, optimizer, criterion, device="cuda"):
    """Run a single training step and return loss + # correct."""
    images, labels = images.to(device), labels.to(device)

    outputs = model(images)
    loss = criterion(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    _, preds = torch.max(outputs, 1)
    correct = (preds == labels).sum().item()

    return loss.item(), correct


@torch.no_grad()
def validate(model, val_loader, criterion, device="cuda"):
    """Full pass over the validation set – returns loss, accuracy, preds, true."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / total
    accuracy = correct / total
    model.train()
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


# ──────────────────────────────────────────────
# Main train loop
# ──────────────────────────────────────────────
def train(model, train_loader, val_loader, criterion, optimizer, config,
          device="cuda", genre_labels=None):
    """
    Full training loop with per-epoch wandb logging.

    Parameters
    ----------
    model : nn.Module
    train_loader, val_loader : DataLoader
    criterion : loss function
    optimizer : optimizer
    config : wandb.config or SimpleNamespace with `.epochs`
    device : str
    genre_labels : list[str] | None
        Human-readable class names for the confusion matrix.
    """
    wandb.watch(model, criterion, log="all", log_freq=10)

    best_val_acc = 0.0
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }

    for epoch in range(config.epochs):
        model.train()
        t0 = time.time()

        running_loss = 0.0
        running_correct = 0
        total_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}",
                    leave=False)
        for images, labels in pbar:
            loss, correct = train_batch(images, labels, model, optimizer,
                                        criterion, device=device)

            batch_size = images.size(0)
            running_loss += loss * batch_size
            running_correct += correct
            total_samples += batch_size

            # Live status bar
            pbar.set_postfix({
                "loss": f"{running_loss / total_samples:.4f}",
                "acc":  f"{running_correct / total_samples:.3f}",
            })

        # ── Epoch aggregates ──
        train_loss = running_loss / total_samples
        train_acc  = running_correct / total_samples

        val_loss, val_acc, val_preds, val_labels = validate(
            model, val_loader, criterion, device=device)

        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ── W&B logging ──
        log_dict = {
            "epoch":      epoch + 1,
            "train/loss": train_loss,
            "train/acc":  train_acc,
            "val/loss":   val_loss,
            "val/acc":    val_acc,
            "lr":         optimizer.param_groups[0]["lr"],
            "epoch_time_s": elapsed,
        }
        wandb.log(log_dict)

        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            wandb.run.summary["best_val_acc"] = best_val_acc
            wandb.run.summary["best_epoch"]   = epoch + 1

        print(f"  Epoch {epoch+1}/{config.epochs}  |  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  |  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  |  "
              f"{elapsed:.1f}s")

    # ── Final confusion matrix ──
    if genre_labels is not None:
        cm = confusion_matrix(val_labels, val_preds)
        wandb.log({
            "val/confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=val_labels.tolist(),
                preds=val_preds.tolist(),
                class_names=genre_labels,
            )
        })
        print("\n-- Classification Report (final epoch) --")
        print(classification_report(
            val_labels, val_preds, target_names=genre_labels, digits=3))

    return history