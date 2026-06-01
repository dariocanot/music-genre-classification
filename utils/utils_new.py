"""
utils.py – Dataset, data loading, and model/optimizer construction utilities
for the SingleCNN music genre classifier.

Data pipeline
─────────────
The preprocessed FMA data lives in ``data/`` as three NPZ files:
    fma_mel_training.npz
    fma_mel_validation.npz
    fma_mel_test.npz

Each NPZ contains:
    mfcc      – (N, 130, 128) float32  mel-spectrogram segments
    labels    – (N,) int64             integer genre labels
    track_ids – (N,)                   original FMA track IDs
    mapping   – array of genre names   e.g. ['Electronic', ..., 'Rock']
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

from models.models_new import SingleCNN, ImprovedCNN


# ──────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset for pre-split NPZ files
# ──────────────────────────────────────────────────────────────────────────────

class FMADataset(Dataset):
    """
    Loads a single NPZ split (training / validation / test) and serves
    (mel-spectrogram, label) pairs.

    Each __getitem__ returns:
        x : tensor of shape (1, 130, 128) — with channel dim, z-score normalised
        y : long tensor scalar
    """

    def __init__(self, npz_path, transform=None):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                f"Preprocessed file not found: {npz_path}\n"
                f"Run preprocess_fma.py first."
            )

        print(f"Loading dataset from {npz_path} ...")
        data = np.load(npz_path, allow_pickle=True)

        self.X = data['mfcc']           # (N, 130, 128)
        self.y = data['labels']         # (N,)
        self.track_ids = data['track_ids']
        self.mapping = data['mapping']  # genre names
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]  # (130, 128)

        # Add channel dim → (1, 130, 128)
        x = np.expand_dims(x, axis=0)

        # Per-sample z-score normalisation
        x = (x - x.mean()) / (x.std() + 1e-6)

        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(self.y[idx], dtype=torch.long)

        if self.transform:
            x_tensor = self.transform(x_tensor)

        return x_tensor, y_tensor


# ──────────────────────────────────────────────────────────────────────────────
# Simple augmentation (optional, training only)
# ──────────────────────────────────────────────────────────────────────────────

class SimpleAugment(torch.nn.Module):
    """Time-shift + random gain augmentation."""

    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        # x shape: (1, frames, mel_bands)
        if np.random.random() < self.prob:
            shift = np.random.randint(-3, 4)
            x = torch.roll(x, shift, dims=1)
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.9, 1.1)
            x = x * gain
        return x


# ──────────────────────────────────────────────────────────────────────────────
# SpecAugment – state-of-the-art augmentation for spectrograms
# ──────────────────────────────────────────────────────────────────────────────
# Reference: Park et al., "SpecAugment", Interspeech 2019
#
# Applies two complementary masking operations:
#   1. Time masking  – zeros out a random contiguous block of time frames,
#      forcing the model to classify without relying on any single moment.
#   2. Frequency masking – zeros out a random contiguous block of mel bands,
#      preventing over-reliance on specific frequency ranges.
#
# Combined with the existing time-shift and gain jitter from SimpleAugment,
# this significantly reduces overfitting on small datasets like GTZAN.
# ──────────────────────────────────────────────────────────────────────────────

class SpecAugment(torch.nn.Module):
    """
    SpecAugment: time masking + frequency masking + time-shift + gain jitter.

    Applied only during training to mel-spectrogram tensors of shape
    (1, n_frames, n_mels).
    """

    def __init__(self, time_mask_max=20, freq_mask_max=10,
                 num_time_masks=2, num_freq_masks=2, prob=0.5):
        """
        Parameters
        ----------
        time_mask_max : int
            Maximum width of a time-axis mask (in frames).
        freq_mask_max : int
            Maximum width of a frequency-axis mask (in mel bands).
        num_time_masks : int
            Number of independent time masks to apply per sample.
        num_freq_masks : int
            Number of independent frequency masks to apply per sample.
        prob : float
            Probability of applying each individual augmentation.
        """
        super().__init__()
        self.time_mask_max = time_mask_max
        self.freq_mask_max = freq_mask_max
        self.num_time_masks = num_time_masks
        self.num_freq_masks = num_freq_masks
        self.prob = prob

    def forward(self, x):
        # x shape: (1, n_frames, n_mels)
        _, n_frames, n_mels = x.shape

        # ── Time masking ──
        for _ in range(self.num_time_masks):
            if np.random.random() < self.prob:
                t = np.random.randint(0, self.time_mask_max + 1)
                t = min(t, n_frames)
                t0 = np.random.randint(0, max(n_frames - t, 1))
                x[:, t0:t0 + t, :] = 0.0

        # ── Frequency masking ──
        for _ in range(self.num_freq_masks):
            if np.random.random() < self.prob:
                f = np.random.randint(0, self.freq_mask_max + 1)
                f = min(f, n_mels)
                f0 = np.random.randint(0, max(n_mels - f, 1))
                x[:, :, f0:f0 + f] = 0.0

        # ── Time shift ──
        if np.random.random() < self.prob:
            shift = np.random.randint(-5, 6)
            x = torch.roll(x, shift, dims=1)

        # ── Random gain ──
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.85, 1.15)
            x = x * gain

        return x


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_data(data_dir, split="training", transform=None):
    """Load a preprocessed NPZ split and return a FMADataset."""
    npz_path = os.path.join(data_dir, f"fma_mel_{split}.npz")
    return FMADataset(npz_path, transform=transform)


def make_loader(dataset, batch_size, shuffle=True):
    """Create a PyTorch DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=True,
        num_workers=0,  # safe on Windows
    )


# ──────────────────────────────────────────────────────────────────────────────
# High-level factory consumed by main.py
# ──────────────────────────────────────────────────────────────────────────────

def make(config, data_dir="./data", device="cuda"):
    """
    Build datasets, dataloaders, model, criterion, and optimizer.

    Parameters
    ----------
    config : namespace / wandb.config
        Must expose: epochs, batch_size, learning_rate, dropout
        Optional:    augment (bool, default True)
                     weight_decay (float, default 1e-4)
                     architecture (str, default "ImprovedCNN")
    data_dir : str
        Directory containing fma_mel_{training,validation,test}.npz
    device : str or torch.device

    Returns
    -------
    model, train_loader, val_loader, test_loader, criterion, optimizer, mapping
    """
    # ── Optional augmentation (training only) ──
    train_transform = None
    if getattr(config, "augment", True):
        train_transform = SpecAugment(
            time_mask_max=20,
            freq_mask_max=10,
            num_time_masks=2,
            num_freq_masks=2,
            prob=0.5,
        )

    # ── Datasets ──
    train_dataset = get_data(data_dir, split="training", transform=train_transform)
    val_dataset   = get_data(data_dir, split="validation")
    test_dataset  = get_data(data_dir, split="test")

    # ── Loaders ──
    train_loader = make_loader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader   = make_loader(val_dataset,   batch_size=config.batch_size, shuffle=False)
    test_loader  = make_loader(test_dataset,  batch_size=config.batch_size, shuffle=False)

    # ── Input shape & classes ──
    x_sample, _ = train_dataset[0]
    input_shape = x_sample.shape          # (1, 130, 128)
    num_classes = len(train_dataset.mapping)

    # ── Model selection ──
    arch = getattr(config, "architecture", "ImprovedCNN")

    if arch == "ImprovedCNN":
        model = ImprovedCNN(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=getattr(config, "dropout", 0.3),
        ).to(device)
    else:
        model = SingleCNN(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=getattr(config, "dropout", 0.3),
        ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n[Model] {arch} on '{device}', input_shape={input_shape}, "
          f"classes={num_classes}")
    print(f"[Model] Total params: {total_params:,}  |  Trainable: {trainable_params:,}")
    print(model)

    label_smoothing = getattr(config, "label_smoothing", 0.1)
    # ── Loss (with optional class-weight balancing & label smoothing) ──
    try:
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_dataset.y),
            y=train_dataset.y,
        )
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        print(f"[Loss] CrossEntropyLoss with balanced class weights & label_smoothing={label_smoothing}")
    except ImportError:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        print(f"[Loss] CrossEntropyLoss (unweighted, label_smoothing={label_smoothing})")

    # ── Optimizer (with weight decay for L2 regularisation) ──
    weight_decay = getattr(config, "weight_decay", 1e-4)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=weight_decay,
    )
    print(f"[Optim] Adam  lr={config.learning_rate}  weight_decay={weight_decay}")

    mapping = list(train_dataset.mapping)

    return model, train_loader, val_loader, test_loader, criterion, optimizer, mapping