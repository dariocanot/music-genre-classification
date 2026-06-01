"""Utilities: dataset, augmentation, loaders, and model/optimizer factory.

This module provides:
  - `FMADataset` for preprocessed NPZ splits
  - augmentation modules: `SimpleAugment`, `SpecAugment`, `AdvancedAugment`
  - helpers: `mixup_data`, `get_weighted_sampler`, `calculate_class_weights_balanced`
  - `make()` factory that builds datasets, loaders, model, criterion and optimizer

The file is a cleaned, consolidated version (merged from multiple branches).
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from models.models_new import SingleCNN, ImprovedCNN, ResNetCNN, FocalLoss


class FMADataset(Dataset):
    """Dataset for loading preprocessed NPZ splits.

    Each item: (x_tensor, y_tensor) where x_tensor shape is (1, frames, mels).
    """

    def __init__(self, npz_path, transform=None, normalize=True):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Preprocessed file not found: {npz_path}")

        data = np.load(npz_path, allow_pickle=True)
        self.X = data['mfcc']
        self.y = data['labels']
        self.track_ids = data.get('track_ids', None)
        self.mapping = data.get('mapping', [])
        self.transform = transform
        self.normalize = normalize

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        x = np.expand_dims(x, axis=0)
        if self.normalize:
            x = (x - x.mean()) / (x.std() + 1e-6)
        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        if self.transform:
            x_tensor = self.transform(x_tensor)
        return x_tensor, y_tensor


class SimpleAugment(torch.nn.Module):
    """Time-shift + random gain augmentation."""
    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        if np.random.random() < self.prob:
            shift = np.random.randint(-3, 4)
            x = torch.roll(x, shift, dims=1)
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.9, 1.1)
            x = x * gain
        return x


class SpecAugment(torch.nn.Module):
    """SpecAugment: time & frequency masking + time-shift + gain jitter."""
    def __init__(self, time_mask_max=20, freq_mask_max=10,
                 num_time_masks=2, num_freq_masks=2, prob=0.5):
        super().__init__()
        self.time_mask_max = time_mask_max
        self.freq_mask_max = freq_mask_max
        self.num_time_masks = num_time_masks
        self.num_freq_masks = num_freq_masks
        self.prob = prob

    def forward(self, x):
        # x shape: (1, n_frames, n_mels)
        _, n_frames, n_mels = x.shape
        for _ in range(self.num_time_masks):
            if np.random.random() < self.prob:
                t = np.random.randint(0, self.time_mask_max + 1)
                t = min(t, n_frames)
                t0 = np.random.randint(0, max(n_frames - t, 1))
                x[:, t0:t0 + t, :] = 0.0
        for _ in range(self.num_freq_masks):
            if np.random.random() < self.prob:
                f = np.random.randint(0, self.freq_mask_max + 1)
                f = min(f, n_mels)
                f0 = np.random.randint(0, max(n_mels - f, 1))
                x[:, :, f0:f0 + f] = 0.0
        if np.random.random() < self.prob:
            shift = np.random.randint(-5, 6)
            x = torch.roll(x, shift, dims=1)
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.85, 1.15)
            x = x * gain
        return x


class AdvancedAugment(torch.nn.Module):
    """Advanced augmentation including shifts and masking."""
    def __init__(self, prob=0.5, time_shift_max=5, freq_shift_max=10,
                 mask_prob=0.4, mask_size=16):
        super().__init__()
        self.prob = prob
        self.time_shift_max = time_shift_max
        self.freq_shift_max = freq_shift_max
        self.mask_prob = mask_prob
        self.mask_size = mask_size

    def forward(self, x):
        if np.random.random() < self.prob:
            shift = np.random.randint(-self.time_shift_max, self.time_shift_max + 1)
            x = torch.roll(x, shift, dims=1)
        if np.random.random() < self.prob:
            shift = np.random.randint(-self.freq_shift_max, self.freq_shift_max + 1)
            x = torch.roll(x, shift, dims=2)
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.8, 1.2)
            x = x * gain
        if np.random.random() < self.mask_prob:
            t_size = x.shape[1]
            mask_start = np.random.randint(0, max(1, t_size - self.mask_size))
            mask_end = min(mask_start + self.mask_size, t_size)
            x[:, mask_start:mask_end, :] = 0
        if np.random.random() < self.mask_prob:
            f_size = x.shape[2]
            mask_start = np.random.randint(0, max(1, f_size - self.mask_size))
            mask_end = min(mask_start + self.mask_size, f_size)
            x[:, :, mask_start:mask_end] = 0
        return x


class HardExampleMining:
    def __init__(self, difficulty_threshold=0.5):
        self.difficulty_threshold = difficulty_threshold
        self.hard_example_indices = set()

    def update(self, losses, predictions, targets):
        confidences = F.softmax(predictions, dim=1).max(dim=1)[0]
        is_hard = (confidences < self.difficulty_threshold) | (predictions.argmax(1) != targets)
        self.hard_example_indices = set(torch.where(is_hard)[0].cpu().numpy())
        return len(self.hard_example_indices)


def calculate_class_weights_balanced(labels, device, genre_names=None, confusing_boost=1.15):
    try:
        from sklearn.utils.class_weight import compute_class_weight
        unique_classes = np.unique(labels)
        weights = compute_class_weight('balanced', classes=unique_classes, y=labels)
    except Exception:
        unique_classes, class_counts = np.unique(labels, return_counts=True)
        n_samples = len(labels)
        n_classes = len(unique_classes)
        weights = n_samples / (n_classes * class_counts)

    confusing_genres = {'rock', 'pop', 'disco', 'country'}
    if genre_names is not None:
        for i, name in enumerate(list(genre_names)):
            if i < len(weights) and name.lower() in confusing_genres:
                weights[i] *= confusing_boost

    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    return weights


def mixup_data(x, y, alpha=0.2, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def get_weighted_sampler(labels):
    class_counts = np.bincount(labels)
    weights = 1.0 / class_counts[labels]
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(labels), replacement=True)
    return sampler


def get_data(data_dir, split="training", transform=None, normalize=True):
    npz_path = os.path.join(data_dir, f"gtzan_mel_{split}.npz")
    if not os.path.exists(npz_path):
        npz_path = os.path.join(data_dir, f"fma_mel_{split}.npz")
    return FMADataset(npz_path, transform=transform, normalize=normalize)


def make_loader(dataset, batch_size, shuffle=True, use_weighted_sampler=False):
    sampler = None
    shuffle_loader = shuffle
    if use_weighted_sampler:
        sampler = get_weighted_sampler(dataset.y)
        shuffle_loader = False
    loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle_loader,
                        sampler=sampler, pin_memory=True, num_workers=0, drop_last=False)
    return loader


def make(config, data_dir="./data", device="cuda", use_weighted_sampler=False,
         use_focal_loss=False, focal_gamma=2.0):
    # Augmentation
    train_transform = None
    if getattr(config, "augment", True):
        train_transform = AdvancedAugment(prob=0.5, time_shift_max=5, freq_shift_max=5,
                                         mask_prob=0.25, mask_size=10)

    # Datasets
    train_dataset = get_data(data_dir, split="training", transform=train_transform, normalize=True)
    val_dataset = get_data(data_dir, split="validation", normalize=True)
    test_dataset = get_data(data_dir, split="test", normalize=True)

    # Loaders
    train_loader = make_loader(train_dataset, batch_size=config.batch_size,
                               shuffle=not use_weighted_sampler, use_weighted_sampler=use_weighted_sampler)
    val_loader = make_loader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=config.batch_size, shuffle=False)

    x_sample, _ = train_dataset[0]
    input_shape = x_sample.shape
    classes = len(train_dataset.mapping)

    # Class weights
    class_weights = calculate_class_weights_balanced(train_dataset.y, device,
                                                     genre_names=train_dataset.mapping,
                                                     confusing_boost=getattr(config, "confusing_boost", 1.4))

    architecture = getattr(config, "architecture", "ImprovedCNN").lower()
    if architecture == 'resnet':
        model = ResNetCNN(input_shape=input_shape, num_classes=classes,
                          dropout=getattr(config, "dropout", 0.4)).to(device)
    elif architecture in ('improved', 'improvedcnn'):
        model = ImprovedCNN(input_shape=input_shape, num_classes=classes,
                             dropout=getattr(config, "dropout", 0.4)).to(device)
    elif architecture in ('single', 'singlecnn'):
        model = SingleCNN(input_shape=input_shape, num_classes=classes,
                          dropout=getattr(config, "dropout", 0.4)).to(device)
    else:
        model = ImprovedCNN(input_shape=input_shape, num_classes=classes,
                             dropout=getattr(config, "dropout", 0.4)).to(device)

    label_smoothing = getattr(config, "label_smoothing", 0.1)
    if use_focal_loss:
        criterion = FocalLoss(alpha=class_weights, gamma=focal_gamma, reduction='mean')
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=getattr(config, "weight_decay", 1e-4))

    mapping = list(train_dataset.mapping)
    return model, train_loader, val_loader, test_loader, criterion, optimizer, mapping
