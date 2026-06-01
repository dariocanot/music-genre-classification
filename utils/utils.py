import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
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

class FMADataset(Dataset):
    """
    Custom PyTorch Dataset for loading preprocessed FMA Mel-spectrograms.
    """
    def __init__(self, npz_path, transform=None):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Preprocessed file not found at: {npz_path}. "
                                    f"Please run preprocess_fma.py first.")
            
        print(f"Loading dataset from {npz_path}...")
        data = np.load(npz_path, allow_pickle=True)
        
        # In preprocess_fma, features are saved under the key 'mfcc' (reusing Keras dataset naming)
        self.X = data['mfcc']  # shape: (N, frames, mel_bands)
        self.y = data['labels']  # shape: (N,)
        self.track_ids = data['track_ids']
        self.mapping = data['mapping']
        self.transform = transform
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        x = self.X[idx]  # shape: (frames, mel_bands)
        y = self.y[idx]
        
        # Add channel dimension for CNN: (1, frames, mel_bands)
        x = np.expand_dims(x, axis=0)
        
        # Per-sample standardization (z-score normalization).
        # Normalizes each sample independently — better than fixed min-max
        # because it adapts to actual feature distributions per sample.
        x = (x - x.mean()) / (x.std() + 1e-6)
        
        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        if self.transform:
            x_tensor = self.transform(x_tensor)
            
        return x_tensor, y_tensor


class SimpleAugment(torch.nn.Module):
    """Simple, effective data augmentation: time shift + random gain."""
    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob  # Probability of applying each augmentation

    def forward(self, x):
        # x shape: (1, frames, mel_bands)

        # 1. Random time shift (small, ±1 to 3 frames)
        if np.random.random() < self.prob:
            shift = np.random.randint(-3, 4)  # -3 to +3
            x = torch.roll(x, shift, dims=1)  # Roll along time axis

        # 2. Random gain (volume variation)
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.9, 1.1)
            x = x * gain

        return x


def get_data(data_dir, split="training", transform=None):
    """Load preprocessed split NPZ file and return a dataset."""
    npz_path = os.path.join(data_dir, f"fma_mel_{split}.npz")
    return FMADataset(npz_path, transform=transform)


def make_loader(dataset, batch_size, shuffle=True):
    """Helper to create PyTorch DataLoader."""
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size, 
        shuffle=shuffle,
        pin_memory=True, 
        num_workers=0  # set to 0 for maximum windows safety
    )
    return loader


def make(config, data_dir="./data", device="cuda"):
    """
    Instantiate datasets, loaders, models, criteria, and optimizers based on config.
    """
    from sklearn.utils.class_weight import compute_class_weight

    # Simple augmentation only (time shift + random gain)
    train_transform = None
    if getattr(config, "augment", True):
        train_transform = SimpleAugment(prob=0.5)

    # Load Training and Validation datasets
    train_dataset = get_data(data_dir, split="training", transform=train_transform)
    val_dataset = get_data(data_dir, split="validation")
    
    train_loader = make_loader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = make_loader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Get shape from first sample: x is (channels, frames, mel_bands)
    x_sample, _ = train_dataset[0]
    input_shape = x_sample.shape  # (1, frames, mel_bands)
    
    classes = len(train_dataset.mapping)
    
    # Model selection
    if config.model_type == 'ann':
        if AudioANN is None:
            raise ImportError("AudioANN class is not defined in models/models.py")
        # ANN expects flattened or 2D (frames, mel_bands) input
        ann_input_shape = (input_shape[1], input_shape[2])
        model = AudioANN(input_shape=ann_input_shape, classes=classes).to(device)
    elif config.model_type == 'baseline':
        if BaselineCNN is None:
            raise ImportError("BaselineCNN class is not defined in models/models.py")
        model = BaselineCNN(input_shape=input_shape, classes=classes).to(device)
    elif config.model_type == 'improved':
        if ImprovedCNN is None:
            raise ImportError("ImprovedCNN class is not defined in models/models.py")
        model = ImprovedCNN(input_shape=input_shape, classes=classes,
                            dropout=getattr(config, "dropout", 0.3)).to(device)
    else:  # default to 'simple' or fallback
        if config.model_type == 'simple' and SimpleCNN is not None:
            model = SimpleCNN(input_shape=input_shape, classes=classes,
                              dropout=getattr(config, "dropout", 0.3)).to(device)
        elif ImprovedCNN is not None:
            # Fallback to improved if simple is not available
            print("SimpleCNN not found. Falling back to ImprovedCNN.")
            model = ImprovedCNN(input_shape=input_shape, classes=classes,
                                dropout=getattr(config, "dropout", 0.3)).to(device)
        else:
            raise ImportError("Neither SimpleCNN nor ImprovedCNN is defined in models/models.py")
        
    print(f"Instantiated model type: '{config.model_type}' on device '{device}'")
    print(model)
    
    # Compute class weights to handle imbalanced datasets
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_dataset.y),
        y=train_dataset.y
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Simpler optimizer config
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.999)
    )
    
    return model, train_loader, val_loader, criterion, optimizer