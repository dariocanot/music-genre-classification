import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from models.models import AudioANN, BaselineCNN

 # It handles data loading, augmentation, and model setup
 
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
        
        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        if self.transform:
            x_tensor = self.transform(x_tensor)
            
        return x_tensor, y_tensor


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
    # Dynamic Augmentation for Training
    train_transform = None
    if getattr(config, "augment", False):
        import torchaudio.transforms as T
        import torchvision.transforms as torchvision_transforms
        
        class SpecAugment(torch.nn.Module):
            def __init__(self, freq_mask_param=15, time_mask_param=35):
                super().__init__()
                self.freq_mask = T.FrequencyMasking(freq_mask_param=freq_mask_param)
                self.time_mask = T.TimeMasking(time_mask_param=time_mask_param)
            def forward(self, x):
                # x shape: (1, Time, Freq)
                # Transpose to (1, Freq, Time) for torchaudio masking
                x = x.transpose(-2, -1)
                x = self.freq_mask(x)
                x = self.time_mask(x)
                # Transpose back to (1, Time, Freq)
                x = x.transpose(-2, -1)
                return x
                
        class AddNoise(torch.nn.Module):
            def __init__(self, noise_level=0.02):
                super().__init__()
                self.noise_level = noise_level
            def forward(self, x):
                noise = torch.randn_like(x) * self.noise_level
                return x + noise
                
        train_transform = torchvision_transforms.Compose([
            SpecAugment(),
            AddNoise()
        ])

    # Load Training and Validation datasets
    train_dataset = get_data(data_dir, split="training", transform=train_transform)
    val_dataset = get_data(data_dir, split="validation")
    
    train_loader = make_loader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = make_loader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Get shape from first sample: x is (channels, frames, mel_bands)
    x_sample, _ = train_dataset[0]
    input_shape = x_sample.shape  # (1, frames, mel_bands)
    
    classes = len(train_dataset.mapping)
    
    # Instantiate Model
    if config.model_type == 'ann':
        # ANN expects flattened or 2D (frames, mel_bands) input
        ann_input_shape = (input_shape[1], input_shape[2])
        model = AudioANN(input_shape=ann_input_shape, classes=classes).to(device)
    elif config.model_type == 'crnn':
        from models.models import AudioCRNN
        model = AudioCRNN(
            input_shape=input_shape,
            classes=classes,
            hidden_dim=getattr(config, "hidden_dim", 128),
            num_layers=getattr(config, "num_layers", 2)
        ).to(device)
    else:
        # Default to CNN
        model = BaselineCNN(input_shape=input_shape, classes=classes).to(device)
        
    print(f"Instantiated model type: '{config.model_type}' on device '{device}'")
    print(model)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    
    return model, train_loader, val_loader, criterion, optimizer