import os
import sys


import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F


class FMADataset(Dataset): #Custion dataset class for loading preprocessed GTZAN data

    def __init__(self, npz_path, transform=None, normalize=True):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Archivo no encontrado: {npz_path}")
            
        print(f"Cargando dataset desde {npz_path}...")
        data = np.load(npz_path, allow_pickle=True)
        
        self.X = data['mfcc']  
        self.y = data['labels']  
        self.track_ids = data['track_ids']
        self.mapping = data['mapping']
        self.transform = transform
        self.normalize = normalize
        
        print(f"  - {len(self.X)} muestras")
        print(f"  - Shape: {self.X.shape}")
        print(f"  - {len(self.mapping)} clases")
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        x = self.X[idx] 
        y = self.y[idx]
        
        # Add 1 channel dimension for CNN input
        x = np.expand_dims(x, axis=0)
        
        if self.normalize:
            x = (x - x.mean()) / (x.std() + 1e-6)
        
        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        if self.transform:
            x_tensor = self.transform(x_tensor)
            
        return x_tensor, y_tensor


class AdvancedAugment(torch.nn.Module):
    
    """ Augmentation advanced for spectograms: time shift, frequency shift, random gain, time/frequency masking. """
  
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
    """
    Difficulty application for hard examples, which can be used to identify and focus on samples that the model finds challenging during training.
    """
    def __init__(self, difficulty_threshold=0.5):
        self.difficulty_threshold = difficulty_threshold
        self.hard_example_indices = set()
    
    def update(self, losses, predictions, targets):
        confidences = F.softmax(predictions, dim=1).max(dim=1)[0]
        
        is_hard = (confidences < self.difficulty_threshold) | (predictions.argmax(1) != targets)
        
        self.hard_example_indices = set(torch.where(is_hard)[0].cpu().numpy())
        
        return len(self.hard_example_indices)


def calculate_class_weights_balanced(labels, device, genre_names=None, confusing_boost=1.15):
    """
    Calculate balanced class weights using sklearn's compute_class_weight,
    then apply a targeted boost to genres that are spectrally confusing
    (rock, pop, disco, country) to force the model to pay more attention.
    """
    try:
        from sklearn.utils.class_weight import compute_class_weight
        unique_classes = np.unique(labels)
        weights = compute_class_weight('balanced', classes=unique_classes, y=labels)
    except ImportError:
        unique_classes, class_counts = np.unique(labels, return_counts=True)
        n_samples = len(labels)
        n_classes = len(unique_classes)
        weights = n_samples / (n_classes * class_counts)

    # Boost confusing genres that share spectral characteristics
    confusing_genres = {'rock', 'pop', 'disco', 'country'}
    if genre_names is not None:
        genre_list = list(genre_names)
        for i, name in enumerate(genre_list):
            if name.lower() in confusing_genres and i < len(weights):
                weights[i] *= confusing_boost

    print("\n Class weights (with genre-aware boosting):")
    print(f"  {'Class':<8} {'Genre':<12} {'Weight':<10}")
    print("  " + "="*32)
    for i, (class_id, weight) in enumerate(zip(np.unique(labels), weights)):
        name = genre_names[i] if genre_names is not None and i < len(genre_names) else '?'
        marker = " ↑BOOST" if name.lower() in confusing_genres else ""
        print(f"  {class_id:<8} {name:<12} {weight:<10.4f}{marker}")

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
    """
    Unbalanced dataset handling
    """
    class_counts = np.bincount(labels)
    weights = 1.0 / class_counts[labels]  # Peso inverso al conteo
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(labels),
        replacement=True
    )
    return sampler


def get_data(data_dir, split="training", transform=None, normalize=True):
   
    npz_path = os.path.join(data_dir, f"gtzan_mel_{split}.npz")
    if not os.path.exists(npz_path):
        npz_path = os.path.join(data_dir, f"fma_mel_{split}.npz")
    return FMADataset(npz_path, transform=transform, normalize=normalize)


def make_loader(dataset, batch_size, shuffle=True, use_weighted_sampler=False):
    """
    Dataloader for weighted sampling
    """
    sampler = None
    shuffle_loader = shuffle
    
    if use_weighted_sampler:
        sampler = get_weighted_sampler(dataset.y)
        shuffle_loader = False  # No se puede usar shuffle con sampler
    
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle_loader,
        sampler=sampler,
        pin_memory=True,
        num_workers=0,
        drop_last=False
    )
    return loader


def make(config, data_dir="./data", device="cuda", use_weighted_sampler=False, 
         use_focal_loss=False, focal_gamma=2.0):
    """
    Instanciar datasets, loaders, model, criterion, optimizer.
    
    Args:
        use_weighted_sampler: Usar WeightedRandomSampler para entrenar
        use_focal_loss: Usar Focal Loss en lugar de Cross Entropy ponderada
        focal_gamma: Parámetro gamma de Focal Loss
    """
    try:
        from models_new import ImprovedCNN, SingleCNN, ResNetCNN, FocalLoss
    except ImportError:
        from models_new import ImprovedCNN, ResNetCNN, FocalLoss
    
    # Augmentación avanzada
    train_transform = None
    if getattr(config, "augment", True):
        train_transform = AdvancedAugment(
            prob=0.5,
            time_shift_max=5,
            freq_shift_max=5,
            mask_prob=0.25,
            mask_size=10
        )
    
    # Cargar datasets
    print("\n" + "="*70)
    print("CARGANDO DATASETS")
    print("="*70)
    
    train_dataset = get_data(data_dir, split="training", transform=train_transform, normalize=True)
    val_dataset = get_data(data_dir, split="validation", normalize=True)
    test_dataset = get_data(data_dir, split="test", normalize=True)
    
    # Crear loaders con weighted sampler para entrenamiento
    train_loader = make_loader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=not use_weighted_sampler,
        use_weighted_sampler=use_weighted_sampler
    )
    val_loader = make_loader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Obtener dimensiones
    x_sample, _ = train_dataset[0]
    input_shape = x_sample.shape
    classes = len(train_dataset.mapping)
    
    print(f"\n✓ Train: {len(train_dataset)} muestras")
    print(f"✓ Val:   {len(val_dataset)} muestras")
    print(f"✓ Input shape: {input_shape}")
    print(f"✓ Classes: {classes}")
    
    # Calculate class weights with genre-aware boosting for confusing classes
    print("\n" + "="*70)
    class_weights = calculate_class_weights_balanced(
        train_dataset.y, device, 
        genre_names=train_dataset.mapping,
        confusing_boost=getattr(config, "confusing_boost", 1.4)
    )
    print("="*70)
    
    # Seleccionar arquitectura
    architecture = getattr(config, "architecture", "ImprovedCNN").lower()
    
    if architecture == 'resnet':
        model = ResNetCNN(
            input_shape=input_shape, 
            num_classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: ResNetCNN (recomendado para desbalance severo)")
    
    elif architecture == 'improved' or architecture == 'improvedcnn':
        model = ImprovedCNN(
            input_shape=input_shape,
            num_classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: ImprovedCNN (mejorado)")
    
    elif architecture == 'single' or architecture == 'singlecnn':
        model = SingleCNN(
            input_shape=input_shape,
            num_classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: SingleCNN (original)")
    
    else:
        # Default to ImprovedCNN
        model = ImprovedCNN(
            input_shape=input_shape,
            num_classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: ImprovedCNN (default)")
    
    # Imprimir arquitectura
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   - Total params: {total_params:,}")
    print(f"   - Trainable: {trainable_params:,}")
    
    # Loss function
    label_smoothing = getattr(config, "label_smoothing", 0.1)
    if use_focal_loss:
        print("\n🎯 Loss: Focal Loss (mejor para clases minoritarias)")
        criterion = FocalLoss(
            alpha=class_weights,
            gamma=focal_gamma,
            reduction='mean'
        )
    else:
        print(f"\n🎯 Loss: Weighted CrossEntropyLoss (label_smoothing={label_smoothing})")
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    
    # Optimizer con configuración mejorada
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=getattr(config, "weight_decay", 1e-4),
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    print(f"⚙️  Optimizer: AdamW (lr={config.learning_rate}, wd={getattr(config, 'weight_decay', 1e-4)})")
    
    # Get mapping from dataset
    mapping = train_dataset.mapping
    
    return model, train_loader, val_loader, test_loader, criterion, optimizer, mapping
