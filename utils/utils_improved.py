import os
import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F


class FMADataset(Dataset):
    """
    Custom PyTorch Dataset para espectrogramas Mel preprocesados.
    Incluye soporte para augmentación y normalización mejorada.
    """
    def __init__(self, npz_path, transform=None, normalize=True):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Archivo no encontrado: {npz_path}")
            
        print(f"Cargando dataset desde {npz_path}...")
        data = np.load(npz_path, allow_pickle=True)
        
        self.X = data['mfcc']  # shape: (N, frames, mel_bands)
        self.y = data['labels']  # shape: (N,)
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
        x = self.X[idx]  # (frames, mel_bands)
        y = self.y[idx]
        
        # Añadir dimensión de canal: (1, frames, mel_bands)
        x = np.expand_dims(x, axis=0)
        
        if self.normalize:
            # Normalización per-sample (z-score)
            x = (x - x.mean()) / (x.std() + 1e-6)
        
        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        if self.transform:
            x_tensor = self.transform(x_tensor)
            
        return x_tensor, y_tensor


class AdvancedAugment(torch.nn.Module):
    """
    Augmentación de datos sofisticada para espectrogramas.
    
    Técnicas:
    - Time shift (shift temporal)
    - Freq shift (desplazamiento en frecuencia)
    - Time stretch (compresión/expansión temporal)
    - Gain variation (variación de ganancia)
    - SpecAugment-style masking
    """
    def __init__(self, prob=0.5, time_shift_max=5, freq_shift_max=10, 
                 mask_prob=0.4, mask_size=16):
        super().__init__()
        self.prob = prob
        self.time_shift_max = time_shift_max
        self.freq_shift_max = freq_shift_max
        self.mask_prob = mask_prob
        self.mask_size = mask_size

    def forward(self, x):
        # x shape: (1, frames, mel_bands)
        
        # 1. Time shift (desplazamiento temporal)
        if np.random.random() < self.prob:
            shift = np.random.randint(-self.time_shift_max, self.time_shift_max + 1)
            x = torch.roll(x, shift, dims=1)
        
        # 2. Frequency shift (desplazamiento en frecuencia)
        if np.random.random() < self.prob:
            shift = np.random.randint(-self.freq_shift_max, self.freq_shift_max + 1)
            x = torch.roll(x, shift, dims=2)
        
        # 3. Random gain (variación de amplitud)
        if np.random.random() < self.prob:
            gain = np.random.uniform(0.8, 1.2)
            x = x * gain
        
        # 4. Time masking (enmascarar secciones temporales)
        if np.random.random() < self.mask_prob:
            t_size = x.shape[1]
            mask_start = np.random.randint(0, max(1, t_size - self.mask_size))
            mask_end = min(mask_start + self.mask_size, t_size)
            x[:, mask_start:mask_end, :] = 0
        
        # 5. Frequency masking (enmascarar bandas de frecuencia)
        if np.random.random() < self.mask_prob:
            f_size = x.shape[2]
            mask_start = np.random.randint(0, max(1, f_size - self.mask_size))
            mask_end = min(mask_start + self.mask_size, f_size)
            x[:, :, mask_start:mask_end] = 0
        
        return x


class HardExampleMining:
    """
    Técnica para enfocarse en ejemplos difíciles durante el entrenamiento.
    Calcula "dificultad" basada en pérdida de entrenamiento.
    """
    def __init__(self, difficulty_threshold=0.5):
        self.difficulty_threshold = difficulty_threshold
        self.hard_example_indices = set()
    
    def update(self, losses, predictions, targets):
        """
        Actualizar los ejemplos "duros" basado en la pérdida.
        
        Args:
            losses: tensor de pérdidas por ejemplo
            predictions: predicciones del modelo
            targets: etiquetas verdaderas
        """
        # Calcular confianza (softmax max)
        confidences = F.softmax(predictions, dim=1).max(dim=1)[0]
        
        # Ejemplos con baja confianza O predicción incorrecta = difíciles
        is_hard = (confidences < self.difficulty_threshold) | (predictions.argmax(1) != targets)
        
        self.hard_example_indices = set(torch.where(is_hard)[0].cpu().numpy())
        
        return len(self.hard_example_indices)


def calculate_class_weights_improved(labels, device, weight_power=1.0, difficulty_scale=1.75):
    """
    Calcular pesos de clase de forma mejorada con soporte para escala de dificultad.
    
    weight_power=1.0 -> inversamente proporcional al conteo
    weight_power=0.5 -> versión "suavizada" (menos extrema)
    difficulty_scale  -> multiplicador de peso para clases de alta dificultad (1, 2, 4, 6)
    
    Args:
        labels: numpy array de etiquetas
        device: torch device
        weight_power: exponente para suavizar los pesos
        difficulty_scale: multiplicador para clases difíciles
    
    Returns:
        torch tensor de pesos
    """
    unique_classes, class_counts = np.unique(labels, return_counts=True)
    
    # Inversamente proporcional al conteo
    weights = 1.0 / np.power(class_counts, weight_power)
    
    # Aplicar multiplicador a las clases más difíciles de FMA si es ese dataset (8 clases)
    if len(unique_classes) == 8:
        hard_classes = {1, 2, 4, 6}
    else:
        hard_classes = set()
        
    for i, class_id in enumerate(unique_classes):
        if class_id in hard_classes:
            weights[i] *= difficulty_scale
            
    # Normalizar a suma = num_classes
    weights = weights / weights.sum() * len(unique_classes)
    
    print("\n📊 Pesos de clase calculados (con balance de dificultad):")
    print(f"  {'Clase':<8} {'Conteo':<10} {'Peso':<10} {'Ratio':<10}")
    print("  " + "="*40)
    
    for class_id, count, weight in zip(unique_classes, class_counts, weights):
        ratio = weight / weights.min()
        marker = " ⚠️ DIFICIL" if class_id in hard_classes else ""
        print(f"  {class_id:<8} {count:<10} {weight:<10.4f} {ratio:.2f}x{marker}")
    
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    return weights



def mixup_data(x, y, alpha=0.2, device='cuda'):
    """
    Realiza mixup en un lote de datos.
    Mixup interpola de forma lineal parejas de espectrogramas y sus respectivas etiquetas.
    
    y = lambda * y_a + (1 - lambda) * y_b
    """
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
    Crear un WeightedRandomSampler para manejar desbalance de clases.
    Esto hace re-muestreo estratificado durante el entrenamiento.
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
    """Cargar dataset preprocesado."""
    npz_path = os.path.join(data_dir, f"gtzan_mel_{split}.npz")
    if not os.path.exists(npz_path):
        npz_path = os.path.join(data_dir, f"fma_mel_{split}.npz")
    return FMADataset(npz_path, transform=transform, normalize=normalize)


def make_loader(dataset, batch_size, shuffle=True, use_weighted_sampler=False):
    """
    Crear DataLoader con soporte para weighted sampling.
    
    use_weighted_sampler=True: Usa WeightedRandomSampler en lugar de shuffle
                               (mejor para datos desbalanceados)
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


def make(config, data_dir="./data", device="cuda", use_weighted_sampler=True, 
         use_focal_loss=True, focal_gamma=2.0):
    """
    Instanciar datasets, loaders, model, criterion, optimizer.
    
    Args:
        use_weighted_sampler: Usar WeightedRandomSampler para entrenar
        use_focal_loss: Usar Focal Loss en lugar de Cross Entropy ponderada
        focal_gamma: Parámetro gamma de Focal Loss
    """
    try:
        from models_new import ImprovedCNN, ResNetCNN, SimpleCNN_v2, FocalLoss
    except ImportError:
        from models_new import ImprovedCNN, ResNetCNN, SimpleCNN_v2, FocalLoss
    
    # Augmentación avanzada
    train_transform = None
    if getattr(config, "augment", True):
        train_transform = AdvancedAugment(
            prob=0.5,
            time_shift_max=5,
            freq_shift_max=8,
            mask_prob=0.4,
            mask_size=16
        )
    
    # Cargar datasets
    print("\n" + "="*70)
    print("CARGANDO DATASETS")
    print("="*70)
    
    train_dataset = get_data(data_dir, split="training", transform=train_transform, normalize=True)
    val_dataset = get_data(data_dir, split="validation", normalize=True)
    
    # Crear loaders con weighted sampler para entrenamiento
    train_loader = make_loader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=not use_weighted_sampler,
        use_weighted_sampler=use_weighted_sampler
    )
    val_loader = make_loader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Obtener dimensiones
    x_sample, _ = train_dataset[0]
    input_shape = x_sample.shape
    classes = len(train_dataset.mapping)
    
    print(f"\n✓ Train: {len(train_dataset)} muestras")
    print(f"✓ Val:   {len(val_dataset)} muestras")
    print(f"✓ Input shape: {input_shape}")
    print(f"✓ Classes: {classes}")
    
    # Calcular pesos de clase mejorados
    print("\n" + "="*70)
    class_weights = calculate_class_weights_improved(
        train_dataset.y, 
        device, 
        weight_power=0.5,  # Usar 0.5 para suavizar
        difficulty_scale=getattr(config, "difficulty_scale", 1.75)
    )
    print("="*70)
    
    # Seleccionar arquitectura
    model_type = config.model_type.lower()
    
    if model_type == 'resnet':
        model = ResNetCNN(
            input_shape=input_shape, 
            classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: ResNetCNN (recomendado para desbalance severo)")
    
    elif model_type == 'improved':
        model = ImprovedCNN(
            input_shape=input_shape,
            classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: ImprovedCNN (con SE-blocks)")
    
    elif model_type == 'simple_v2':
        model = SimpleCNN_v2(
            input_shape=input_shape,
            classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: SimpleCNN_v2 (mejorado)")
    
    else:
        # Default
        model = ImprovedCNN(
            input_shape=input_shape,
            classes=classes,
            dropout=getattr(config, "dropout", 0.4)
        ).to(device)
        print("🏗️  Modelo: ImprovedCNN (default)")
    
    # Imprimir arquitectura
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   - Total params: {total_params:,}")
    print(f"   - Trainable: {trainable_params:,}")
    
    # Loss function
    if use_focal_loss:
        print("\n🎯 Loss: Focal Loss (mejor para clases minoritarias)")
        criterion = FocalLoss(
            alpha=class_weights,
            gamma=focal_gamma,
            reduction='mean'
        )
    else:
        print("\n🎯 Loss: Weighted CrossEntropyLoss")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer con configuración mejorada
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=getattr(config, "weight_decay", 1e-4),
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    print(f"⚙️  Optimizer: AdamW (lr={config.learning_rate}, wd={getattr(config, 'weight_decay', 1e-4)})")
    
    return model, train_loader, val_loader, criterion, optimizer
