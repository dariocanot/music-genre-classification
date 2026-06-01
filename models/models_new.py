import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Single CNN  –  Inspired by the Kaggle notebook "music-genre-classification"
# ──────────────────────────────────────────────────────────────────────────────
#
# Original Keras architecture (from the notebook, for 13-MFCC input):
#   Conv2D(64, (3,3), relu)  → MaxPool2D((3,3), strides=2, same) → BN
#   Conv2D(32, (3,3), relu)  → MaxPool2D((3,3), strides=2, same) → BN
#   Conv2D(32, (2,2), relu)  → MaxPool2D((2,2), strides=2, same) → BN
#   Conv2D(16, (1,1), relu)  → MaxPool2D((1,1), strides=2, same) → BN
#   Flatten → Dense(64, relu) → Dropout(0.3) → Dense(num_classes, softmax)
#
# This PyTorch version keeps the same block structure but adapts to the
# FMA mel-spectrogram input of shape (1, 130, 128).  A dummy forward pass
# is used to dynamically compute the flattened feature size so the model
# works with any time × frequency resolution.
#
# Notes on the PyTorch port:
#   • PyTorch uses channels-first: (B, C, H, W).  The dataset provides
#     shape (B, 1, n_frames, n_mels) after adding a channel dimension.
#   • No explicit softmax is needed because PyTorch's CrossEntropyLoss
#     applies log-softmax internally.
# ──────────────────────────────────────────────────────────────────────────────


class SingleCNN(nn.Module):
    """
    CNN for music genre classification from mel-spectrogram features.

    Faithfully mirrors the 4-block CNN architecture defined in the reference
    notebook, translated to PyTorch and adapted for arbitrary input sizes.

    Expected input shape: (batch, 1, n_frames, n_mels)   [channels-first]
    Output: (batch, num_classes) raw logits – use with CrossEntropyLoss.
    """

    def __init__(self, input_shape, num_classes=8, dropout=0.3):
        """
        Parameters
        ----------
        input_shape : tuple
            (channels, n_frames, n_mels), e.g. (1, 130, 128).
        num_classes : int
            Number of genre classes (8 for FMA-small).
        dropout : float
            Dropout probability before the output layer.
        """
        super(SingleCNN, self).__init__()

        # ── Conv Block 1 ──
        # Notebook: Conv2D(64, (3,3), relu) → MaxPool((3,3), strides=2, same) → BN
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
        )

        # ── Conv Block 2 ──
        # Notebook: Conv2D(32, (3,3), relu) → MaxPool((3,3), strides=2, same) → BN
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
        )

        # ── Conv Block 3 ──
        # Notebook: Conv2D(32, (2,2), relu) → MaxPool((2,2), strides=2, same) → BN
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=2, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, ceil_mode=True),
            nn.BatchNorm2d(32),
        )

        # ── Conv Block 4 ──
        # Notebook: Conv2D(16, (1,1), relu) → MaxPool((1,1), strides=2, same) → BN
        self.block4 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=1, stride=2, padding=0, ceil_mode=True),
            nn.BatchNorm2d(16),
        )

        # ── Classifier head ──
        # Determine the flattened size by doing a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            dummy = self.block1(dummy)
            dummy = self.block2(dummy)
            dummy = self.block3(dummy)
            dummy = self.block4(dummy)
            flat_size = dummy.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# Squeeze-and-Excitation (SE) Channel Attention
# ──────────────────────────────────────────────────────────────────────────────
#
# Learns per-channel (per-frequency-filter) importance weights.
# For mel-spectrograms, this means the model can learn to emphasize
# the frequency bands that best distinguish confusing genre pairs
# (e.g., bass energy for rock vs pop, guitar timbre for rock vs country).
#
# Reference: Hu et al., "Squeeze-and-Excitation Networks" (CVPR 2018)
# ──────────────────────────────────────────────────────────────────────────────


class SqueezeExcitation(nn.Module):
    """
    SE block: Global pool → FC → ReLU → FC → Sigmoid → channel-wise scale.

    Parameters
    ----------
    channels : int
        Number of input channels.
    reduction : int
        Reduction ratio for the bottleneck (default: 8).
    """

    def __init__(self, channels, reduction=8):
        super(SqueezeExcitation, self).__init__()
        mid = max(channels // reduction, 4)  # at least 4 hidden units
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        # Squeeze: (B, C, H, W) → (B, C)
        scale = self.squeeze(x).view(b, c)
        # Excitation: (B, C) → (B, C)
        scale = self.excitation(scale).view(b, c, 1, 1)
        # Scale: channel-wise multiplication
        return x * scale


# ──────────────────────────────────────────────────────────────────────────────
# Improved CNN  –  Addresses overfitting and capacity issues observed with
#                  the original SingleCNN on GTZAN (95% train vs 72% val).
#                  Now with SE channel attention on deeper blocks
# ──────────────────────────────────────────────────────────────────────────────
#
# Key changes vs SingleCNN:
#   1. Channels INCREASE through the network (32 → 64 → 128 → 128) to build
#      richer representations at deeper layers.
#   2. BN → ReLU ordering (pre-activation pattern) for more stable gradients.
#   3. Dropout2d after each conv block — spatial dropout is far more effective
#      than only dropping dense neurons at the end.
#   4. Global Average Pooling replaces Flatten — eliminates ~1K params and
#      acts as strong structural regularisation.
#   5. Two-layer classifier head (128 → 64 → num_classes) with BN + Dropout
#      between layers for better decision boundaries.
#   6. SE attention on blocks 3 & 4 — learns which frequency bands are most
#      discriminative for confusing genre pairs (rock/pop/country).
# ──────────────────────────────────────────────────────────────────────────────


class ImprovedCNN(nn.Module):
    """
    Improved CNN for music genre classification from mel-spectrogram features.

    Designed to reduce the train/val accuracy gap observed with SingleCNN
    while maintaining or improving test-set accuracy.

    Expected input shape: (batch, 1, n_frames, n_mels)   [channels-first]
    Output: (batch, num_classes) raw logits.
    """

    def __init__(self, input_shape, num_classes=10, dropout=0.3):
        """
        Parameters
        ----------
        input_shape : tuple
            (channels, n_frames, n_mels), e.g. (1, 130, 128).
        num_classes : int
            Number of genre classes (10 for GTZAN, 8 for FMA-small).
        dropout : float
            Dropout probability used in spatial dropout and classifier.
        """
        super(ImprovedCNN, self).__init__()

        # ── Conv Block 1: 1 → 32 channels ──
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout * 0.5),   # lighter dropout early
        )

        # ── Conv Block 2: 32 → 64 channels ──
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout * 0.5),
        )

        # ── Conv Block 3: 64 → 128 channels ──
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout),
        )

        # ── Conv Block 4: 128 → 128 channels ──
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout),
        )

        # ── SE Attention on deeper blocks ──
        # Learns per-channel importance: which frequency filters matter
        # most for distinguishing confusing genre pairs.
        self.se3 = SqueezeExcitation(128, reduction=8)
        self.se4 = SqueezeExcitation(128, reduction=8)

        # ── Global Average Pooling ──
        # Replaces Flatten — averages each feature map into a single value.
        # Output: (batch, 128) regardless of spatial dimensions.
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # ── Classifier head ──
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.se3(x)           # SE attention after block 3
        x = self.block4(x)
        x = self.se4(x)           # SE attention after block 4
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

# ──────────────────────────────────────────────────────────────────────────────
# Focal Loss – For handling severe class imbalance
# ──────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Reduces weight of easy examples and focuses on hard negatives.
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection" (RetinaNet)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ──────────────────────────────────────────────────────────────────────────────
# SimpleCNN_v2 – Alternative simple architecture
# ──────────────────────────────────────────────────────────────────────────────

class SimpleCNN_v2(nn.Module):
    """
    Simplified CNN variant (v2) for quick experiments.
    Lighter version of ImprovedCNN.
    """
    def __init__(self, input_shape, num_classes=8, dropout=0.3):
        super(SimpleCNN_v2, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout * 0.5),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout * 0.5),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# ResNetCNN – ResNet-inspired architecture with residual blocks
# ──────────────────────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """Simple residual block"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNetCNN(nn.Module):
    """
    ResNet-inspired architecture for music genre classification.
    Uses residual connections for training deeper networks.
    """
    def __init__(self, input_shape, num_classes=8, dropout=0.4):
        super(ResNetCNN, self).__init__()
        
        self.conv_in = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Residual layers
        self.layer1 = self._make_layer(32, 32, 2, stride=1)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    
    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv_in(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x
