import torch
import torch.nn as nn

# Conventional and convolutional neural network

class ConvNet(nn.Module):
    def __init__(self, kernels, classes=10):
        super(ConvNet, self).__init__()
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, kernels[0], kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.fc = nn.Linear(7 * 7 * kernels[-1], classes)
        
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class SimpleCNN(nn.Module):
    """
    Simple 2D CNN architecture for Mel-spectrogram music genre classification.
    
    Structure:
        Input: (B, 1, 130, 128) mel-spectrogram
        ↓
        Conv Block 1: 1→32 channels (ReLU + BatchNorm + MaxPool)
        ↓
        Conv Block 2: 32→64 channels (ReLU + BatchNorm + MaxPool)
        ↓
        Conv Block 3: 64→128 channels (ReLU + BatchNorm + MaxPool)
        ↓
        GlobalAvgPool
        ↓
        FC Head: 128→64→classes
    """
    def __init__(self, input_shape, classes=8, dropout=0.3):
        super(SimpleCNN, self).__init__()
        
        # Conv Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Conv Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Conv Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully Connected Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, classes),
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x





# ---------------------------------------------------------------------------
# Improved CNN  –  SE-Attention + Depthwise-Separable + Multi-Scale + Residual
# ---------------------------------------------------------------------------

class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation block for channel-wise attention.
    Recalibrates channel feature responses by explicitly modelling
    inter-channel dependencies through a lightweight gating mechanism.

    Reference: Hu et al., "Squeeze-and-Excitation Networks" (CVPR 2018)
    """
    def __init__(self, channels, reduction=16):
        super(SqueezeExcitation, self).__init__()
        mid = max(channels // reduction, 4)  # floor at 4 to avoid degenerate FC
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: (B, C, H, W) -> (B, C)
        scale = self.squeeze(x).view(b, c)
        # Excitation: (B, C) -> (B, C)
        scale = self.excitation(scale).view(b, c, 1, 1)
        # Scale: element-wise channel recalibration
        return x * scale


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution: factorises a standard convolution into
    a depthwise conv (spatial filtering per channel) followed by a pointwise
    1×1 conv (channel mixing).  Reduces parameters by roughly k² times
    compared to a standard conv with kernel size k.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, stride=stride, padding=padding,
            groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, bias=False
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class SEResBlock(nn.Module):
    """
    Residual block with Depthwise Separable Convolutions and SE attention.

    Structure:
        x ─┬─ DSConv → BN → ReLU → DSConv → BN → SE → (+) → ReLU → Dropout
           └──────────── (1×1 projection if dims change) ──┘
    """
    def __init__(self, in_channels, out_channels, dropout=0.2, se_reduction=16):
        super(SEResBlock, self).__init__()

        self.conv_path = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
        )

        self.se = SqueezeExcitation(out_channels, reduction=se_reduction)

        # Shortcut: identity when channels match, else 1×1 projection
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv_path(x)
        out = self.se(out)
        out = self.relu(out + residual)
        out = self.dropout(out)
        return out