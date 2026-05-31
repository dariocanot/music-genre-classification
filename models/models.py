import torch
import torch.nn as nn

class AudioANN(nn.Module):
    """
    Standard Feedforward Multilayer Perceptron (ANN) for Mel-spectrogram classification.
    Replicates the regularized Keras architecture in PyTorch.
    """
    def __init__(self, input_shape, classes=8):
        super(AudioANN, self).__init__()
        # input_shape should be (frames, mel_bands) e.g. (130, 128)
        self.input_dim = input_shape[0] * input_shape[1]
        
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, classes)
        )
        
    def forward(self, x):
        return self.network(x)


class BaselineCNN(nn.Module):
    """
    Standard Feedforward 2D Convolutional Neural Network (CNN) for Mel-spectrogram classification.
    Acts as a lightweight baseline for SimpleCNN.
    """
    def __init__(self, input_shape, classes=8):
        super(BaselineCNN, self).__init__()
        # input_shape should be (channels, frames, mel_bands) e.g. (1, 130, 128)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 4
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        
        # Calculate intermediate flat dimensions dynamically
        dummy_input = torch.zeros(1, *input_shape)
        with torch.no_grad():
            dummy_out = self.features(dummy_input)
        self.num_flatten = dummy_out.numel()
        
        self.classifier = nn.Sequential(
            nn.Linear(self.num_flatten, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, classes)
        )
        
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


class MultiScaleBlock(nn.Module):
    """
    Inception-style multi-scale feature extraction block.

    Three parallel branches capture patterns at different receptive field sizes:
      • Branch A  – 1×1 conv  (channel interactions, no spatial context)
      • Branch B  – 3×3 conv  (local timbral / spectral patterns)
      • Branch C  – two stacked 3×3 convs ≈ 5×5 effective receptive field
                    (wider temporal context / rhythmic patterns)

    Outputs are concatenated and fused through a 1×1 conv + BN + ReLU.
    """
    def __init__(self, in_channels, out_channels):
        super(MultiScaleBlock, self).__init__()
        # Each branch produces out_channels // 3 features (remainder goes to branch C)
        branch_a_ch = out_channels // 3
        branch_b_ch = out_channels // 3
        branch_c_ch = out_channels - branch_a_ch - branch_b_ch  # absorbs remainder

        # Branch A: 1×1
        self.branch_a = nn.Sequential(
            nn.Conv2d(in_channels, branch_a_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_a_ch),
            nn.ReLU(inplace=True),
        )

        # Branch B: 3×3
        self.branch_b = nn.Sequential(
            nn.Conv2d(in_channels, branch_b_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_b_ch),
            nn.ReLU(inplace=True),
        )

        # Branch C: two stacked 3×3 ≈ 5×5 effective RF
        self.branch_c = nn.Sequential(
            nn.Conv2d(in_channels, branch_c_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_c_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_c_ch, branch_c_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_c_ch),
            nn.ReLU(inplace=True),
        )

        # Fusion: 1×1 conv to mix multi-scale features
        concat_ch = branch_a_ch + branch_b_ch + branch_c_ch  # == out_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(concat_ch, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        a = self.branch_a(x)
        b = self.branch_b(x)
        c = self.branch_c(x)
        out = torch.cat([a, b, c], dim=1)
        return self.fuse(out)


class ImprovedCNN(nn.Module):
    """
    Improved CNN for Mel-spectrogram music genre classification.

    Architecture overview (input: B × 1 × 130 × 128 mel-spectrogram):
    ┌────────────────────────────────────────────────────┐
    │  Stem:  Conv2d(1→32, 3×3) → BN → ReLU → Pool(2)  │
    │  Stage 1:  SEResBlock(32→64)       → Pool(2)      │
    │  Stage 2:  SEResBlock(64→128)      → Pool(2)      │
    │  Stage 3:  MultiScaleBlock(128→256)                │
    │  Stage 4:  SEResBlock(256→256)     → Pool(2)      │
    │  Head:   GAP → FC(256→128) → ReLU → Drop → FC→C  │
    └────────────────────────────────────────────────────┘

    Key improvements over BaselineCNN:
      1. Depthwise separable convolutions  — ~8× fewer params per conv layer
      2. Squeeze-and-Excitation attention   — channel recalibration
      3. Multi-scale inception branch       — captures local + global patterns
      4. Residual skip connections           — healthy gradient flow
      5. Global Average Pooling              — translation-invariant, lightweight head
    """
    def __init__(self, input_shape, classes=8, dropout=0.3):
        super(ImprovedCNN, self).__init__()
        # input_shape: (1, frames, mel_bands)  e.g. (1, 130, 128)

        # ── Stem ──
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Stage 1: SE Residual Block  32 → 64 ──
        self.stage1 = nn.Sequential(
            SEResBlock(32, 64, dropout=dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Stage 2: SE Residual Block  64 → 128 ──
        self.stage2 = nn.Sequential(
            SEResBlock(64, 128, dropout=dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Stage 3: Multi-Scale Block  128 → 256 ──
        self.stage3 = MultiScaleBlock(128, 256)

        # ── Stage 4: SE Residual Block  256 → 256  (same-dim residual) ──
        self.stage4 = nn.Sequential(
            SEResBlock(256, 256, dropout=dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Classification Head ──
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        # x: (B, 1, Frames, Mel_bands)
        x = self.stem(x)     # (B, 32,  F/2,  M/2)
        x = self.stage1(x)   # (B, 64,  F/4,  M/4)
        x = self.stage2(x)   # (B, 128, F/8,  M/8)
        x = self.stage3(x)   # (B, 256, F/8,  M/8)  — no pooling in multi-scale
        x = self.stage4(x)   # (B, 256, F/16, M/16)
        x = self.global_pool(x)          # (B, 256, 1, 1)
        x = torch.flatten(x, 1)          # (B, 256)
        x = self.classifier(x)           # (B, classes)
        return x