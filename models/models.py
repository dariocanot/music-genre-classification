import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# Legacy ConvNet (MNIST demo – kept for reference)
# ──────────────────────────────────────────────
class ConvNet(nn.Module):
    def __init__(self, kernels, classes=10):
        super(ConvNet, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(1, kernels[0], kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, kernels[1], kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.fc = nn.Linear(7 * 7 * kernels[-1], classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out


# ──────────────────────────────────────────────
# AudioANN – Fully-connected network for audio
# ──────────────────────────────────────────────
class AudioANN(nn.Module):
    """
    A fully-connected (ANN) classifier for audio mel-spectrograms.

    Architecture
    ────────────
    The network receives a spectrogram of shape (1, frames, mel_bands),
    flattens it to a single vector, and passes it through three hidden
    layers with BatchNorm, ReLU activations, and Dropout for
    regularisation, ending with a softmax-ready logits layer.

    Parameters
    ----------
    input_shape : tuple (frames, mel_bands)
        Spatial dimensions of a single spectrogram **without** the
        channel axis (e.g. (130, 128)).
    classes : int
        Number of output classes (genres).
    dropout : float
        Dropout probability applied after each hidden layer.
    """

    def __init__(self, input_shape, classes=8, dropout=0.3):
        super(AudioANN, self).__init__()

        frames, mel_bands = input_shape
        flat_dim = frames * mel_bands  # 130 × 128 = 16 640

        self.flatten = nn.Flatten()

        self.network = nn.Sequential(
            # ── Hidden layer 1 ──
            nn.Linear(flat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            # ── Hidden layer 2 ──
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            # ── Hidden layer 3 ──
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            # ── Output ──
            nn.Linear(128, classes),
        )

    def forward(self, x):
        # x arrives as (batch, 1, frames, mel_bands) from FMADataset
        x = self.flatten(x)
        return self.network(x)


# ──────────────────────────────────────────────
# BaselineCNN – kept as a stub for future work
# ──────────────────────────────────────────────
class BaselineCNN(nn.Module):
    """
    Placeholder CNN for mel-spectrogram classification.
    Will be implemented in a later milestone.
    """

    def __init__(self, input_shape, classes=8):
        super(BaselineCNN, self).__init__()
        channels, frames, mel_bands = input_shape

        self.features = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Compute the flattened size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, channels, frames, mel_bands)
            out = self.features(dummy)
            flat_size = out.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Linear(flat_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)