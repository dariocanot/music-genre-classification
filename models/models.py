import torch
import torch.nn as nn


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