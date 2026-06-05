"""
Models package for music genre classification.
Exports neural network architectures and loss functions.
"""

import sys
import os

# Add parent directory to path to allow imports from parent
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from models.models import (
        FocalLoss,
        SqueezeExcitation,
        SingleCNN,
        ImprovedCNN,
        ResidualBlock,
        ResNetCNN,
        SimpleCNN_v2,
    )
    
    __all__ = [
        "FocalLoss",
        "SqueezeExcitation",
        "SingleCNN",
        "ImprovedCNN",
        "ResidualBlock",
        "ResNetCNN",
        "SimpleCNN_v2",
    ]
except ImportError as e:
    print(f"Warning: Could not import from models.models: {e}")
    __all__ = []
