"""
Utilities package for music genre classification.
Exports main utility functions and classes.
"""

import sys
import os

# Add parent directory to path to allow imports from parent
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from utils_new import (
        FMADataset,
        AdvancedAugment,
        HardExampleMining,
        calculate_class_weights_improved,
        mixup_data,
        get_weighted_sampler,
        get_data,
        make_loader,
        make,
    )
    
    __all__ = [
        "FMADataset",
        "AdvancedAugment",
        "HardExampleMining",
        "calculate_class_weights_improved",
        "mixup_data",
        "get_weighted_sampler",
        "get_data",
        "make_loader",
        "make",
    ]
except ImportError as e:
    print(f"Warning: Could not import from utils_new: {e}")
    __all__ = []
