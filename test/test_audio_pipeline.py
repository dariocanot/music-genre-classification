import os
import sys
# Resolve the project root directory and add it to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import torch
import numpy as np

from models_new import AudioANN, BaselineCNN, SimpleCNN
from utils_new import FMADataset

class TestAudioPipeline(unittest.TestCase):
    def setUp(self):
        # Default specifications for standard Mel-spectrogram inputs
        self.batch_size = 4
        self.frames = 130
        self.n_mels = 128
        self.classes = 8
        
        # Test input shapes
        self.cnn_input_shape = (1, self.frames, self.n_mels)
        self.ann_input_shape = (self.frames, self.n_mels)
        
    def test_audio_ann_shape(self):
        """Verify that AudioANN outputs correct shape and performs forward pass."""
        model = AudioANN(input_shape=self.ann_input_shape, classes=self.classes)
        # ANN expects (Batch, Frames, Mel_bands) or (Batch, Frames * Mel_bands)
        # In our utils, ANN is passed a flattened sequential block
        dummy_input = torch.zeros(self.batch_size, *self.ann_input_shape)
        output = model(dummy_input)
        
        self.assertEqual(output.shape, (self.batch_size, self.classes))
        
    def test_baseline_cnn_shape(self):
        """Verify that Baseline2D-CNN outputs correct shape and performs forward pass."""
        model = BaselineCNN(input_shape=self.cnn_input_shape, classes=self.classes)
        # Input shape: (Batch, Channels=1, Frames, Mel_bands)
        dummy_input = torch.zeros(self.batch_size, *self.cnn_input_shape)
        output = model(dummy_input)
        
        self.assertEqual(output.shape, (self.batch_size, self.classes))
        
    def test_simple_cnn_shape(self):
        """Verify that SimpleCNN outputs correct shape and performs forward pass."""
        model = SimpleCNN(input_shape=self.cnn_input_shape, classes=self.classes)
        # Input shape: (Batch, Channels=1, Frames, Mel_bands)
        dummy_input = torch.zeros(self.batch_size, *self.cnn_input_shape)
        output = model(dummy_input)
        
        self.assertEqual(output.shape, (self.batch_size, self.classes))

    def test_simple_augment_transform(self):
        """Verify that SimpleAugment outputs correct tensor shapes."""
        from utils_new import SimpleAugment
        
        augment = SimpleAugment(prob=1.0)  # Force augmentation for testing
        # Input shape: (Channels=1, Time=130, Freq=128)
        dummy_tensor = torch.randn(1, self.frames, self.n_mels)
        augmented = augment(dummy_tensor)
        
        self.assertEqual(augmented.shape, dummy_tensor.shape)

if __name__ == '__main__':
    unittest.main()
