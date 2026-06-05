import os
import sys
# Resolve the project root directory and add it to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import torch

from models.models import SingleCNN, ImprovedCNN
from utils.utils import FMADataset, AdvancedAugment


class TestAudioPipeline(unittest.TestCase):
    def setUp(self):
        # Standard Mel-spectrogram input dimensions
        self.batch_size = 4
        self.frames = 130
        self.n_mels = 128
        self.classes = 10  # GTZAN has 10 genres

        # CNN input shape: (channels=1, frames, mel_bands)
        self.input_shape = (1, self.frames, self.n_mels)

    def test_single_cnn_forward_shape(self):
        """SingleCNN forward pass produces correct output shape."""
        model = SingleCNN(input_shape=self.input_shape, classes=self.classes)
        dummy_input = torch.zeros(self.batch_size, *self.input_shape)
        output = model(dummy_input)
        self.assertEqual(output.shape, (self.batch_size, self.classes))

    def test_improved_cnn_forward_shape(self):
        """ImprovedCNN (with SE Attention) forward pass produces correct output shape."""
        model = ImprovedCNN(input_shape=self.input_shape, classes=self.classes)
        dummy_input = torch.zeros(self.batch_size, *self.input_shape)
        output = model(dummy_input)
        self.assertEqual(output.shape, (self.batch_size, self.classes))

    def test_advanced_augment_shape_preserved(self):
        """AdvancedAugment keeps the input tensor shape unchanged."""
        augment = AdvancedAugment(prob=1.0, mask_prob=1.0)
        # Input shape: (channels=1, frames=130, mel_bands=128)
        dummy_tensor = torch.randn(1, self.frames, self.n_mels)
        augmented = augment(dummy_tensor)
        self.assertEqual(augmented.shape, dummy_tensor.shape)


if __name__ == '__main__':
    unittest.main()
