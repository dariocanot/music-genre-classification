[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/q8ehZwh-)
# Music Genere Classification
This project implements a deep learning-based music genre classification system using Convolutional Neural Networks (CNNs). The system processes audio files by extracting mel-spectrogram features and classifies them into one of 8 music genres. The project compares two CNN architectures: a basic SingleCNN model (inspired by Kaggle reference implementations) and an ImprovedCNN model with enhanced feature extraction capabilities.

Our primary contacless is build an accurate music genre classifier using mel-spectrogram representations of audio. Firstly develop an efficient audio preprocessing pipeline. Apply advanced training techniques when implementing our models: learning rate scheduling, early stopping, and batch normalization. And finally Evaluate model performance on held-out test sets with detailed classification metrics

Our Data source is the GTZAN Genre Classification Dataset (10 genres, 30-second audio clips), we placed the raw WAV files in `Data/genres_original/` directory with structure:
  ```
  Data/genres_original/
  ├── blues/
  ├── classical/
  ├── country/
  ├── disco/
  ├── hiphop/
  ├── jazz/
  ├── metal/
  ├── pop/
  ├── reggae/
  └── rock/
  ```
Download from https://www.kaggle.com/andradaolteanu/gtzan-dataset-music-genre-classification or official GTZAN repository

## Dependencies & Requirements

- Python 3.8+
- CUDA 11.0+ (for GPU acceleration, optional but recommended)
- conda or pip for package management

The project uses the following core libraries (see `environment.yml` for complete list):
- **PyTorch** (torch, torchvision, torchaudio): Deep learning framework
- **NumPy**: Numerical computing
- **librosa**: Audio feature extraction (mel-spectrograms)
- **scikit-learn**: Classification metrics and utilities
- **Weights & Biases (wandb)**: Experiment tracking and visualization
- **ONNX**: Model interoperability format
- **tqdm**: Progress bars
- **TensorBoard**: Training visualization

### Installation

1. **Create conda environment** with all dependencies:
   ```bash
   conda env create --file environment.yml
   conda activate dl-example
   ```

2. **Verify installation**:
   ```bash
   python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
   ```

## Reproduction Guide

### Step 1: Prepare Datasets

**For GTZAN:**
```bash
python preprocess_gtzan.py \
    --source_dir "path/to/Data" \
    --output_dir "./data_gtzan" \
    --n_mels 128 \
    --n_segments 10
```

**For FMA:**
```bash
python preprocess_fma.py \
    --source_dir "path/to/Data" \
    --output_dir "./data_fma" \
    --n_mels 128
```

Output: Three NPZ files per dataset (`fma_mel_training.npz`, `fma_mel_validation.npz`, `fma_mel_test.npz`)

### Step 2: Train Model

**Train with default settings (ImprovedCNN on GTZAN)**:
```bash
python main_new.py --data_dir ./data_gtzan --epochs 100 --batch_size 32
```

**Train with custom configuration**:
```bash
python main_new.py \
    --data_dir ./data_gtzan \
    --architecture ImprovedCNN \
    --epochs 150 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --early_stop_patience 10
```

**Available architectures**: `SingleCNN`, `ImprovedCNN`

### Step 3: Evaluate Model

```bash
python main_new.py --data_dir ./data_gtzan --test_only --checkpoint ./best_model.pth
```

### Step 4: Monitor Training (Optional)

- **wandb**: Login and track experiments in real-time at [wandb.ai](https://wandb.ai/)
- **TensorBoard**: `tensorboard --logdir ./runs`

### Reproducibility Settings

All experiments use fixed random seeds for reproducibility:
- `random.seed(42)`
- `np.random.seed(42)`
- `torch.manual_seed(42)`
- `torch.cuda.manual_seed_all(42)`
- `torch.backends.cudnn.deterministic = True`

## Results Obtained

### Training Configuration
- **Datasets**: GTZAN (8 genres), FMA (8 genres)
- **Input Features**: 128-band log-mel spectrograms (130 frames × 128 frequency bins)
- **Training Split**: 70% training, 15% validation, 15% test
- **Batch Size**: 32
- **Optimizer**: Adam (lr=0.001)
- **Loss Function**: CrossEntropyLoss

### Model Performance

## Code structure
You must create as many folders as you consider. You can use the proposed structure or replace it by the one in the base code that you use as starting point. Do not forget to add Markdown files as needed to explain well the code and how to use it.

## Example Code
The given code is a simple CNN example training on the MNIST dataset. It shows how to set up the [Weights & Biases](https://wandb.ai/site)  package to monitor how your network is learning, or not.

Before running the code you have to create a local environment with conda and activate it. The provided [environment.yml](https://github.com/ML-DL-Teaching/Template-Project/blob/main/environment.yml) file has all the required dependencies. Run the following command: ``conda env create --file environment.yml `` to create a conda environment called "dl-example" with all the required dependencies and then activate it:
```
conda activate dl-example
```

To run the example code:
```
python main.py
```



## Contributors
David Trueba Periago 1745494@uab.cat
Dario Cano Torres 1745455@uab.cat
Noel Montoya Xandri 1748029@uab.cat

Neural Networks and Deep Learning
BSc Artificial Intelligence
UAB, 2025
