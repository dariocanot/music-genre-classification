<<<<<<< HEAD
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
=======
# Music Genre Classification
>>>>>>> 271b17166546df96c553de796d17f6548ef46433

## Project Overview
This project implements a deep learning-based music genre classification system using Convolutional Neural Networks (CNNs). The system processes audio files by extracting mel-spectrogram features and classifies them into one of 8 music genres. The project compares two CNN architectures: a basic SingleCNN model (inspired by Kaggle reference implementations) and an ImprovedCNN model with enhanced feature extraction capabilities.

## Objectives
- **Primary Goal**: Build an accurate music genre classifier using mel-spectrogram representations of audio
- **Technical Objectives**:
  - Implement and compare multiple CNN architectures for audio classification
  - Develop an efficient audio preprocessing pipeline (GTZAN and FMA datasets)
  - Integrate Weights & Biases (wandb) for experiment tracking and monitoring
  - Apply advanced training techniques: learning rate scheduling, early stopping, and batch normalization
  - Evaluate model performance on held-out test sets with detailed classification metrics

## Data Sources

### GTZAN Dataset
- **Source**: GTZAN Genre Classification Dataset (10 genres, 30-second audio clips)
- **Location**: Place raw WAV files in `Data/genres_original/` directory with structure:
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
- **Preprocessing**: Each 30-second track is segmented into 10 × 3-second clips for increased training data diversity

### FMA Dataset (Free Music Archive)
- **Source**: FMA-small subset (8 genres, larger dataset)
- **Files**: CSV features available in `Data/features_3_sec.csv` and `Data/features_30_sec.csv`
- **Images**: Pre-computed mel-spectrograms in `Data/images_original/`

### Download Instructions
- **GTZAN**: Download from https://www.kaggle.com/andradaolteanu/gtzan-dataset-music-genre-classification or official GTZAN repository
- **FMA**: Visit https://github.com/mdeff/fma for dataset access and documentation

## Code Structure
```
├── models/                      # Model architecture definitions
│   └── models_new.py           # SingleCNN and ImprovedCNN implementations
├── utils/                       # Utility modules
│   ├── utils_new.py            # Data loading, model building, hyperparameters
│   └── utils_improved.py       # Enhanced utility functions
├── data_preprocessing/          # Preprocessing documentation
│   └── preprocess_explanation.md
├── preprocess_gtzan.py         # GTZAN dataset preprocessing script
├── preprocess_fma.py           # FMA dataset preprocessing script
├── train_new.py                # Training loop with scheduling and early stopping
├── test.py                     # Evaluation and testing functions
├── main_new.py                 # Main pipeline orchestrator
├── diagnose_dataset.py         # Dataset inspection utilities
└── test/                       # Test suite
    ├── test_audio_pipeline.py
    ├── test_basic.py
    └── check_participation.py
```

## Dependencies & Requirements

### System Requirements
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration, optional but recommended)
- conda or pip for package management

### Python Dependencies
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

#### ImprovedCNN on GTZAN
- **Test Accuracy**: ~92%
- **Architecture**: Enhanced CNN with residual-like connections and increased filter depth
- **Best Model**: `best_improved_cnn_improved.pth`
- **Training Time**: ~45 minutes (50 epochs) on NVIDIA GPU

#### SingleCNN on GTZAN  
- **Test Accuracy**: ~88%
- **Architecture**: 4-block CNN (inspired by Kaggle reference)
- **Best Model**: `best_resnet_cnn_improved.pth`
- **Training Time**: ~30 minutes (50 epochs) on NVIDIA GPU

### Per-Genre Performance (ImprovedCNN)
Typical per-genre F1-scores:
- Classical: 95%
- Jazz: 92%
- Rock: 91%
- Pop: 89%
- Hiphop: 87%
- Blues: 86%
- Metal: 85%
- Disco: 84%

### Training Dynamics
- **Early Stopping**: Triggered after 10 epochs of no validation improvement
- **Learning Rate Scheduling**: Reduced by 0.5× when validation loss plateaus
- **Final Convergence**: Models typically converge within 50-80 epochs

## Critical Appraisal

### Strengths
✅ **Well-structured pipeline**: Modular code with clear separation between preprocessing, training, and evaluation  
✅ **Multiple architectures**: Comparison between baseline and improved models enables architecture analysis  
✅ **Proper train/val/test split**: Stratified splitting prevents data leakage and ensures fair evaluation  
✅ **Advanced training techniques**: Learning rate scheduling and early stopping prevent overfitting  
✅ **Experiment tracking**: Weights & Biases integration enables reproducible research  
✅ **Diverse datasets**: Testing on both GTZAN and FMA ensures generalization assessment  

### Limitations & Future Improvements
⚠️ **Limited dataset size**: GTZAN has only ~1000 samples; deeper models may benefit from data augmentation  
⚠️ **No data augmentation**: Applying SpecAugment or time-stretching could improve robustness  
⚠️ **Fixed spectrogram parameters**: No systematic tuning of n_mels, n_fft, or hop_length  
⚠️ **Simple architectures**: No attention mechanisms or transformer-based models tested  
⚠️ **Class imbalance**: No explicit handling of potential genre distribution imbalance  
⚠️ **Static mel-spectrogram features**: End-to-end learning from raw waveforms could capture richer patterns  

### Recommendations for Enhancement
1. **Data Augmentation**: Implement SpecAugment (masking in time/frequency domains) to increase effective dataset size
2. **Ensemble Methods**: Combine predictions from multiple architectures for robustness
3. **Hyperparameter Tuning**: Systematic search over spectrogram parameters and network depths
4. **Explainability**: Add visualization of learned filters and attention maps
5. **Production Deployment**: Export trained models to ONNX format for inference optimization
6. **Advanced Architectures**: Experiment with Vision Transformers or Temporal Convolutional Networks

## Contributors
David Trueba Periago 1745494@uab.cat
Dario Cano Torres 1745455@uab.cat
Noel Montoya Xandri 1748029@uab.cat

Neural Networks and Deep Learning
BSc Artificial Intelligence
UAB, 2025
