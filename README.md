[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/q8ehZwh-)

# Music Genre Classification using Deep CNNs with Squeeze-and-Excitation Attention

This repository contains the code, evaluation, and documentation for the Neural Networks and Deep Learning project (BSc in Artificial Intelligence, UAB, 2025/2026).

---

## Project Overview & Objectives

The goal of this project is to develop and refine a deep learning-based system that classifies music tracks into their corresponding genres using raw audio features processed as mel-spectrograms.

### Objectives
- **End-to-End Deep Learning**: Extract 128-band log-mel spectrogram representations directly from raw WAV files.
- **Architectural Exploration**: Implement and compare a baseline network (`SingleCNN`) with an advanced custom-designed architecture (`ImprovedCNN`) featuring Squeeze-and-Excitation (SE) channel attention.
- **Ambiguity Resolution**: Implement **Track-Level Voting** (both soft and hard) to combine predictions of short audio segments into a robust, song-level classification.
- **Experiment Tracking & Logging**: Use Weights & Biases (wandb) for experiment tracking, hyperparameter exploration, and model logging.
- **Rigorous Appraisal**: Conduct quantitative (classification reports, confusion matrices) and qualitative evaluations to analyze typical genre confusions (e.g., Pop vs. Rock).

---

## Repository Structure

```
├── models/
│   └── models.py            # SingleCNN, ImprovedCNN, SE Attention, ResNetCNN, FocalLoss
├── utils/
│   └── utils.py             # Dataset loading, data augmentation, class weights, make()
├── preprocess_gtzan.py          # Preprocesses GTZAN audio files to NPZ mel-spectrogram files
├── train.py                 # Training loop with cosine LR scheduling, early stopping, grad clipping
├── test/
│   └── test.py              # Segment-level evaluation & track-level voting (soft + hard)
├── main.py                  # Main project orchestrator (config, train, evaluate)
├── diagnose_dataset.py          # Script for verifying NPZ file integrity
├── environment.yml              # Anaconda environment definition
├── improved_cnn_se_architecture.svg  # Architecture diagram of the final model
└── README.md                    # This file
```

---

## Dataset & Download Instructions

### GTZAN Dataset
- **Description**: 1,000 audio tracks (30 seconds each) evenly distributed across **10 genres**: `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`.
- **Download**: [Kaggle – GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) or the official GTZAN repository.
- **Local Layout**: Place raw audio files in:
  ```
  data/genres_original/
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

## Dependencies & Installation

All dependencies are defined in [`environment.yml`](environment.yml).

```bash
# 1. Create the Anaconda environment
conda env create --file environment.yml
conda activate dl-example

# 2. Verify CUDA availability (recommended for training)
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## Reproduction Guide

### Step 1: Preprocess Raw Audio to Mel-Spectrograms

Each 30-second track is divided into **10 × 3-second segments** (10,000 total). The output split is **80% train / 10% val / 10% test**.

```bash
python preprocess_gtzan.py \
    --source_dir "./data" \
    --output_dir "./data" \
    --n_mels 128 \
    --n_segments 10
```

Generates three NPZ files in `./data/`:
- `fma_mel_training.npz` — 8,000 training segments
- `fma_mel_validation.npz` — 1,000 validation segments
- `fma_mel_test.npz` — 1,000 test segments

> **Note:** NPZ files use the `fma_` prefix internally to maintain pipeline compatibility regardless of dataset.

### Step 2: Train a Model

```bash
# Train final model (ImprovedCNN + SE Attention) — default
python main.py --data_dir ./data --architecture ImprovedCNN --epochs 100 --batch_size 32

# Train baseline
python main.py --data_dir ./data --architecture SingleCNN --epochs 100 --batch_size 32

# Disable Weights & Biases (offline mode)
python main.py --data_dir ./data --no_wandb
```

### Step 3: Evaluate from Checkpoint

```bash
python main.py --data_dir ./data --test_only --checkpoint ./best_model.pth
```

### Step 4: Monitor Training (Optional)

- **wandb**: Experiments tracked automatically at [wandb.ai](https://wandb.ai/)
- **TensorBoard**: `tensorboard --logdir ./runs`

### Reproducibility

All experiments use fixed random seeds:
```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
```

---

## Methodology & Architectures

### Architecture Evolution

We explored five model configurations, each addressing limitations of the previous:

| Stage | Architecture | Key Feature | Test Acc (Seg) | Overfit Gap |
|:---:|:---|:---|:---:|:---:|
| 0 | `SingleCNN` | Baseline — funnel channels (64→16), Flatten | ~74% | ~21% |
| 1 | `SimpleCNN_v2` | Growing channels (32→64→128), Global Avg Pool | ~76% | ~18% |
| 2 | `ResNetCNN` | Residual skip connections, 3 blocks | ~76% | ~17% |
| 3 | `ImprovedCNN` | Double-conv VGG blocks, Spatial Dropout2d | ~77% | ~17% |
| **4** | **`ImprovedCNN + SE`** | **SE Attention after blocks 3 & 4** | **83.07%** | **~12%** |

### Baseline Architecture — `SingleCNN`
- **Structure**: 4 conv blocks with **decreasing** channels (64 → 32 → 32 → 16), Flatten, Dense(64)
- **Limitation**: Inverted capacity bottleneck, Flatten causes massive dense layer, no spatial dropout → severe overfitting (95% train vs. 74% test).

### Final Architecture — `ImprovedCNN` with SE Attention
- **Double-Convolution Blocks** (VGG-style): two convolutions before each MaxPool learn richer local features before downsampling
- **Growing Channels**: 32 → 64 → 128 → 128 (shallow = simple patterns, deep = genre-level concepts)
- **Spatial Dropout (`Dropout2d`)**: zeroes entire channels (not pixels) — highly effective for correlated spectrogram features. Rate 15% on blocks 1–2, 30% on blocks 3–4
- **Squeeze-and-Excitation (SE) Attention**: placed after blocks 3 and 4; learns a per-channel importance score via global pooling → small MLP → sigmoid scaling. Acts as an automatic "equalizer" that amplifies genre-discriminating frequency channels
- **Global Average Pooling**: replaces Flatten — reduces parameters from ~1M to **452,394** and prevents dense-layer overfitting
- **Optimizer**: AdamW (lr=0.001, weight_decay=1e-4)
- **Loss**: Weighted CrossEntropyLoss with label_smoothing=0.1; mild 1.15× boost for Rock, Pop, Country, Disco
- **LR Schedule**: Linear warmup (5 epochs) + Cosine Annealing
- **Early Stopping**: patience=15 (best checkpoint: epoch 78)
- **Gradient Clipping**: max_norm=1.0
- **Data Augmentation**: time shift, frequency shift, SpecAugment masking (training only)

---

## Results & Comparative Analysis

### Experiment History (GTZAN Test Set)

| Run | Model | Key Change | Seg Acc | Track Hard Vote |
|:---|:---|:---|:---:|:---:|
| `super-vortex-12` | ImprovedCNN | Focal Loss + over-regularization | 73.40% | — |
| *Intermediate* | ImprovedCNN | Cross-Entropy, softer regularization | 82.87% | — |
| `hardy-flower-13` | ImprovedCNN | Mixup (α=0.4) + heavy class boost (1.4×) | 80.80% | — |
| **`dainty-spaceship-14`** | **ImprovedCNN + SE** | **SE Attention + no Mixup + mild boost (1.15×)** | **83.07%** | **87.33%** |

### Final Model — Detailed Evaluation (`dainty-spaceship-14`)

**Training configuration:**
- Dataset: GTZAN — 10 genres, 10,000 segments (80/10/10 split)
- Epochs: 93 (best at epoch 78, val_acc = 82.33%)
- Parameters: ~452,394

#### Segment-Level Report (1,500 test segments)
**Accuracy: 83.07%**
```
               precision    recall  f1-score   support

        blues       0.92      0.89      0.91       150
    classical       0.94      0.99      0.96       150
      country       0.81      0.92      0.86       150
        disco       0.79      0.72      0.76       150
       hiphop       0.75      0.92      0.83       150
         jazz       0.94      0.88      0.91       150
        metal       0.91      0.90      0.91       150
          pop       0.69      0.71      0.70       150
       reggae       0.86      0.75      0.80       150
         rock       0.70      0.61      0.65       150

     accuracy                           0.83      1500
    macro avg       0.83      0.83      0.83      1500
 weighted avg       0.83      0.83      0.83      1500
```

#### Track-Level Hard Vote Report (150 full songs)
**Accuracy: 87.33%  (+4.26% over segment-level)**
```
               precision    recall  f1-score   support

        blues       0.93      0.93      0.93        15
    classical       0.94      1.00      0.97        15
      country       0.88      1.00      0.94        15
        disco       0.86      0.80      0.83        15
       hiphop       0.79      1.00      0.88        15
         jazz       1.00      0.87      0.93        15
        metal       0.93      0.93      0.93        15
          pop       0.73      0.73      0.73        15
       reggae       0.92      0.80      0.86        15
         rock       0.77      0.73      0.75        15

     accuracy                           0.87       150
    macro avg       0.88      0.88      0.88       150
 weighted avg       0.88      0.87      0.87       150
```

---

## Critical Appraisal

### What Worked
1. **Track-Level Voting**: Aggregating 10 segment predictions per song via majority vote provided a **+4.26%** accuracy boost (83.07% → 87.33%) by cancelling out atypical 3-second windows (silent intros, guitar solos)
2. **SE Attention**: Added ~8,000 parameters but improved the model's discrimination of spectrally similar genres (Rock, Pop, Country) by adaptively weighting active frequency channels
3. **Global Average Pooling**: Eliminated the expensive Flatten layer, halving overfitting and cutting parameters vs. a comparable Flatten-based model
4. **Cosine LR Schedule with Warmup**: Smooth annealing avoided the aggressive LR crashes caused by ReduceLROnPlateau used in earlier runs

### What Did Not Work
1. **Mixup Augmentation** (α=0.4): Blending acoustically similar genres (Rock + Pop) created artificial chimeras that confused the model further, dropping accuracy from 82.87% to 80.80%. Mixup works best with sharp, non-overlapping class boundaries
2. **Focal Loss**: Over-emphasised already-rare misclassifications, destabilising training (73.40%). Weighted CrossEntropy with label smoothing was more stable
3. **Heavy Class Boost (1.4×)**: Skewed predictions toward boosted classes, hurting precision on others. Reduced to 1.15× in the final run

### Future Directions
- **Pretrained Audio Representations**: Self-supervised models like Audio Spectrogram Transformer (AST) or CLAP as feature extractors
- **Temporal Ensembling**: Lightweight Transformer encoder over the 10 segment vectors instead of flat majority voting
- **End-to-End Waveform Learning**: Raw waveform models (WaveNet, EnCodec) that bypass hand-crafted mel features

---

## Contributors

**Group 16 — Neural Networks and Deep Learning Project**

| Name | Email |
|:---|:---|
| David Trueba Periago | [1745494@uab.cat](mailto:1745494@uab.cat) |
| Dario Cano Torres | [1745455@uab.cat](mailto:1745455@uab.cat) |
| Noel Montoya Xandri | [1748029@uab.cat](mailto:1748029@uab.cat) |

**Course**: Neural Networks and Deep Learning
**Degree**: BSc in Artificial Intelligence
**Institution**: Universitat Autònoma de Barcelona (UAB), 2025/2026
