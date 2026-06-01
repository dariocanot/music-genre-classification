# Music Genre Classification using Deep CNNs with Squeeze-and-Excitation Attention

This repository contains the code, evaluation, and documentation for the Neural Networks and Deep Learning project (BSc in Artificial Intelligence, UAB, 2025/2026).

---

## 📌 Project Overview & Objectives

The goal of this project is to develop and refine a deep learning-based system that can classify music tracks into their corresponding genres using raw audio features.

### Objectives
- **End-to-End Deep Learning**: Extract 128-band log-mel spectrogram representations directly from raw WAV/MP3 files.
- **Architectural Exploration**: Implement and compare a baseline network (`SingleCNN`) with an advanced, custom-designed architecture (`ImprovedCNN`) featuring Squeeze-and-Excitation (SE) channel attention.
- **Ambiguity Resolution**: Implement **Track-Level Voting** (both soft and hard) to combine predictions of short audio segments into a robust, song-level classification.
- **Experiment Tracking & Logging**: Use Weights & Biases (wandb) for experiment tracking, hyperparameter exploration, and model logging.
- **Rigorous Appraisal**: Conduct quantitative (classification reports, confusion matrices) and qualitative evaluations to analyze typical genre confusions (e.g., Pop vs. Rock).

---

## 📁 Repository Structure

The project code is organized as follows:

```
├── models/
│   └── models_new.py            # SingleCNN, ImprovedCNN, SE Attention, and Focal Loss
├── utils/
│   └── utils_new.py             # Dataset loading, data augmentation, class weights
├── data_preprocessing/
│   └── preprocess_explanation.md # Documentation of the audio features
├── preprocess_gtzan.py          # Preprocesses GTZAN audio files to NPZ files
├── preprocess_fma.py            # Preprocesses FMA small dataset audio to NPZ files
├── train_new.py                 # Training and validation loops with learning rate schedulers
├── test.py                      # Segment-level evaluation & track-level voting logic
├── main_new.py                  # Main project orchestrator (config, train, evaluate)
├── diagnose_dataset.py          # Script for verifying NPZ file integrity
├── environment.yml              # Anaconda environment definition
├── README.md                    # Original readme file
└── README_new.md                # Updated comprehensive project report (this file)
```

---

## 💾 Dataset & Download Instructions

The system supports two primary audio datasets:

### 1. GTZAN Dataset (Default)
- **Description**: 1000 audio tracks (each 30 seconds long) distributed evenly across 10 genres: `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, and `rock`.
- **Download Link**: Download from [Kaggle - GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) or the official resource.
- **Local Layout**: Place the raw audio files in the following structure:
  ```
  data/genres_original/
  ├── blues/
  ├── classical/
  ...
  └── rock/
  ```

### 2. FMA (Free Music Archive) Dataset
- **Description**: A large-scale dataset for music analysis. We support the `fma_small` subset containing 8,000 tracks (30 seconds each) in 8 genres.
- **Download Link**: Visit the [FMA GitHub Repository](https://github.com/mdeff/fma) for links to download metadata and `fma_small` audio files.

---

## ⚙️ Dependencies & Installation

All dependencies are defined in the [environment.yml](file:///c:/GitHub/deep-learning-project-2026-ai_nndl_group_16/environment.yml) file.

### Installation Steps

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd deep-learning-project-2026-ai_nndl_group_16
   ```

2. **Create the Anaconda environment**:
   ```bash
   conda env create --file environment.yml
   conda activate dl-example
   ```

3. **Verify CUDA GPU availability** (highly recommended for training):
   ```bash
   python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
   ```

---

## 🚀 Reproduction Guide

Follow these steps to reproduce the preprocessing, training, and evaluation pipelines.

### Step 1: Preprocessing Raw Audio to Spectrograms
The raw audio tracks must be transformed into 128-band log-mel spectrogram segments. Each 30-second track is divided into **10 segments of 3 seconds each** to increase dataset diversity.

**For GTZAN:**
```bash
python preprocess_gtzan.py --source_dir "./data" --output_dir "./data/gtzan_mel" --n_mels 128 --n_segments 10
```
This generates:
- `fma_mel_training.npz` (6,990 training segments)
- `fma_mel_validation.npz` (1,500 validation segments)
- `fma_mel_test.npz` (1,500 test segments)
*(Note: NPZ files use the `fma_` prefix internally to maintain pipeline compatibility)*

**For FMA (Optional):**
```bash
python preprocess_fma.py --metadata_dir "./data/fma_metadata" --audio_dir "./data/fma_small" --output_dir "./data/fma_mel"
```

---

### Step 2: Training the Models

You can train either the baseline or the improved model. The orchestrator automatic handles training, validation, checkpoint saving, and test-set evaluation.

**Train the Improved CNN with SE Attention (Default):**
```bash
python main_new.py --data_dir ./data/gtzan_mel --architecture ImprovedCNN --epochs 100 --batch_size 32
```

**Train the Baseline CNN:**
```bash
python main_new.py --data_dir ./data/gtzan_mel --architecture SingleCNN --epochs 100 --batch_size 32
```

**Train without Weights & Biases (Offline mode):**
```bash
python main_new.py --data_dir ./data/gtzan_mel --no_wandb
```

---

### Step 3: Run Test-Only Evaluation from a Checkpoint
If you have a trained model checkpoint, you can run the evaluation without retraining:
```bash
python main_new.py --data_dir ./data/gtzan_mel --test_only --checkpoint ./best_model.pth
```

---

## 🏗️ Methodology & Architectures

We explore two architectures and several advanced training schemes:

### 1. Baseline Architecture (`SingleCNN`)
- **Origin**: Translated to PyTorch from the popular 4-block Keras notebook implementation.
- **Structure**: 
  - Block 1: `Conv2D(64, 3x3)` + `MaxPool(3x3, stride=2)` + `BatchNorm`
  - Block 2: `Conv2D(32, 3x3)` + `MaxPool(3x3, stride=2)` + `BatchNorm`
  - Block 3: `Conv2D(32, 2x2)` + `MaxPool(2x2, stride=2)` + `BatchNorm`
  - Block 4: `Conv2D(16, 1x1)` + `MaxPool(1x1, stride=2)` + `BatchNorm`
  - Classifier: `Flatten` + `Dense(64)` + `Dropout(0.3)` + `Dense(num_classes)`
- **Limitation**: High capacity early, but bottlenecks at later blocks. Suffers from severe overfitting (95% training accuracy vs. 72% validation accuracy).

### 2. Advanced Architecture (`ImprovedCNN` with SE Attention)
To solve the overfitting and representational limitations of the baseline, the `ImprovedCNN` implements:
- **Pre-Activation Conv Blocks**: Convolution layers with growing channel size (`32 → 64 → 128 → 128`) to capture deeper semantic features.
- **Squeeze-and-Excitation (SE) Channel Attention**: Placed in deeper blocks (3 and 4) where genre-specific attributes (timbre, frequency peaks) emerge. The SE block pools spatial dimensions to learn per-channel scaling factors, boosting genre-discriminating bands.
- **Spatial Dropout (`Dropout2d`)**: Regularizes entire 2D feature maps instead of individual neurons, making it highly effective for spectrograms.
- **Global Average Pooling**: Replaces the expensive `Flatten` layer before the classifier. This reduces parameters from ~1M to **452,394** and acts as structural regularization.
- **Optimizer & Scheduler**: AdamW optimizer coupled with a Cosine Annealing scheduler (with warm-up epochs) and Early Stopping.
- **Balanced Class Weighting**: Soft class weights with mild boosting (1.15x) for confusing genres (Rock, Pop, Country, Disco).

---

## 📈 Results & Comparative Analysis

We tracked multiple configurations during our experiments. Below is the comparative analysis on the GTZAN test dataset.

### Overall Performance Comparison

| Run Name | Model Architecture | Key Training Recipe Changes | Test Acc (Segment-Level) | Test Acc (Track-Level Soft Vote) | Test Acc (Track-Level Hard Vote) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `super-vortex-12` | ImprovedCNN | Focal Loss + Over-regularization | 73.40% | - | - |
| *Intermediate run* | ImprovedCNN | Cross-Entropy Loss + Softer Regularization | 82.87% | - | - |
| `hardy-flower-13` | ImprovedCNN | Mixup (alpha=0.4) + Heavy Class Weight Boost (1.4x) | 80.80% | - | - |
| **`dainty-spaceship-14`** | **ImprovedCNN + SE** | **SE Attention + No Mixup + Mild Class Boost (1.15x)** | **83.07%** | **86.67%** | **87.33%** |

---

### Detailed Evaluation of the Final Run (`dainty-spaceship-14`)

By aggregating the segment classifications per track, we see a dramatic improvement from **83.07% (Segment-level)** to **87.33% (Track-level Hard Vote)**.

#### 1. Segment-Level Report (1500 Segments)
**Accuracy**: 83.07%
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

#### 2. Track-Level Hard Vote Report (150 Songs)
**Accuracy**: 87.33%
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

## 🔍 Critical Appraisal & Discussion

### What Worked Well
1. **Track-Level Voting**: Splitting tracks into 3-second segments simplifies CNN feature extraction, but leads to high segment-level confusion (due to silent intros, guitar solos, or non-representative passages). Grouping these back to the track level via voting acts as a temporal filter and boosted the score by **+4.26%** (83.07% → 87.33%).
2. **Squeeze-and-Excitation (SE) Attention**: Added minimal parameter overhead (~500 weights) but improved the model's capacity to discriminate rock, country, and pop timbres by adaptively emphasizing active frequency channels.
3. **Transition from Flatten to Global Average Pooling (GAP)**: Significantly reduced the number of trainable weights (keeping it under 500k), which halted the heavy overfitting seen in the baseline.
4. **Cosine Learning Rate Scheduling**: Gradually annealing the learning rate with early warmup allowed the model to escape bad local minima during early epochs.

### What Did Not Work / Limitations
1. **Mixup Regularization**: Blending spectrograms with a high interpolation parameter (e.g., $\alpha = 0.4$) degraded classification scores. Mixup blended acoustic features between classes, making boundary genres (like Rock and Pop) even more ambiguous.
2. **Heavy Class Weight Boost (1.4x)**: Applying an aggressive class boost to confusing genres skewed the prediction distribution, leading to precision loss in non-boosted classes. Reducing this boost to 1.15x yielded the best results.
3. **Rock vs. Pop Timbral Overlap**: Rock remains the most difficult class (lowest F1-score). In 3-second segments, rock is frequently misclassified as pop or country due to shared instrumentation (guitars, drums).

### Future Directions
- **Pretrained Audio Representations**: Using self-supervised pretrained models (such as Audio Spectrogram Transformer (AST) or CLAP) as feature extractors.
- **Temporal Ensembling**: Utilizing a Temporal Convolutional Network (TCN) or a lightweight Transformer encoder over the 10 segment vectors instead of uniform majority voting.

---

## 👥 Contributors & Academic Context

**Group 16 - Deep Learning Project**
- **David Trueba Periago** – [1745494@uab.cat](mailto:1745494@uab.cat)
- **Dario Cano Torres** – [1745455@uab.cat](mailto:1745455@uab.cat)
- **Noel Montoya Xandri** – [1748029@uab.cat](mailto:1748029@uab.cat)

**Course**: Neural Networks and Deep Learning  
**Degree**: BSc in Artificial Intelligence  
**Institution**: Universitat Autònoma de Barcelona (UAB), 2025/2026
