# ImprovedCNN Architecture and Performance Report

This report explains the architectural changes implemented in the **ImprovedCNN** model, how it handles music feature extraction, and a deep-dive analysis of its performance on the GTZAN 10-genre dataset compared to the baseline **SingleCNN**.

---

## 🧠 Part 1: How the Model Acts (Architectural Design)

The `ImprovedCNN` was redesigned to solve the structural bottlenecks and high overfitting rates observed in the initial baseline architecture. It acts on the 2D log-mel spectrogram representations using several key structural concepts:

### 1. Pre-Activation Style Batch Normalization (BN)
* **How it acts:** In each conv block, we use a standard sequence: `Conv2D` → `BatchNorm2d` → `ReLU`. By standardizing these units, BatchNorm ensures that the inputs to every ReLU layer have a stable distribution (mean $\approx 0$, variance $\approx 1$).
* **Why it helps:** This prevents internal covariate shift and mitigates exploding/vanishing gradients, allowing the network to converge smoothly at a higher starting learning rate ($3 \times 10^{-4}$ vs $1 \times 10^{-4}$).

### 2. Expanding Representation Capacity (Channel Growth)
* **The original problem:** The baseline model decreased channels as it went deeper ($64 \rightarrow 32 \rightarrow 32 \rightarrow 16$). This created an information bottleneck where deep layers lacked the capacity to represent complex global combinations.
* **How it acts:** The `ImprovedCNN` uses expanding channels ($32 \rightarrow 64 \rightarrow 128 \rightarrow 128$). Shallow layers extract low-level local patterns (e.g., transients, harmonic edges) using few channels, while deeper layers use up to 128 channels to combine these into rich, high-level musical concepts.

### 3. Spatial Regularization via 2D Dropout (`Dropout2d`)
* **How it acts:** Standard dropout randomly zeroes individual pixels/elements in a feature map. However, because neighboring pixels in spectrograms are highly correlated, standard dropout is easily bypassed by the network. `Dropout2d` (Spatial Dropout) zeroes out *entire feature channels* during training.
* **Why it helps:** It forces the network to learn redundant representations and prevents it from over-relying on a single conv filter or a specific frequency channel to classify the genre.

### 4. Global Average Pooling (GAP)
* **The original problem:** Flattening the final convolutional feature maps produces large vectors (e.g., $1024$ nodes) going into the fully-connected layers, leading to massive parameter counts and severe overfitting.
* **How it acts:** We replace the traditional `Flatten` layer with an `AdaptiveAvgPool2d(1)`. This takes each $8 \times 8$ feature map from the final conv block and averages it down to a single value, outputting a highly compressed vector of shape $(Batch, 128)$.
* **Why it helps:** It acts as an incredibly strong structural regularizer, reduces the classification head parameter count, and makes the model robust to temporal shifting in the audio.

---

## 📊 Part 2: Performance Evaluation

The baseline `SingleCNN` model reached a plateau quickly and overfit heavily. Below is a comparison of the training outcomes:

### 1. Key Metric Comparison

| Metric | Baseline (`SingleCNN`) | Improved Version (`ImprovedCNN`) | Change / Improvement |
| :--- | :---: | :---: | :---: |
| **Parameters** | ~113,000 | **444,202** | *Increased capacity (+330K)* |
| **Best Val Accuracy** | 74.53% | **79.27%** | **+4.74%** |
| **Final Test Accuracy** | 73.27% | **77.20%** | **+3.93%** |
| **Final Train Accuracy** | 95.26% | **84.32%** | *Overfitting Gap reduced by **16.8%*** |
| **Final Val Loss** | 1.1228 | **0.7792** | **-0.3436** (Much lower error) |

---

### 2. Convergence Behavior & Learning Rate Scheduling

```mermaid
graph TD
    A[Start training: LR = 3e-4] --> B(Epochs 1-45: Constant LR)
    B --> C{Val Loss Stalls?}
    C -- Yes (Epoch 46) --> D[Halve LR to 1.5e-4]
    D --> E(Fine-tune Weights)
    E --> F{Val Loss Stalls again?}
    F -- Yes (Epoch 53) --> G[Halve LR to 7.5e-5]
    G --> H[Val Acc peaks at 79.27%]
    H --> I[Restore best checkpoint weights]
```

* **Overfitting Prevention:** Unlike the baseline where validation loss began escalating dramatically after Epoch 10, the validation loss for the `ImprovedCNN` decreased steadily, settling at **0.7792** instead of the baseline's **1.1228**.
* **Late-Stage Convergence:** Around epoch 46, the `ReduceLROnPlateau` scheduler kicked in, halving the learning rate to `1.5e-04`. This instantly stabilized training, allowing the model to make micro-adjustments and climb to its peak validation accuracy of **79.27%** at epoch 53.

---

### 3. Genre-Specific Analysis (F1-Scores)

The precision, recall, and F1-score patterns show exactly how the network behaves across different musical styles:

```
Excellent (F1 > 0.85)     : Classical (0.94), Blues (0.86)
Strong (F1 = 0.75 - 0.85) : Country (0.82), Jazz (0.83), Metal (0.80)
Moderate (F1 = 0.65 - 0.75): Disco (0.71), Hiphop (0.77), Reggae (0.76)
Weak (F1 < 0.65)          : Rock (0.50), Pop (0.67)
```

#### Notable Successes:
* **Classical (F1: 0.94, Recall: 99%):** Classical is almost perfectly classified (148 out of 150 correct). Its lack of percussion, dynamic acoustic instrumentation, and unique harmonic structures make it visually distinct on mel-spectrograms.
* **Blues (F1: 0.86, Recall: 92%):** A massive improvement from the baseline. The model successfully captures the repetitive, low-tempo shuffle and chord structures unique to blues.

#### Remaining Confusions (The "Rock" Problem):
* **Rock (F1: 0.50, Recall: 41%):** Rock is heavily misclassified into **Metal (27 samples)** and **Pop (35 samples)**. This is a classic music information retrieval (MIR) problem:
  * Up-tempo rock with heavy distortion is misclassified as **Metal**.
  * Soft rock or stadium rock with clean vocals and bright mix levels is misclassified as **Pop**.
* **Disco vs. Hiphop / Pop:** Hiphop (139/150 correct) and Disco (97/150 correct) share some confusion (20 samples). This occurs because both rely heavily on 4-on-the-floor kick patterns and synthesized bass lines in the 90–120 BPM range.

---

## 🔮 Recommendations for Further Improvement
If you want to push this model past **82%+ test accuracy**:
1. **Focus on Rock/Pop separation:** Add features like Zero Crossing Rate (ZCR) or Spectral Centroid as auxiliary inputs to the Dense layers to help separate distorted guitars (Rock/Metal) from clean synthesizers (Pop/Disco).
2. **Mixup / CutMix:** Implement Mixup during training (blending two spectrograms and their labels) to soften decision boundaries and improve generalization on the weak classes.
