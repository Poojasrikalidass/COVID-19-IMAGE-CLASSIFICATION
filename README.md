# COVID-19-IMAGE-CLASSIFICATION

Binary image classification pipeline that distinguishes **COVID-19** from **Normal** chest X-rays using two custom Convolutional Neural Network (CNN) architectures implemented in TensorFlow/Keras, with a comparative analysis on generalization and overfitting.

<p align="center">
  <img src="https://www.news-medical.net/image-handler/picture/2021/2/shutterstock_1707538084.jpg" width="480"/>
</p>

## Overview


+  **Task**  Binary image classification |
+  **Input**  128×128×3 RGB chest X-ray images |
+  **Output**  `sigmoid` probability → threshold 0.5 → {Normal (0), Covid (1)} |
+  **Framework**  TensorFlow 2.x / Keras (Sequential API) |
+ **Best model**  2-Conv-block CNN, Adam (lr=1e-4), 97.37% test accuracy, 94.12% COVID recall |
+ **Seed**  `SEED = 42` fixed for NumPy and TensorFlow for reproducibility |

## Problem Statement

**Business context:** RT-PCR is the diagnostic gold standard but is slow and resource-intensive, creating bottlenecks during surges, particularly in low-resource settings. The goal is a CNN-based screening aid over chest radiographs to provide near-real-time triage signal, reducing dependency on lab-based testing and supporting faster clinical resource allocation.

**Note:** This is a screening/triage-support concept, not a replacement for confirmatory diagnostic testing (see [Disclaimer](#disclaimer)).

## Dataset

| File | Description |
| `CovidImages.npy` | NumPy array of shape `(251, 128, 128, 3)` — 251 RGB images |
| `CovidLabels.csv` | Single-column label file, values `Covid` / `Normal` |

Dataset is **not bundled** in this repo. Expected local path pattern (edit in notebook, originally referenced Google Drive via Colab):
```
/content/drive/MyDrive/GenAIDataset/CovidImages.npy
/content/drive/MyDrive/GenAIDataset/CovidLabels.csv
```

**Class balance:** verified via `sns.countplot` on the label column before training — check this before assuming accuracy alone is a reliable metric on this dataset size (n=251).

## Pipeline

### 1. Preprocessing
```python
labels['Label'] = labels['Label'].map({'Covid': 1, 'Normal': 0})

# Stratified 70:15:15 split (train / val / test)
X_train, X_temp, y_train, y_temp = train_test_split(
    images, labels['Label'], test_size=0.3, random_state=42, stratify=labels['Label'])
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Min-max scaling to [0, 1]
X_train_normalized = X_train / 255.0
X_val_normalized   = X_val / 255.0
X_test_normalized  = X_test / 255.0
```
Stratification on both splits preserves class ratio across train/val/test given the small sample size (n=251 → ~176/38/38 split).

### 2. Model Architectures

**CNN Model 1 — higher capacity (baseline)**
```
Input(128,128,3)
→ Conv2D(32,3x3,relu,same) → MaxPool(2x2)
→ Conv2D(64,3x3,relu,same) → MaxPool(2x2)
→ Conv2D(128,3x3,relu,same) → MaxPool(2x2)
→ Flatten
→ Dense(128, relu)
→ Dense(1, sigmoid)
```
- Optimizer: `Adam()` (default lr)
- Loss: `binary_crossentropy`
- Training: 10 epochs, batch size 8

**CNN Model 2 — reduced capacity (final)**
```
Input(128,128,3)
→ Conv2D(32,3x3,relu,same) → MaxPool(2x2)
→ Conv2D(64,3x3,relu,same) → MaxPool(2x2)
→ Flatten
→ Dense(128, relu)
→ Dense(64, relu)
→ Dense(1, sigmoid)
```
- Optimizer: `Adam(learning_rate=0.0001)`
- Loss: `binary_crossentropy`
- Training: 10 epochs, batch size 8

Design rationale: Model 1 (3 conv blocks) reached 100% train accuracy/recall — a strong overfitting signal given the limited dataset size. Model 2 trades one conv block for an extra dense layer and drops the learning rate by an order of magnitude, trading training-set fit for validation/test generalization.

### 3. Evaluation Protocol
- Metrics tracked: **accuracy** (overall correctness) and **recall on the COVID class** (`class '1'`), since false negatives are the costlier error class in a diagnostic screening context.
- `classification_report(..., output_dict=True)` from scikit-learn used to extract per-class recall.
- Results logged into a `pandas.DataFrame` (`evaluation_result`) across both models for side-by-side comparison.
- Final model evaluated once, at the end, on the held-out **test set** (no test-set leakage into model selection — selection was based on train/val only).

## Results

| Model | Architecture | Train Acc | Val Acc | Train Recall (COVID) | Val Recall (COVID) |
|---|---|---|---|---|---|
| CNN Model 1 | 3× Conv/Pool, 1 Dense(128), Adam (default lr) | 100% | 97.37% | 100% | 100% |
| **CNN Model 2 (final)** | 2× Conv/Pool, Dense(128)→Dense(64), Adam (lr=1e-4) | 96% | 97.37% | — | 94.1% |

**Held-out test set (CNN Model 2):**
- Test Accuracy: **97.37%**
- Test Recall (COVID): **94.12%**

**Interpretation:** Model 1's perfect train accuracy/recall combined with a validation gap is a textbook overfitting signature for a high-capacity network on n≈176 training images. Model 2 sacrifices a few points of raw training accuracy for a materially better bias-variance tradeoff and was selected as the production candidate.

## Caveats & Limitations (read before reuse)

- **Sample size (n=251)** is very small for CNN training from scratch — validation/test metrics on ~38 samples each have wide confidence intervals; a single misclassification shifts recall by ~2.6 pp. Treat the point estimates above as indicative, not statistically robust.
- **No data augmentation** was applied — a natural next step to improve robustness given dataset size.
- **No transfer learning / pretrained backbone** (e.g., ResNet, DenseNet, EfficientNet) was used; classification from scratch on 128×128 RGB with ~176 training images is capacity-constrained.
- **No k-fold cross-validation** — single stratified split; results may vary across seeds/splits.
- **Non-determinism:** despite fixed seeds, exact metrics can vary run-to-run due to GPU-level non-deterministic ops, per the notebook's own reproducibility note.
- **Source/label provenance** of the underlying X-ray dataset should be verified before any downstream use — dataset shortcut learning (e.g., models keying off scanner/source artifacts rather than pathology) is a well-documented failure mode in COVID chest-X-ray classifiers in the literature.

## Suggested Improvements

- Add data augmentation (rotation, flip, zoom, brightness jitter) to mitigate overfitting risk at this sample size.
- Benchmark against a transfer-learning baseline (e.g., frozen ImageNet-pretrained CNN + fine-tuned classification head).
- Use k-fold cross-validation given the small dataset to obtain more stable performance estimates and confidence intervals.
- Add early stopping / learning-rate scheduling driven by validation loss rather than a fixed epoch count.
- Add Grad-CAM or similar saliency visualization to sanity-check that the model attends to lung fields rather than scan borders/artifacts.

## Tech Stack

`Python` · `NumPy` · `Pandas` · `Matplotlib` / `Seaborn` · `TensorFlow` / `Keras` · `scikit-learn` (`train_test_split`, `classification_report`)

## Repository Structure

```
.
├── PRES_COVID_19.ipynb   # EDA, preprocessing, CNN model 1 & 2, evaluation, inference
└── README.md
```

## Setup

```bash
pip install numpy pandas matplotlib seaborn tensorflow scikit-learn opencv-python
```

1. Clone the repo.
2. Place `CovidImages.npy` and `CovidLabels.csv` locally and update the load paths in the notebook (the original notebook assumes a Google Colab + Google Drive environment via `google.colab.drive.mount`).
3. Run cells sequentially — the notebook is structured EDA → preprocessing → Model 1 → Model 2 → comparison → test evaluation → single-sample inference.
