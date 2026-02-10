<div align="center">

# 🧠 CIFAR-10 Image Classification with Deep Learning

### Transfer Learning (ResNet50) vs. Custom CNN — A Comparative Study

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-API-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=google-colab&logoColor=white)](https://colab.research.google.com)

<br>

*A deep learning project that classifies CIFAR-10 images using two distinct architectures — achieving **95.89% accuracy** with fine-tuned ResNet50 and **88.24% accuracy** with a custom CNN built from scratch.*

---

</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Model Architectures](#-model-architectures)
- [Results](#-results)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Methodology](#-methodology)
- [Technologies](#-technologies)
- [License](#-license)

---

## 🔍 Overview

This project tackles the **CIFAR-10 image classification** benchmark using two fundamentally different deep learning strategies:

| Approach | Description | Test Accuracy |
|----------|-------------|:---:|
| **ResNet50 Transfer Learning** | Pre-trained ImageNet weights fine-tuned on CIFAR-10 | **95.89%** |
| **Custom CNN** | 6-layer CNN designed and trained from scratch | **88.24%** |

The goal is to demonstrate how **transfer learning** can dramatically outperform training from scratch, especially on small-image datasets, while also showcasing the fundamentals of building effective CNN architectures.

---

## 📊 Dataset

The [**CIFAR-10**](https://www.cs.toronto.edu/~kriz/cifar.html) dataset consists of **60,000** 32×32 color images across **10 classes**:

| Class | Examples |
|-------|----------|
| ✈️ Airplane | 6,000 |
| 🚗 Automobile | 6,000 |
| 🐦 Bird | 6,000 |
| 🐱 Cat | 6,000 |
| 🦌 Deer | 6,000 |
| 🐕 Dog | 6,000 |
| 🐸 Frog | 6,000 |
| 🐴 Horse | 6,000 |
| 🚢 Ship | 6,000 |
| 🚛 Truck | 6,000 |

- **Training set:** 50,000 images
- **Test set:** 10,000 images
- **Image resolution:** 32×32×3 (RGB)

---

## 🏗️ Model Architectures

### 1. ResNet50 Transfer Learning

Leverages a pre-trained **ResNet50** backbone (ImageNet weights) with custom classification head:

```
Input (224×224×3)
    │
    ▼
┌─────────────┐
│  ResNet50   │  ← Pre-trained on ImageNet (23.6M params, frozen initially)
│  (backbone) │
└──────┬──────┘
       │
       ▼
  GlobalAveragePooling2D
       │
       ▼
  Dense(256, ReLU)
       │
       ▼
  Dropout(0.5)
       │
       ▼
  Dense(10, Softmax)  → Output
```

**Training Strategy:**
1. **Phase 1** — Train only the classification head (base frozen) with `lr=0.0005`
2. **Phase 2** — Unfreeze entire network, fine-tune end-to-end with `lr=1e-5`

| Parameter | Value |
|-----------|-------|
| Total Parameters | 24,114,826 (92 MB) |
| Trainable (Phase 1) | 527,114 (2 MB) |
| Optimizer | Adam |
| Input Resize | 32×32 → 224×224 |

---

### 2. Custom CNN

A **6-layer convolutional** architecture built from scratch with batch normalization and progressive dropout:

```
Input (32×32×3)
    │
    ▼
┌──────────────────────────┐
│ Conv2D(64) → BN → ReLU  │
│ Conv2D(64) → BN → ReLU  │  Block 1
│ MaxPool(2×2)             │
│ Dropout(0.3)             │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ Conv2D(128) → BN → ReLU │
│ Conv2D(128) → BN → ReLU │  Block 2
│ MaxPool(2×2)             │
│ Dropout(0.4)             │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ Conv2D(256) → BN → ReLU │
│ Conv2D(256) → BN → ReLU │  Block 3
│ MaxPool(2×2)             │
│ Dropout(0.4)             │
└──────────┬───────────────┘
           │
           ▼
  Flatten → Dense(512) → Dropout(0.5) → Dense(10, Softmax)
```

| Parameter | Value |
|-----------|-------|
| Total Parameters | 3,251,786 (12.4 MB) |
| Trainable Parameters | 3,249,994 |
| Optimizer | Adam (lr=0.0005) |
| Native Input | 32×32×3 |

---

## 📈 Results

### Performance Comparison

| Metric | ResNet50 (Transfer) | Custom CNN |
|--------|:---:|:---:|
| **Best Val Accuracy** | **95.89%** | **88.24%** |
| **Best Val Loss** | **0.1279** | **0.3703** |
| **Total Parameters** | 24.1M | 3.25M |
| **Model Size** | 92 MB | 12.4 MB |
| **Training Epochs** | 10 + 30 | 38 |
| **Hardware** | GPU (T4) | GPU (T4) |

### Key Observations

- 🏆 **ResNet50** achieves **7.65% higher accuracy** thanks to pre-learned low-level features from ImageNet
- 📦 **Custom CNN** is **7.4× smaller** in model size — ideal for edge deployment
- ⏱️ ResNet50 requires image upscaling (32→224), increasing memory and training time per step
- 📉 Both models benefit from **data augmentation** (rotation, shift, flip, zoom) and **learning rate scheduling**

---

## 🚀 Getting Started

### Prerequisites

- **Python** 3.10+
- **GPU** recommended (Google Colab T4 or equivalent)

### Option 1: Google Colab (Recommended)

1. Upload `DL_CIFAR10.ipynb` to [Google Colab](https://colab.research.google.com)
2. Go to **Runtime → Change runtime type → GPU (T4)**
3. Run all cells sequentially

### Option 2: Local Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/Deep-Learning-CIFAR10.git
cd Deep-Learning-CIFAR10

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook DL_CIFAR10.ipynb
```

---

## 📁 Project Structure

```
Deep-Learning-CIFAR10/
│
├── DL_CIFAR10.ipynb      # Main notebook — training, evaluation, and analysis
├── requirements.txt      # Python dependencies
├── LICENSE               # MIT License
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

---

## 🔬 Methodology

### Data Preprocessing
- **Normalization:** pixel values scaled to [0, 1]
- **One-hot encoding:** labels converted to categorical vectors

### Data Augmentation
```python
ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
```

### Training Callbacks
- **EarlyStopping** — monitors `val_accuracy`, patience=10, restores best weights
- **ReduceLROnPlateau** — halves learning rate if `val_loss` plateaus for 3 epochs

### Transfer Learning Pipeline

```mermaid
graph LR
    A[CIFAR-10 32×32] --> B[Resize to 224×224]
    B --> C[Augmentation]
    C --> D[ResNet50 Frozen]
    D --> E[Train Head Only]
    E --> F[Unfreeze All]
    F --> G[Fine-tune End-to-End]
    G --> H[95.89% Accuracy]
```

---

## 🛠️ Technologies

| Technology | Purpose |
|------------|---------|
| **TensorFlow 2.18** | Deep learning framework |
| **Keras** | High-level neural network API |
| **ResNet50** | Pre-trained backbone (ImageNet) |
| **NumPy** | Numerical computing |
| **Google Colab** | Cloud GPU training environment |

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**⭐ If you found this project useful, please consider giving it a star!**

</div>
