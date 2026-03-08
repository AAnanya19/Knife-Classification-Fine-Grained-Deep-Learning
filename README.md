# Fine-Grained Knife Classification

A deep learning pipeline for fine-grained knife classification across **543 categories** using **25,250 training images**. The project benchmarks CNN and Vision Transformer architectures, conducts systematic hyperparameter ablation, and evaluates the impact of data augmentation strategies, achieving a best test **mAP of 0.702** with ConvNeXt-Tiny.

---

## Results

### Architecture Comparison

| Model | Test mAP | Validation Loss Trend | Notes |
|---|---|---|---|
| EfficientNet-B0 (baseline) | 0.449 | Slow decrease | Underfitting; limited capacity |
| Swin-Tiny (Vision Transformer) | 0.586 | Fluctuating | Data-sensitive; less stable |
| **ConvNeXt-Tiny** | **0.702** | Smooth convergence | Best fit; strongest generalisation |

> ConvNeXt-Tiny achieves a **56% improvement** over the EfficientNet-B0 baseline.

### Augmentation Study

| Configuration | Test mAP | Notes |
|---|---|---|
| Baseline (colour jitter) | 0.702 | Stable training |
| + RandAugment | 0.627 | Obscures fine-grained features |
| + Horizontal Flip | 0.702 | Maintains performance; adds diversity |
| + RandAugment + Horizontal Flip | 0.621 | Combined distortions hurt generalisation |

### Learning Rate Ablation

| Learning Rate | Test mAP | Behaviour |
|---|---|---|
| 0.00001 | 0.664 | Underfitting; slow convergence |
| 0.00003 | 0.686 | Moderate; slightly slow |
| **0.00005 (default)** | **0.702** | Best balance; smooth convergence |
| 0.00007 | 0.642 | Unstable; overfitting signs |

### Batch Size Ablation

| Batch Size | Test mAP | Behaviour |
|---|---|---|
| 16 | 0.518 | Severe underfitting; noisy gradients |
| **32 (default)** | **0.702** | Best generalisation |
| 64 | 0.650 | Mild underfitting |
| 128 | 0.645 | Coarse gradients; underfitting |

---

## Features

- **Architecture Benchmarking:** EfficientNet-B0, ConvNeXt-Tiny, Swin-Tiny Vision Transformer
- **Augmentation Experiments:** Colour jitter, RandAugment, Horizontal Flip, and combinations
- **Hyperparameter Ablation:** Systematic search across learning rates and batch sizes
- **Evaluation:** mAP, per-epoch validation loss and mAP curves, training/validation comparison plots
- **Compute:** Google Colab with GPU acceleration

---

## Project Structure

```
CSWK_2025-26/
├── args.py                        # Argument parser
├── data.py                        # Dataset and dataloader setup
├── Plot.py                        # Plotting utilities
├── Training.py                    # General training script
├── Testing.py                     # General testing script
├── Train_ConvNeXtTiny.py          # ConvNeXt-Tiny training
├── Train_SwinTiny.py              # Swin-Tiny training
├── trainresnet50.py               # ResNet-50 training
├── test_convnexttiny.py           # ConvNeXt-Tiny evaluation
├── test_swintiny.py               # Swin-Tiny evaluation
├── test_resnet50.py               # ResNet-50 evaluation
├── train.sh                       # Training shell script
├── test.sh                        # Testing shell script
├── train_swintiny.sh              # Swin-Tiny shell script
├── test_convnexttiny.sh           # ConvNeXt-Tiny shell script
├── test_swintiny.sh               # Swin-Tiny shell script
├── test_resnet50.sh               # ResNet-50 shell script
├── dataset/
│   ├── classes.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── EEEM066_KnifeHunter/           # Dataset images
│   ├── Train/
│   ├── Validation/
│   └── Test/
├── logs/                          # Training log files
│   ├── log_train_...-29-39.txt
│   ├── log_train_...-44-53.txt
│   └── log_train_...-27-36.txt
├── src/
│   ├── lr_schedulers.py
│   ├── optimizers.py
│   └── transforms.py
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Prepare the Dataset

Place the `EEEM066_KnifeHunter` dataset folder in the project root with the following structure:

```
EEEM066_KnifeHunter/
├── Train/
├── Validation/
└── Test/
```

Ensure the CSV files (`train.csv`, `validation.csv`, `test.csv`, `classes.csv`) are present in the `dataset/` folder.

### 3. Train a Model

```bash
# Train ConvNeXt-Tiny (best performing model)
python Train_ConvNeXtTiny.py

# Or use the shell script
bash train.sh

# Train Swin-Tiny
python Train_SwinTiny.py
bash train_swintiny.sh

# Train ResNet-50
python trainresnet50.py
```

### 4. Test a Model

```bash
# Test ConvNeXt-Tiny
python test_convnexttiny.py
bash test_convnexttiny.sh

# Test Swin-Tiny
python test_swintiny.py
bash test_swintiny.sh

# Test ResNet-50
python test_resnet50.py
bash test_resnet50.sh
```

### 5. Plot Results

```bash
python Plot.py
```

---

## Methodology

### Why ConvNeXt-Tiny?

ConvNeXt-Tiny combines a ResNet-style hierarchical structure with transformer-inspired design choices (depthwise convolutions, inverted bottlenecks, GELU activations). This gives it strong inductive bias for image data while scaling efficiently and outperforming the data-hungry Swin Transformer on this mid-sized dataset.

### Why Horizontal Flip but not RandAugment?

Knife classification is a fine-grained task with subtle cues like blade curvature, edge texture, and handle shape are discriminative. RandAugment's aggressive transformations (rotations, shears, colour shifts) distort these cues and reduce class separability across 543 categories. Horizontal flip adds viewpoint diversity without altering the key discriminative details.

### Evaluation Metric

All results are reported using **mean Average Precision (mAP)** on the held-out test set (469 images), consistent with standard fine-grained retrieval and classification benchmarks.

---

## Tech Stack

- **Language:** Python 3.8+
- **Framework:** PyTorch
- **Models:** ConvNeXt-Tiny, EfficientNet-B0, Swin-Tiny (via `torchvision` and `timm`)
- **Compute:** Google Colab (GPU)
- **Evaluation:** mAP, validation loss/mAP curves

---
