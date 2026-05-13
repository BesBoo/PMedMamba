# PVMedMambaCNN — Parallel Vision MedMamba with CNN and Gating

<p align="center">
  <b>A Hybrid Three-Way Architecture for Medical Image Classification</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/AUC-0.99+-brightgreen.svg" alt="AUC">
</p>

---

## 📖 Overview

**PVMedMambaCNN** is a novel hybrid deep learning architecture that integrates three complementary feature extraction mechanisms for medical image classification, particularly chest X-ray classification (COVID-19, Normal, Pneumonia).

The model combines:
1. **Multi-scale Convolution Branch** — Local feature extraction with multiple receptive fields (inspired by MedMamba)
2. **Parallel SSM with Aggregation (PSSM-A)** — Long-range dependency modeling via parallel State Space Models with cross-segment attention aggregation
3. **Gated CNN Branch** — Information flow control using gating mechanisms (inspired by MambaOut)

These three branches operate in parallel on different channel subsets and are fused through channel shuffle, enabling the model to simultaneously capture local patterns, global dependencies, and controlled information flow.

---

## 🏗️ Architecture

```
Input Image (224×224×3)
        │
   PatchEmbed2D (patch=4×4)
        │
   ┌────┴────┐
   │  Stage 1 │ — dims=96,  blocks=2, segments=4
   │  Stage 2 │ — dims=192, blocks=2, segments=8
   │  Stage 3 │ — dims=384, blocks=4, segments=16
   │  Stage 4 │ — dims=768, blocks=2, segments=16
   └────┬────┘
        │
  Global Avg Pool → Classification Head
```

### HybridBlock (Three-Way Parallel Processing)

```
Input (B, H, W, C)
    ├── Conv Branch (C/4)     — Multi-scale Conv [3×3, 3×3, 1×1]
    ├── PSSM-A Branch (C/2)   — Overlapping Segments → SSM → Cross-Attention Aggregation
    └── Gated CNN Branch (C/4) — DWConv → Spatial Gate → Channel Mix → FFN (all with SiLU gating)
    │
    └── Concatenate → Channel Shuffle → Residual Connection → Output
```

### Key Modules

| Module | Description |
|--------|-------------|
| **MultiScaleSegmentSSM** | SSM unit with parallel 3×3, 5×5, 7×7 depthwise convolutions and adaptive scale attention |
| **CrossSegmentAttentionAggregation** | Multi-head cross-attention for segment fusion with sinusoidal position encoding |
| **EnhancedGatedCNNBlock** | Depthwise conv + spatial gating + gated channel mixing + gated FFN with layer scaling |
| **ResidualFeatureFusion** | ECA-based branch weighting with learnable importance and residual refinement |
| **EnhancedPSSM-A** | Full PSSM-A pipeline: projection → DWConv → overlapping segmentation → parallel SSM → attention aggregation |

---

## 📊 Results

### Performance on Chest X-ray Dataset (COVID-19 / Normal / Pneumonia)

| Metric | Value |
|--------|-------|
| **AUC (macro)** | **> 0.99** |
| **Accuracy** | > 95% |
| **F1-score (macro)** | > 95% |
| **Parameters** | ~53M (Tiny variant) |

### Architecture Variants

| Variant | Dims | Depths | Params |
|---------|------|--------|--------|
| **Tiny** | [96, 192, 384, 768] | [2, 2, 4, 2] | ~53M |
| **Small** | [96, 192, 384, 768] | [2, 2, 12, 2] | ~80M |
| **Base** | [128, 256, 512, 1024] | [2, 2, 12, 2] | ~150M |

### Architecture Modes

| Mode | Branches | Description |
|------|----------|-------------|
| `three_way` | Conv ‖ PSSM-A ‖ Gated CNN | Full three-way parallel (best AUC) |
| `two_way_pssm_gated` | PSSM-A ‖ Gated CNN | Without convolution branch |
| `two_way_conv_gated` | Conv ‖ Gated CNN | Without SSM branch |
| `sequential` | Conv → PSSM-A → Gated CNN | Sequential processing |

---

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.8
- PyTorch ≥ 2.0
- CUDA ≥ 11.7 (recommended)
- GPU with ≥ 16GB VRAM

### Installation

```bash
git clone https://github.com/<your-username>/PMedMamba.git
cd PMedMamba

# Install dependencies
pip install torch torchvision torchaudio
pip install timm einops tqdm scikit-learn matplotlib seaborn
pip install mamba-ssm  # Optional: for optimized selective scan on GPU
```

### Dataset Structure

Organize your chest X-ray dataset as follows:

```
data/
├── data_set/
│   ├── COVID/
│   │   ├── img001.png
│   │   └── ...
│   ├── NORMAL/
│   │   ├── img001.png
│   │   └── ...
│   └── PNEUMONIA/
│       ├── img001.png
│       └── ...
```

The training script will automatically split into train/val sets if needed.

---

## 💻 Usage

### Training from Scratch

```bash
python train_pvmedmambacnn.py \
    --data_path ./data/data_set \
    --model tiny \
    --architecture three_way \
    --epochs 100 \
    --batch_size 32 \
    --lr 1e-4 \
    --num_segments 4 \
    --segment_overlap 0.4 \
    --loss focal \
    --use_amp \
    --track_auc
```

### Fine-tuning for Higher AUC

```bash
python finetune_for_auc.py \
    --checkpoint best_model.pth \
    --data_path ./data/dataset_split/dataset_split \
    --epochs 60 \
    --lr 1e-5 \
    --use_tta
```

Features:
- **EMA (Exponential Moving Average)** for weight smoothing
- **Layer-wise LR decay** (backbone 10x lower than head)
- **SWA (Stochastic Weight Averaging)** starting from epoch 15
- **TTA (Test-Time Augmentation)** with horizontal/vertical flip
- **MixUp/CutMix** augmentation with auto-disable after epoch 20

### Model Evaluation

```bash
python evaluate_model.py \
    --checkpoint best_model.pth \
    --data_path ./data/dataset_split/dataset_split \
    --use_tta
```

Outputs:
- AUC (macro & per-class)
- Precision, Sensitivity (Recall), Specificity
- F1-score, Overall Accuracy
- Confusion Matrix
- Model FLOPs & Parameters

---

## 📁 Project Structure

```
PMedMamba/
│
├── PVMedMambaCNNGate.py           # Main model: HybridBlock, PSSM-A, VSSM_Hybrid
├── PVMedMambaV2_Improved.py       # Improved components: MultiScaleSegmentSSM,
│                                  #   CrossSegmentAttentionAggregation,
│                                  #   EnhancedGatedCNNBlock, ResidualFeatureFusion
├── train_pvmedmambacnn.py         # Training script with full pipeline
├── finetune_for_auc.py            # Fine-tuning script (EMA + TTA + SWA)
├── evaluate_model.py              # Comprehensive evaluation with TTA
├── custom_data_handler_hybrid.py  # Data loading: MixUp, CutMix, MedMNIST support
│
├── MedMamba/                      # Reference MedMamba implementation
│   ├── MedMamba.py
│   └── train.py
│
├── PVMamba/                       # Reference PVMamba implementation
│   └── classification/
│
├── PVMedMamba/                    # Earlier PVMedMamba experiments
│   ├── PVMedMamba.py
│   ├── train_pvmedmamba.py
│   └── evaluated_model.py
│
├── data/                          # Dataset directory (not tracked)
├── bao_cao_ket_qua_nghien_cuu.md  # Research report (Vietnamese)
└── README.md
```

---

## 🔬 Technical Details

### PSSM-A (Parallel SSM with Aggregation)

The core innovation: instead of scanning the entire image as a single 1D sequence, PSSM-A:

1. **Segments** the feature map into overlapping spatial regions (default: 4 segments, 40% overlap)
2. **Processes** each segment independently through a dedicated SSM instance with multi-scale convolutions
3. **Aggregates** segment outputs using multi-head cross-attention with sinusoidal positional encoding

This approach preserves 2D spatial structure while leveraging SSM's efficient O(L) sequence modeling.

### Progressive Segment Scaling

Segment count increases with network depth:

| Stage | Channels | Segments |
|-------|----------|----------|
| 1 | 96 | 4 |
| 2 | 192 | 8 |
| 3 | 384 | 16 |
| 4 | 768 | 16 |

### Training Strategy

- **Loss**: Focal Loss (γ=2.0) + Label Smoothing (0.05) for class-imbalanced medical data
- **Optimizer**: AdamW with cosine annealing and warmup
- **Augmentation**: MixUp (α=0.4) + CutMix (α=1.0) with balanced sampling
- **Regularization**: DropPath, gradient clipping, EMA
- **Evaluation**: AUC-ROC as primary metric (robust to class imbalance)

---

## 📚 References

- **MedMamba**: Yue & Li, 2024 — *MedMamba: Vision Mamba for Medical Image Classification*
- **Mamba**: Gu & Dao, 2023 — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- **VMamba**: Liu et al., 2024 — *VMamba: Visual State Space Model*
- **PVMamba**: — *Parallel Vision Mamba*
- **MambaOut**: Yu et al., 2024 — *MambaOut: Do We Really Need Mamba for Vision?*
- **ECA-Net**: Wang et al., 2020 — *Efficient Channel Attention for Deep Convolutional Neural Networks*
- **Focal Loss**: Lin et al., 2017 — *Focal Loss for Dense Object Detection*

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

This research was conducted as part of a university-level research project on developing State Space Model architectures combined with Gated CNN for medical image classification.
