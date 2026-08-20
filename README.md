# PVMedMambaCNN — Kiến Trúc Lai Ba Nhánh Song Song cho Phân Loại Ảnh Y Tế

**Duy-Duc Tran**¹, **Thi-Ngoc-Tram Truong**², **Phuc-Kiet Van**¹, and **Thi-Ngoc-Tram Nguyen**²
<br>
<p align="center">
  <b>Mô hình State Space đa phân đoạn kết hợp Gated CNN cho phân loại ảnh y tế</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/AUC-0.99+-brightgreen.svg" alt="AUC">
</p>

---

## Tổng quan

**PVMedMambaCNN** (Parallel Vision MedMamba with CNN and Gating) là một kiến trúc mạng nơ-ron sâu lai mới, được thiết kế chuyên biệt cho bài toán phân loại ảnh y tế, đặc biệt là ảnh X-quang phổi (COVID-19, Bình thường, Viêm phổi).

Mô hình kết hợp đồng thời ba cơ chế trích xuất đặc trưng bổ sung lẫn nhau:

1. **Nhánh Tích chập Đa tỉ lệ (Multi-scale Convolution)** — Trích xuất đặc trưng cục bộ với nhiều trường tiếp nhận khác nhau, kế thừa từ MedMamba
2. **Nhánh SSM Đa phân đoạn Song song (PSSM-A)** — Mô hình hóa phụ thuộc tầm xa thông qua State Space Model song song trên các phân đoạn chồng lấp, tổng hợp bằng cơ chế attention liên phân đoạn
3. **Nhánh Gated CNN** — Kiểm soát luồng thông tin bằng cơ chế cổng (gating mechanism) kết hợp tích chập depthwise, lấy cảm hứng từ MambaOut

Ba nhánh vận hành song song trên các tập con kênh đặc trưng khác nhau (tỉ lệ 1/4 : 1/2 : 1/4) và được kết nối thông qua phép xáo trộn kênh (channel shuffle).

---

## Kiến trúc

### Tổng quan kiến trúc phân tầng

```
Ảnh đầu vào (224×224×3)
        │
   PatchEmbed2D (patch 4×4)
        │
   ┌────┴────┐
   │ Tầng 1  │ — kênh=96,  blocks=2, phân đoạn=4
   │ Tầng 2  │ — kênh=192, blocks=2, phân đoạn=8
   │ Tầng 3  │ — kênh=384, blocks=4, phân đoạn=16
   │ Tầng 4  │ — kênh=768, blocks=2, phân đoạn=16
   └────┬────┘
        │
  Global Avg Pool → Lớp phân loại
```

### Khối HybridBlock (Xử lý Song song Ba nhánh)

```
Đầu vào (B, H, W, C)
    ├── Nhánh Conv (C/4)       — Tích chập đa tỉ lệ [3×3, 3×3, 1×1]
    ├── Nhánh PSSM-A (C/2)    — Phân đoạn chồng lấp → SSM → Tổng hợp Attention liên phân đoạn
    └── Nhánh Gated CNN (C/4)  — DWConv → Cổng không gian → Trộn kênh → FFN (cổng SiLU)
    │
    └── Nối kênh → Xáo trộn kênh → Kết nối tắt → Đầu ra
```

### Các Module chính

| Module | Mô tả |
|--------|-------|
| **MultiScaleSegmentSSM** | Đơn vị SSM với 3 nhánh tích chập depthwise song song (3×3, 5×5, 7×7) và cơ chế attention tỉ lệ thích nghi |
| **CrossSegmentAttentionAggregation** | Tổng hợp liên phân đoạn bằng multi-head cross-attention với mã hóa vị trí sin/cos |
| **EnhancedGatedCNNBlock** | Tích chập depthwise + cổng không gian + trộn kênh có cổng + FFN có cổng với layer scaling |
| **ResidualFeatureFusion** | Tổng hợp đặc trưng ba nhánh bằng trọng số học được + ECA attention + tinh chỉnh thặng dư |
| **EnhancedPSSM-A** | Pipeline PSSM-A đầy đủ: chiếu mở rộng → DWConv → phân đoạn chồng lấp → SSM song song → tổng hợp attention |

---

## Kết quả

### Hiệu năng trên tập dữ liệu X-quang phổi (COVID-19 / Bình thường / Viêm phổi)

| Chỉ số | Giá trị |
|--------|---------|
| **AUC (macro)** | **> 0,99** |
| **Accuracy** | > 95% |
| **F1-score (macro)** | > 95% |
| **Số tham số** | ~53M (biến thể Tiny) |

### Các biến thể kiến trúc

| Biến thể | Chiều kênh | Số blocks | Tham số |
|-----------|-----------|-----------|---------|
| **Tiny** | [96, 192, 384, 768] | [2, 2, 4, 2] | ~53M |
| **Small** | [96, 192, 384, 768] | [2, 2, 12, 2] | ~80M |
| **Base** | [128, 256, 512, 1024] | [2, 2, 12, 2] | ~150M |

### Các chế độ kiến trúc

| Chế độ | Nhánh | Mô tả |
|--------|-------|-------|
| `three_way` | Conv ‖ PSSM-A ‖ Gated CNN | Ba nhánh song song đầy đủ (AUC tốt nhất) |
| `two_way_pssm_gated` | PSSM-A ‖ Gated CNN | Không có nhánh tích chập |
| `two_way_conv_gated` | Conv ‖ Gated CNN | Không có nhánh SSM |
| `sequential` | Conv → PSSM-A → Gated CNN | Xử lý tuần tự |

---

## Bắt đầu

### Yêu cầu hệ thống

- Python ≥ 3.8
- PyTorch ≥ 2.0
- CUDA ≥ 11.7 (khuyến nghị)
- GPU với ≥ 16GB VRAM

### Cài đặt

```bash
git clone https://github.com/BesBoo/PMedMamba.git
cd PMedMamba

# Cài đặt các thư viện phụ thuộc
pip install torch torchvision torchaudio
pip install timm einops tqdm scikit-learn matplotlib seaborn
pip install mamba-ssm  # Tùy chọn: phép quét chọn lọc tối ưu trên GPU
```

### Cấu trúc dữ liệu

Tổ chức tập dữ liệu ảnh X-quang phổi theo cấu trúc sau:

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

Script huấn luyện sẽ tự động chia tập train/val nếu cần.

---

## Hướng dẫn sử dụng

### Huấn luyện từ đầu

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

### Tinh chỉnh (Fine-tuning) để nâng AUC

```bash
python finetune_for_auc.py \
    --checkpoint best_model.pth \
    --data_path ./data/dataset_split/dataset_split \
    --epochs 60 \
    --lr 1e-5 \
    --use_tta
```

Các kỹ thuật được tích hợp:
- **EMA (Exponential Moving Average)** — Làm mượt trọng số mô hình
- **Tốc độ học phân tầng** — Backbone có LR thấp hơn 10 lần so với head
- **SWA (Stochastic Weight Averaging)** — Bắt đầu từ epoch 15, tìm nghiệm phẳng hơn
- **TTA (Test-Time Augmentation)** — Lật ngang/dọc khi kiểm tra
- **MixUp/CutMix** — Tăng cường dữ liệu, tự động tắt sau epoch 20

### Đánh giá mô hình

```bash
python evaluate_model.py \
    --checkpoint best_model.pth \
    --data_path ./data/dataset_split/dataset_split \
    --use_tta
```

Kết quả đầu ra bao gồm:
- AUC (macro và theo từng lớp)
- Precision, Sensitivity (Recall), Specificity
- F1-score, Overall Accuracy
- Ma trận nhầm lẫn (Confusion Matrix)
- FLOPs và số tham số mô hình

---

## Cấu trúc dự án

```
PMedMamba/
│
├── PVMedMambaCNNGate.py           # Mô hình chính: HybridBlock, PSSM-A, VSSM_Hybrid
├── PVMedMambaV2_Improved.py       # Các module cải tiến: MultiScaleSegmentSSM,
│                                  #   CrossSegmentAttentionAggregation,
│                                  #   EnhancedGatedCNNBlock, ResidualFeatureFusion
├── train_pvmedmambacnn.py         # Script huấn luyện đầy đủ
├── finetune_for_auc.py            # Script tinh chỉnh (EMA + TTA + SWA)
├── evaluate_model.py              # Đánh giá toàn diện với TTA
├── custom_data_handler_hybrid.py  # Xử lý dữ liệu: MixUp, CutMix, hỗ trợ MedMNIST
│
├── MedMamba/                      # Triển khai tham chiếu MedMamba
│   ├── MedMamba.py
│   └── train.py
│
├── PVMamba/                       # Triển khai tham chiếu PVMamba
│   └── classification/
│
├── PVMedMamba/                    # Các thí nghiệm PVMedMamba trước đó
│   ├── PVMedMamba.py
│   ├── train_pvmedmamba.py
│   └── evaluated_model.py
│
├── data/                          # Thư mục dữ liệu (không đưa lên Git)
├── bao_cao_ket_qua_nghien_cuu.md  # Báo cáo kết quả nghiên cứu
└── README.md
```

---

## Chi tiết kỹ thuật

### Module PSSM-A (Parallel SSM with Aggregation)

Đây là đóng góp cốt lõi của nghiên cứu. Thay vì quét toàn bộ ảnh như một chuỗi 1D duy nhất, PSSM-A thực hiện:

1. **Phân đoạn (Segmentation)**: Chia bản đồ đặc trưng thành các vùng không gian chồng lấp (mặc định: 4 vùng, chồng lấp 40%)
2. **Xử lý song song (Parallel Processing)**: Mỗi vùng được xử lý độc lập bởi một instance SSM riêng biệt với tích chập đa tỉ lệ
3. **Tổng hợp (Aggregation)**: Kết quả các vùng được tổng hợp bằng multi-head cross-attention với mã hóa vị trí sin/cos

Cách tiếp cận này bảo toàn cấu trúc không gian 2D trong khi tận dụng khả năng mô hình hóa chuỗi hiệu quả O(L) của SSM.

### Chiến lược tăng tiến số phân đoạn (Progressive Segment Scaling)

Số lượng phân đoạn tăng dần theo chiều sâu mạng, phù hợp với đặc tính của bản đồ đặc trưng tại mỗi tầng:

| Tầng | Số kênh | Số phân đoạn |
|------|---------|-------------|
| 1 | 96 | 4 |
| 2 | 192 | 8 |
| 3 | 384 | 16 |
| 4 | 768 | 16 |

### Chiến lược huấn luyện

- **Hàm mất mát**: Focal Loss (γ=2.0) + Label Smoothing (0.05) — phù hợp với dữ liệu y tế mất cân bằng lớp
- **Bộ tối ưu**: AdamW với lịch trình cosine annealing và warmup
- **Tăng cường dữ liệu**: MixUp (α=0.4) + CutMix (α=1.0) kết hợp lấy mẫu cân bằng
- **Chính quy hóa**: DropPath, gradient clipping, EMA
- **Đánh giá**: AUC-ROC làm chỉ số chính (bền vững với mất cân bằng lớp)

---

## Tài liệu tham khảo

- **MedMamba**: Yue & Li, 2024 — *MedMamba: Vision Mamba for Medical Image Classification*
- **Mamba**: Gu & Dao, 2023 — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- **VMamba**: Liu et al., 2024 — *VMamba: Visual State Space Model*
- **PVMamba**: — *Parallel Vision Mamba*
- **MambaOut**: Yu et al., 2024 — *MambaOut: Do We Really Need Mamba for Vision?*
- **ECA-Net**: Wang et al., 2020 — *Efficient Channel Attention for Deep Convolutional Neural Networks*
- **Focal Loss**: Lin et al., 2017 — *Focal Loss for Dense Object Detection*

---

## Giấy phép

Dự án được phát hành theo giấy phép MIT.

---

## 🙏 Lời cảm ơn

Nghiên cứu này được thực hiện trong khuôn khổ đề tài nghiên cứu khoa học cấp trường về phát triển kiến trúc State Space Model kết hợp Gated CNN cho phân loại ảnh y tế.
