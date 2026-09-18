# CSG-Mamba

CSG-Mamba：面向低对比度与模糊边界医学图像（肠道息肉）的增强型视觉状态空间模型。VMamba backbone + CSG（Convolution-Scoring Gating）模块，用卷积打分门控机制强化模糊病灶边缘。

**已录用会议**：ICONIP 2026 （CCF-C）

## 当前目录

```text
CSG-Mamba/
├── configs/
├── dataset/
├── data/
│   ├── Kvasir-SEG/
│   │   ├── train/ (800)
│   │   ├── val/   (100)
│   │   └── test/  (100)
│   ├── CVC-ClinicDB/
│   │   ├── images/ (612)  ← 零样本测试
│       └── masks/  (612)
│   └── CVC-ColonDB/
│       ├── images/ (380)  ← 零样本测试
│       └── masks/  (380)
├── models/
├── pre_trained_weights/
├── scripts/
├── results/
├── requirements.txt
├── train.py
├── engine.py
└── utils.py
```

## 已支持的模型

| 模型 | --network | 说明 |
|------|-----------|------|
| U-Net | `unet` | ResNet-50 encoder, ImageNet 预训练 |
| ResUNet | `resunet` | ResNet-50 encoder, ImageNet 预训练 |
| PraNet | `pranet` | MICCAI 2020, Res2Net-50 backbone |
| TransUNet | `transunet` | ResNet-50 + ViT-B/16, 双预训练 |
| VM-UNet | `csgmamba` + `--guide_type none` | VMamba 基线 |
| **CSG-Mamba** | `csgmamba` + `--guide_type csg` | 完整模型 |

## 实验配置说明

| 配置项 | 参数 | 可选值 |
|--------|------|--------|
| 引导机制 | `--guide_type` | `none` / `csg` / `csg_k3` / `conv3x3` / `conv7x7` / `self_attn` |
| CSG 卷积核 | `--csg_kernel` | `3` / `5` / `7` |
| CSG 插入位置 | `--csg_position` | `encoder` / `decoder` / `bottleneck` / `all` |
| 损失函数 | `--loss_type` | `bce_dice` / `focal_tversky_dice` |
| DropPath | `--drop_path_rate` | 浮点数，仅 `csgmamba` / `vmunet` / `vmunetv2` 生效 |
| EMA | `--use_ema` | 开启 EMA，仅 `csgmamba` / `vmunet` / `vmunetv2` 生效 |

## 快速开始

```bash
# CSG-Mamba 主配置
python train.py --network csgmamba --datasets kvasir --guide_type csg \
    --csg_position bottleneck --loss_type bce_dice --epochs 300 \
    --test_data_path ./data/CVC-ClinicDB/val/ ./data/CVC-ColonDB/ \
    --test_data_name CVC-ClinicDB CVC-ColonDB

# 基线模型
python train.py --network unet --datasets kvasir --loss_type bce_dice --epochs 300
python train.py --network pranet --datasets kvasir --loss_type bce_dice --epochs 300
python train.py --network transunet --datasets kvasir --loss_type bce_dice --epochs 300

# 多种子实验
python scripts/run_multiseed.py
```
