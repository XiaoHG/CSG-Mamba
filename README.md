# CSG-Mamba

CSG-Mamba is an enhanced vision state space model for endoscopic polyp segmentation in images with low contrast and blurred boundaries. It combines a VMamba backbone with a Convolutional Scoring Gating (CSG) module to improve the representation of indistinct lesion boundaries.

**Accepted at**: ICONIP 2026 (CCF-C).

## Project Structure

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
│   │   ├── images/ (612)  # Zero-shot evaluation
│   │   └── masks/  (612)
│   └── CVC-ColonDB/
│       ├── images/ (380)  # Zero-shot evaluation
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

## Supported Models

| Model | --network | Description |
|------|-----------|------|
| U-Net | `unet` | ResNet-50 encoder pretrained on ImageNet |
| ResUNet | `resunet` | ResNet-50 encoder pretrained on ImageNet |
| PraNet | `pranet` | MICCAI 2020, Res2Net-50 backbone |
| TransUNet | `transunet` | ResNet-50 + ViT-B/16, both pretrained |
| VM-UNet | `csgmamba` + `--guide_type none` | VMamba baseline |
| **CSG-Mamba** | `csgmamba` + `--guide_type csg` | Full model |

## Experiment Configuration

| Setting | Argument | Options |
|--------|------|--------|
| Guidance mechanism | `--guide_type` | `none` / `csg` / `csg_k3` / `conv3x3` / `conv7x7` / `self_attn` |
| CSG kernel size | `--csg_kernel` | `3` / `5` / `7` |
| CSG placement | `--csg_position` | `encoder` / `decoder` / `bottleneck` / `all` |
| Loss function | `--loss_type` | `bce_dice` / `focal_tversky_dice` |
| DropPath | `--drop_path_rate` | Floating-point value; applies only to `csgmamba` / `vmunet` / `vmunetv2` |
| EMA | `--use_ema` | Enables exponential moving average; applies only to `csgmamba` / `vmunet` / `vmunetv2` |

## Quick Start

See [ENVIRONMENT.md](ENVIRONMENT.md) for Conda setup and platform support.
Prepare the datasets following [data/README.md](data/README.md).

```bash
# Main CSG-Mamba configuration
python train.py --network csgmamba --datasets kvasir --guide_type csg \
    --csg_position bottleneck --loss_type bce_dice --epochs 300 \
    --test_data_path ./data/CVC-ClinicDB/ ./data/CVC-ColonDB/ \
    --test_data_name CVC-ClinicDB CVC-ColonDB

# Baseline models
python train.py --network unet --datasets kvasir --loss_type bce_dice --epochs 300
python train.py --network pranet --datasets kvasir --loss_type bce_dice --epochs 300
python train.py --network transunet --datasets kvasir --loss_type bce_dice --epochs 300

# Experiments with multiple random seeds
python scripts/run_multiseed.py
```

## Inference

Use a trained checkpoint to run inference and save the predicted masks and visualizations:

```bash
python train.py --network csgmamba --datasets kvasir --guide_type csg \
    --csg_position bottleneck --loss_type bce_dice \
    --only_test_and_save_figs true \
    --best_ckpt_path ./results/<experiment>/checkpoints/<best-checkpoint>.pth \
    --img_save_path ./results/<experiment>/inference
```

For the trained models already present in `results/`, use the matching `--network` value and checkpoint path. For example:

```bash
python train.py --network unet --datasets kvasir --loss_type bce_dice --only_test_and_save_figs true --best_ckpt_path ./results/unet_kvasir_none_bottleneck_k7_20261208_224915/checkpoints/best-epoch210-dice0.8674.pth --img_save_path ./results/unet_kvasir_none_bottleneck_k7/inference
```
