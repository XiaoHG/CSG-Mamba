# 数据集配置

本项目使用以下目录；每个 `images/` 都有同名、同尺寸的 `masks/`。

```text
data/
├── Kvasir-SEG/
│   ├── train/{images,masks}/   # 800 对
│   ├── val/{images,masks}/     # 100 对
│   ├── test/{images,masks}/    # 100 对
│   └── splits.json            # 固定划分名单
├── CVC-ClinicDB/
│   ├── images/               # 612 张
│   └── masks/                # 612 张
├── CVC-ColonDB/
│   ├── images/               # 380 张
│   └── masks/                # 380 张
├── sources.json              # 下载来源、镜像版本和压缩包 SHA-256
└── validation_report.json    # 完整性检查结果
```

## 下载与校验

在项目根目录运行（需要 Python 3、curl 和 Pillow）：

```bash
python scripts/prepare_data.py
python scripts/prepare_data.py --verify-only
```

如果当前 Python 未安装 Pillow，可通过 uv 的独立临时环境运行：

```bash
uv run --no-project --with pillow python scripts/prepare_data.py
uv run --no-project --with pillow python scripts/prepare_data.py --verify-only
```

脚本支持复用已下载文件和断点续传；压缩包缓存保存在 `.downloads/`。
数据集和压缩包已通过本目录的 `.gitignore` 排除，不进入 Git。

## 划分与来源

- Kvasir-SEG：Simula 官方 `kvasir-seg.zip`，共 1000 对。
  项目没有提供原实验的划分名单，因此先按文件名排序，再使用
  Python `random.Random(42).shuffle`，按 800/100/100 划分。
  `Kvasir-SEG/splits.json` 保存确切名单；这不能保证复现论文原始划分。
  后续多随机种子训练共用这份数据划分，仅改变训练种子。
- CVC-ClinicDB：Hugging Face `Aeoo/CVC-ClinicDB` 镜像，版本固定在
  `01b163ccf124e2990f347125cca8415f5f64d513`。
  合并镜像的 train/validation/test，得到全部 612 对，仅用于零样本评估。
- CVC-ColonDB：Hugging Face `Zyna1121/lightpranet-polyp-data` 的
  `TestDataset.zip` 中 `TestDataset/CVC-ColonDB/`，共 380 对；
  不提取包内其他测试数据集。
  下载的 380 对中有 346 张 SHA-256 唯一图像（34 个重复图像文件），
  按来源保留全部 380 对，未自行去重；详见检查报告。

保留下载文件的原始像素、文件名和格式（包括 Kvasir 官方的 JPEG 掩码）；
不预先缩放，训练时使用项目既有变换。
校验包括所有图像和掩码完整解码、数量、按加载器排序后的同名配对、尺寸匹配、
掩码前景/背景，以及 Kvasir 三个划分之间的图像 SHA-256 无交集。

## 使用

默认 `--datasets kvasir` 已指向 `./data/Kvasir-SEG/`。
完整训练及外部评估示例：

```bash
python train.py --network csgmamba --datasets kvasir --guide_type csg \
    --csg_position bottleneck --loss_type bce_dice --epochs 300 \
    --test_data_path ./data/CVC-ClinicDB/ ./data/CVC-ColonDB/ \
    --test_data_name CVC-ClinicDB CVC-ColonDB
```

两个 CVC 数据集都直接使用根目录下的 `images/` 和 `masks/`。
若要使用 `--datasets cvc` 训练，需要另行设计 CVC 的 train/val 划分；
当前配置遵循项目要求，将完整 CVC 数据集保留为外部评估集。
