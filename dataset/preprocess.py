"""数据集预处理脚本：划分 train/val + 重组目录 + 计算 mean/std。

用法:
    python dataset/preprocess.py --dataset cvc          # CVC-ClinicDB
    python dataset/preprocess.py --dataset kvasir       # Kvasir-SEG
    python dataset/preprocess.py --dataset all          # 全部
    python dataset/preprocess.py --dataset all --compute_stats  # 含 mean/std
"""

import argparse
import os
import random
import shutil
import sys

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _symlink_or_copy(src: str, dst: str):
    """优先创建软链接，失败则复制。"""
    try:
        os.symlink(os.path.abspath(src), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def _paired_files(image_dir: str, mask_dir: str):
    """读取排序后的 image/mask 文件，验证文件名一致。"""
    images = sorted(os.listdir(image_dir))
    masks = sorted(os.listdir(mask_dir))
    if len(images) != len(masks):
        print(f"  警告: images({len(images)}) 与 masks({len(masks)}) 数量不一致!")
    return [(img, msk) for img, msk in zip(images, masks) if img == msk]


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# 划分
# ---------------------------------------------------------------------------

def split_train_val(files: list, val_ratio: float = 0.2, seed: int = 42):
    """随机划分 train/val，固定种子可复现。"""
    rng = random.Random(seed)
    indices = list(range(len(files)))
    rng.shuffle(indices)
    val_count = max(1, int(len(files) * val_ratio))
    val_indices = set(indices[:val_count])
    train_files = [f for i, f in enumerate(files) if i not in val_indices]
    val_files = [f for i, f in enumerate(files) if i in val_indices]
    return train_files, val_files


# ---------------------------------------------------------------------------
# 重组目录
# ---------------------------------------------------------------------------

def _organize_split(files, src_image_dir, src_mask_dir, dst_root):
    """将 files (image_name, mask_name) 链接/复制到 dst/{train,val}/images/masks/。"""
    train_files, val_files = split_train_val(files)

    for subset, subset_files in [("train", train_files), ("val", val_files)]:
        img_out = os.path.join(dst_root, subset, "images")
        msk_out = os.path.join(dst_root, subset, "masks")
        _ensure_dir(img_out)
        _ensure_dir(msk_out)
        for img_name, msk_name in subset_files:
            _symlink_or_copy(os.path.join(src_image_dir, img_name), os.path.join(img_out, img_name))
            _symlink_or_copy(os.path.join(src_mask_dir, msk_name), os.path.join(msk_out, msk_name))

    print(f"  train: {len(train_files)} 对, val: {len(val_files)} 对")


# ---------------------------------------------------------------------------
# 各数据集处理入口
# ---------------------------------------------------------------------------

def process_cvc_clinicdb(src_dir: str, val_ratio: float = 0.2):
    """CVC-ClinicDB: PNG/Original/ + PNG/Ground Truth/ -> {train,val}/images/masks/"""
    print(f"\n处理 CVC-ClinicDB ({src_dir}) ...")
    img_dir = os.path.join(src_dir, "PNG", "Original")
    msk_dir = os.path.join(src_dir, "PNG", "Ground Truth")
    files = _paired_files(img_dir, msk_dir)
    _organize_split(files, img_dir, msk_dir, src_dir)
    return files


def process_kvasir_seg(src_dir: str, val_ratio: float = 0.2):
    """Kvasir-SEG: images/ + masks/ -> {train,val}/images/masks/"""
    print(f"\n处理 Kvasir-SEG ({src_dir}) ...")
    img_dir = os.path.join(src_dir, "images")
    msk_dir = os.path.join(src_dir, "masks")
    files = _paired_files(img_dir, msk_dir)
    _organize_split(files, img_dir, msk_dir, src_dir)
    return files


# ---------------------------------------------------------------------------
# 计算 mean / std
# ---------------------------------------------------------------------------

def compute_mean_std(image_dir: str):
    """遍历目录下所有图片，计算 RGB 三通道均值与标准差。"""
    images = []
    for fname in sorted(os.listdir(image_dir)):
        fpath = os.path.join(image_dir, fname)
        img = np.array(Image.open(fpath).convert("RGB"), dtype=np.float64)
        images.append(img.reshape(-1, 3))
    all_pixels = np.concatenate(images, axis=0)
    mean = all_pixels.mean(axis=0)
    std = all_pixels.std(axis=0)
    return mean, std


def print_mean_std(dataset_name: str, data_path: str):
    """打印可直接填入 myNormalize 的代码片段。"""
    train_img_dir = os.path.join(data_path, "train", "images")
    mean, std = compute_mean_std(train_img_dir)
    print(f"\n  {dataset_name} train set mean/std:")
    print(f"    mean = [{mean[0]:.3f}, {mean[1]:.3f}, {mean[2]:.3f}]")
    print(f"    std  = [{std[0]:.3f}, {std[1]:.3f}, {std[2]:.3f}]")
    print(f"  -------- 粘贴到 myNormalize.__init__ --------")
    print(f"    elif data_name == \"{dataset_name}\":")
    print(f"        self.mean = [{mean[0]:.3f}, {mean[1]:.3f}, {mean[2]:.3f}]")
    print(f"        self.std  = [{std[0]:.3f}, {std[1]:.3f}, {std[2]:.3f}]")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="医学图像分割数据集预处理")
    parser.add_argument("--dataset", choices=["cvc", "kvasir", "all"], default="all")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="验证集比例 (default: 0.2)")
    parser.add_argument("--compute_stats", action="store_true", help="预处理后计算 train 集的 mean/std")
    parser.add_argument("--base_dir", type=str, default=None, help="项目根目录，默认脚本所在目录的上上级")
    args = parser.parse_args()

    if args.base_dir is None:
        args.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root = os.path.join(args.base_dir, "data")

    datasets = []
    if args.dataset in ("cvc", "all"):
        datasets.append(("cvc", os.path.join(data_root, "CVC-ClinicDB"), process_cvc_clinicdb))
    if args.dataset in ("kvasir", "all"):
        datasets.append(("kvasir", os.path.join(data_root, "Kvasir-SEG"), process_kvasir_seg))

    for name, path, handler in datasets:
        if not os.path.isdir(path):
            print(f"跳过 {name}: 目录不存在 ({path})")
            continue
        handler(path, val_ratio=args.val_ratio)

        if args.compute_stats:
            print_mean_std(name, path)

    print("\n完成。")


if __name__ == "__main__":
    main()
