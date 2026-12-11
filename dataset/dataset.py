import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class NPY_datasets(Dataset):
    """医学图像分割数据集，支持 train/val/test 三种模式及外部路径。"""

    def __init__(self, path_data, config, train=True, split=None, external=False, return_name=False):
        super().__init__()
        if split is not None:
            pass  # 直接使用传入的 split 名称
        elif external:
            split = ""  # 外部路径直接使用 path_data，不加子目录
        else:
            split = "train" if train else "val"

        if split:
            image_dir = os.path.join(path_data, split, "images")
            mask_dir = os.path.join(path_data, split, "masks")
        else:
            image_dir = os.path.join(path_data, "images")
            mask_dir = os.path.join(path_data, "masks")

        _img_exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
        images_list = sorted(f for f in os.listdir(image_dir) if os.path.splitext(f)[1].lower() in _img_exts)
        masks_list = sorted(f for f in os.listdir(mask_dir) if os.path.splitext(f)[1].lower() in _img_exts)
        self.data = [
            (os.path.join(image_dir, image_name), os.path.join(mask_dir, mask_name), image_name)
            for image_name, mask_name in zip(images_list, masks_list)
        ]
        self.return_name = return_name
        self.transformer = config.train_transformer if (train and split == "train") else config.test_transformer

    def __getitem__(self, index):
        img_path, mask_path, image_name = self.data[index]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.expand_dims(np.array(Image.open(mask_path).convert("L")), axis=2) / 255.0
        image, mask = self.transformer((image, mask))
        if self.return_name:
            return image, mask, image_name
        return image, mask

    def __len__(self):
        return len(self.data)
