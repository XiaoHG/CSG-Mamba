import logging
import logging.handlers
import math
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torchvision.transforms.functional as TF
from matplotlib import pyplot as plt
from medpy import metric
from torchvision.transforms import InterpolationMode

try:
    from thop import profile
except ImportError:
    profile = None


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def get_logger(name, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    info_handler = logging.handlers.TimedRotatingFileHandler(
        os.path.join(log_dir, f"{name}.info.log"),
        when="D",
        encoding="utf-8",
    )
    info_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    info_handler.setFormatter(formatter)
    logger.addHandler(info_handler)
    return logger


def log_config_info(config, logger):
    logger.info("#----------Config info----------#")
    for key, value in config.__dict__.items():
        if not key.startswith("_"):
            logger.info(f"{key}: {value},")


def get_optimizer(config, model):
    assert config.opt in [
        "Adadelta",
        "Adagrad",
        "Adam",
        "AdamW",
        "Adamax",
        "ASGD",
        "RMSprop",
        "Rprop",
        "SGD",
    ], "Unsupported optimizer!"

    if config.opt == "Adadelta":
        return torch.optim.Adadelta(model.parameters(), lr=config.lr, rho=config.rho, eps=config.eps, weight_decay=config.weight_decay)
    if config.opt == "Adagrad":
        return torch.optim.Adagrad(model.parameters(), lr=config.lr, lr_decay=config.lr_decay, eps=config.eps, weight_decay=config.weight_decay)
    if config.opt == "Adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr, betas=config.betas, eps=config.eps, weight_decay=config.weight_decay, amsgrad=config.amsgrad)
    if config.opt == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, eps=config.eps, weight_decay=config.weight_decay, amsgrad=config.amsgrad)
    if config.opt == "Adamax":
        return torch.optim.Adamax(model.parameters(), lr=config.lr, betas=config.betas, eps=config.eps, weight_decay=config.weight_decay)
    if config.opt == "ASGD":
        return torch.optim.ASGD(model.parameters(), lr=config.lr, lambd=config.lambd, alpha=config.alpha, t0=config.t0, weight_decay=config.weight_decay)
    if config.opt == "RMSprop":
        return torch.optim.RMSprop(model.parameters(), lr=config.lr, momentum=config.momentum, alpha=config.alpha, eps=config.eps, centered=config.centered, weight_decay=config.weight_decay)
    if config.opt == "Rprop":
        return torch.optim.Rprop(model.parameters(), lr=config.lr, etas=config.etas, step_sizes=config.step_sizes)
    return torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum, weight_decay=config.weight_decay, dampening=config.dampening, nesterov=config.nesterov)


def get_scheduler(config, optimizer):
    assert config.sch in [
        "StepLR",
        "MultiStepLR",
        "ExponentialLR",
        "CosineAnnealingLR",
        "ReduceLROnPlateau",
        "CosineAnnealingWarmRestarts",
        "WP_MultiStepLR",
        "WP_CosineLR",
    ], "Unsupported scheduler!"

    if config.sch == "StepLR":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.step_size, gamma=config.gamma, last_epoch=config.last_epoch)
    if config.sch == "MultiStepLR":
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=config.milestones, gamma=config.gamma, last_epoch=config.last_epoch)
    if config.sch == "ExponentialLR":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config.gamma, last_epoch=config.last_epoch)
    if config.sch == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.T_max, eta_min=config.eta_min, last_epoch=config.last_epoch)
    if config.sch == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config.mode,
            factor=config.factor,
            patience=config.patience,
            threshold=config.threshold,
            threshold_mode=config.threshold_mode,
            cooldown=config.cooldown,
            min_lr=config.min_lr,
            eps=config.eps,
        )
    if config.sch == "CosineAnnealingWarmRestarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=config.T_0, T_mult=config.T_mult, eta_min=config.eta_min, last_epoch=config.last_epoch)
    if config.sch == "WP_MultiStepLR":
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else config.gamma ** len([m for m in config.milestones if m <= epoch])
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)

    lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else 0.5 * (math.cos((epoch - config.warm_up_epochs) / (config.epochs - config.warm_up_epochs) * math.pi) + 1)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)


def save_imgs(img, msk, msk_pred, i, save_path, datasets, threshold=0.5, test_data_name=None, image_name=None):
    img = img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    img = img / 255.0 if img.max() > 1.1 else img

    att_msk = np.squeeze(msk_pred, axis=0)
    msk = np.where(np.squeeze(msk, axis=0) > 0.5, 1, 0)
    msk_pred = np.where(np.squeeze(msk_pred, axis=0) > threshold, 1, 0)

    plt.figure(figsize=(10, 20))
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.05, hspace=0.05)

    plt.subplot(4, 1, 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title("Original Image")

    plt.subplot(4, 1, 2)
    plt.imshow(msk, cmap="gray")
    plt.axis("off")
    plt.title("Ground Truth Mask")

    plt.subplot(4, 1, 3)
    plt.imshow(msk_pred, cmap="gray")
    plt.axis("off")
    plt.title("Predicted Mask")

    plt.subplot(4, 1, 4)
    plt.imshow(img)
    plt.imshow(att_msk, cmap="jet", alpha=0.5)
    plt.axis("off")
    plt.title("Attention Map Overlay")

    os.makedirs(save_path, exist_ok=True)
    prefix = f"{test_data_name}_" if test_data_name is not None else ""
    plt.savefig(os.path.join(save_path, f"{prefix}{i}.png"), bbox_inches="tight", pad_inches=0)
    plt.close()

    if image_name is not None:
        from PIL import Image

        name = os.path.basename(image_name)
        individual_dir = os.path.join(save_path, "individual")
        images = {
            "original": np.clip(img * 255, 0, 255).astype(np.uint8),
            "ground_truth": (msk * 255).astype(np.uint8),
            "prediction": (msk_pred * 255).astype(np.uint8),
            "overlay": np.clip((img * 0.5 + plt.get_cmap("jet")(att_msk)[..., :3] * 0.5) * 255, 0, 255).astype(np.uint8),
        }
        for subfolder, image in images.items():
            output_dir = os.path.join(individual_dir, subfolder)
            os.makedirs(output_dir, exist_ok=True)
            Image.fromarray(image).save(os.path.join(output_dir, name))


class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        size = pred.size(0)
        return self.bceloss(pred.view(size, -1), target.view(size, -1))


class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth) / (pred_.sum(1) + target_.sum(1) + smooth)
        return 1 - dice_score.sum() / size


class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super().__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        return self.wd * self.dice(pred, target) + self.wb * self.bce(pred, target)


class TverskyLoss(nn.Module):
    """Tversky Loss: α 控制 FN 权重，β 控制 FP 权重。
       设 β > α 可强制模型更关注漏检区域，提升 Sensitivity。"""

    def __init__(self, alpha=0.3, beta=0.7, smooth=1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        tp = (pred_ * target_).sum(1)
        fp = (pred_ * (1 - target_)).sum(1)
        fn = ((1 - pred_) * target_).sum(1)
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return (1 - tversky).mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky Loss: 在 Tversky 基础上加入 focal 因子，聚焦难例。"""

    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        tp = (pred_ * target_).sum(1)
        fp = (pred_ * (1 - target_)).sum(1)
        fn = ((1 - pred_) * target_).sum(1)
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return ((1 - tversky) ** self.gamma).mean()


class FocalTverskyDiceLoss(nn.Module):
    """Focal Tversky + Dice 联合损失。"""

    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, wt=1, wd=1):
        super().__init__()
        self.focal_tversky = FocalTverskyLoss(alpha=alpha, beta=beta, gamma=gamma)
        self.dice = DiceLoss()
        self.wt = wt
        self.wd = wd

    def forward(self, pred, target):
        return self.wt * self.focal_tversky(pred, target) + self.wd * self.dice(pred, target)


class myToTensor:
    def __call__(self, data):
        image, mask = data
        return torch.tensor(image).permute(2, 0, 1), torch.tensor(mask).permute(2, 0, 1)


class myResize:
    def __init__(self, size_h=256, size_w=256):
        self.size_h = size_h
        self.size_w = size_w

    def __call__(self, data):
        image, mask = data
        image = TF.resize(image, [self.size_h, self.size_w], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size_h, self.size_w], interpolation=InterpolationMode.NEAREST)
        return image, mask


class myRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            return TF.hflip(image), TF.hflip(mask)
        return image, mask


class myRandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            return TF.vflip(image), TF.vflip(mask)
        return image, mask


class myRandomRotation:
    def __init__(self, p=0.5, degree=[0, 360]):
        self.p = p
        self.degree = degree

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            angle = random.uniform(self.degree[0], self.degree[1])
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
            return image, mask
        return image, mask


class myNormalize:
    def __init__(self, data_name, train=True):
        dataset_stats = {
            "isic18": {
                "train": {"mean": 157.561, "std": 26.706},
                "val":   {"mean": 149.034, "std": 32.022},
            },
            "cvc": {
                "train": {"mean": [101.613, 68.478, 46.696], "std": [75.889, 52.129, 35.337]},
                "val":   {"mean": [101.613, 68.478, 46.696], "std": [75.889, 52.129, 35.337]},
            },
            "kvasir": {
                "train": {"mean": [143.363, 83.524, 61.958], "std": [80.542, 56.702, 48.426]},
                "val":   {"mean": [143.363, 83.524, 61.958], "std": [80.542, 56.702, 48.426]},
            },
        }
        if data_name not in dataset_stats:
            raise ValueError(f"不支持的数据集: {data_name}，可选: {list(dataset_stats.keys())}")
        stats = dataset_stats[data_name]["train" if train else "val"]
        self.mean = stats["mean"]
        self.std = stats["std"]

    def __call__(self, data):
        img, msk = data
        img_normalized = (img - self.mean) / self.std
        img_normalized = ((img_normalized - np.min(img_normalized)) / (np.max(img_normalized) - np.min(img_normalized))) * 255.0
        return img_normalized, msk


def cal_params_flops(model, size, logger):
    if profile is None:
        logger.info("thop not installed, skip flops/profile calculation.")
        print("thop not installed, skip flops/profile calculation.")
        return

    input_tensor = torch.randn(1, 3, size, size, device=next(model.parameters()).device)
    flops, params = profile(model, inputs=(input_tensor,))
    total = sum(p.numel() for p in model.parameters())
    print("flops", flops / 1e9)
    print("params", params / 1e6)
    print("Total params: %.2fM" % (total / 1e6))
    logger.info(f"flops: {flops / 1e9}, params: {params / 1e6}, Total params: {total / 1e6:.4f}")


def _safe_hd95(pred, gt):
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    pred_sum = pred.sum()
    gt_sum = gt.sum()
    if pred_sum > 0 and gt_sum > 0:
        return float(metric.binary.hd95(pred, gt))
    if pred_sum == 0 and gt_sum == 0:
        return 0.0
    h, w = pred.shape[-2:]
    return float(np.sqrt(h ** 2 + w ** 2))


def _compute_case_metrics(pred, gt, threshold=0.5, skip_hd95=False):
    pred_bin = (np.asarray(pred) >= threshold).astype(np.uint8)
    gt_bin = (np.asarray(gt) >= 0.5).astype(np.uint8)

    tp = float(np.logical_and(pred_bin == 1, gt_bin == 1).sum())
    tn = float(np.logical_and(pred_bin == 0, gt_bin == 0).sum())
    fp = float(np.logical_and(pred_bin == 1, gt_bin == 0).sum())
    fn = float(np.logical_and(pred_bin == 0, gt_bin == 1).sum())

    return {
        "dice": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0,
        "miou": tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0,
        "accuracy": (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 1.0,
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 1.0,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 1.0,
        "hd95": 0.0 if skip_hd95 else _safe_hd95(pred_bin, gt_bin),
    }


def compute_segmentation_metrics(preds, gts, threshold=0.5, skip_hd95=False):
    preds = np.asarray(preds)
    gts = np.asarray(gts)

    if preds.ndim == 4 and preds.shape[1] == 1:
        preds = preds[:, 0]
    if gts.ndim == 4 and gts.shape[1] == 1:
        gts = gts[:, 0]

    case_metrics = [_compute_case_metrics(pred, gt, threshold=threshold, skip_hd95=skip_hd95) for pred, gt in zip(preds, gts)]
    if not case_metrics:
        return {"dice": 0.0, "miou": 0.0, "accuracy": 0.0, "sensitivity": 0.0, "specificity": 0.0, "hd95": 0.0}
    metric_names = case_metrics[0].keys()
    return {name: float(np.mean([case[name] for case in case_metrics])) for name in metric_names}
