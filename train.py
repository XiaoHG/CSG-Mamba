import argparse
import copy
import inspect
import os
import sys
import warnings
from datetime import datetime
from types import SimpleNamespace

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from configs.config_setting import setting_config
from dataset.dataset import NPY_datasets
from engine import test_one_epoch, train_one_epoch, val_one_epoch
from models.builder import build_model
from utils import (
    BceDiceLoss,
    FocalTverskyDiceLoss,
    cal_params_flops,
    get_logger,
    get_optimizer,
    get_scheduler,
    log_config_info,
    set_seed,
)

warnings.filterwarnings("ignore")


class ModelEMA:
    """Exponential Moving Average — 仅 CSG-Mamba 专属使用。"""

    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            for ema_v, model_v in zip(self.ema.state_dict().values(), model.state_dict().values()):
                ema_v.copy_(self.decay * ema_v + (1.0 - self.decay) * model_v)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def resolve_path(base_dir: str, path: str | None) -> str | None:
    if not path:
        return path
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(base_dir, path))


def export_config(config_cls) -> dict:
    return {
        key: copy.deepcopy(value)
        for key, value in config_cls.__dict__.items()
        if not key.startswith("_") and not inspect.isfunction(value)
    }


def pick_default_data_path(base_dir: str, dataset_name: str) -> str:
    candidates = {
        "isic18": ["./data/ISIC/isic2018/"],
        "cvc": ["./data/CVC-ClinicDB/"],
        "kvasir": ["./data/Kvasir-SEG/"],
    }
    dataset_candidates = candidates.get(dataset_name, [])
    for candidate in dataset_candidates:
        abs_candidate = resolve_path(base_dir, candidate)
        if abs_candidate and os.path.exists(abs_candidate):
            return abs_candidate
    return resolve_path(base_dir, dataset_candidates[0])


def build_parser():
    parser = argparse.ArgumentParser(description="CSG-Mamba 训练入口")
    parser.add_argument("--network", choices=["csgmamba", "unet", "resunet", "transunet", "umamba", "pranet", "vmunet", "vmunetv2"], default=None, help="选择要训练的模型。")
    parser.add_argument("--datasets", choices=["isic18", "cvc", "kvasir"], default=None, help="实验数据集名称。")
    parser.add_argument("--data_path", type=str, default=None, help="数据集根目录，目录下需包含 train/ 和 val/。")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto", help="运行设备；auto 优先 CUDA，其次 MPS，最后 CPU。")
    parser.add_argument("--gpu_id", type=str, default=None, help="CUDA_VISIBLE_DEVICES。")
    parser.add_argument("--batch_size", type=int, default=None, help="训练批大小；MPS 默认至多 2，其他设备使用 config 默认值。")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数。")
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader 工作进程数；MPS 默认 0，其他设备使用 config 默认值。")
    parser.add_argument("--mps_memory_fraction", type=float, default=0.6, help="MPS 分配上限占 Metal 建议内存的比例，范围 (0, 1]，默认 0.6。")
    parser.add_argument("--seed", type=int, default=None, help="随机种子。")
    parser.add_argument("--work_dir", type=str, default=None, help="实验输出目录。")
    parser.add_argument("--load_ckpt_path", type=str, default=None, help="预训练权重路径。")
    parser.add_argument("--disable_pretrain", action="store_true", help="关闭预训练权重加载。")
    parser.add_argument("--guide_type", type=str, choices=["none", "csg", "csg_k3", "conv3x3", "conv7x7", "self_attn"], default=None, help="CSG-Mamba 引导模块类型。")
    parser.add_argument("--csg_kernel", type=int, choices=[3, 5, 7], default=None, help="CSG 深度卷积核大小。")
    parser.add_argument("--csg_position", type=str, choices=["encoder", "decoder", "bottleneck", "all"], default=None, help="CSG 模块插入位置。")
    parser.add_argument("--only_test_and_save_figs", type=str2bool, nargs="?", const=True, default=None, help="只测试并保存预测图。")
    parser.add_argument("--best_ckpt_path", type=str, default=None, help="仅测试模式使用的最佳权重路径。")
    parser.add_argument("--img_save_path", type=str, default=None, help="仅测试模式的图片保存目录。")
    parser.add_argument("--loss_type", type=str, choices=["bce_dice", "focal_tversky_dice"], default=None, help="损失函数类型。")
    parser.add_argument("--test_data_path", type=str, default=None, nargs="*", help="零样本泛化测试数据路径（可多个）。")
    parser.add_argument("--test_data_name", type=str, default=None, nargs="*", help="零样本测试数据集名称（与 test_data_path 一一对应）。")
    parser.add_argument("--drop_path_rate", type=float, default=None, help="DropPath rate（仅 csgmamba 生效，覆盖 config 默认值 0.2）。")
    parser.add_argument("--use_ema", action="store_true", help="启用 EMA 权重平均（仅 csgmamba 生效）。")
    return parser


def build_config(args):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_dict = export_config(setting_config)
    config = SimpleNamespace(**config_dict)
    config.device = args.device
    config.auto_batch_size = args.batch_size is None
    config.auto_num_workers = args.num_workers is None
    config.mps_memory_fraction = args.mps_memory_fraction

    if args.network is not None:
        config.network = args.network
    if args.datasets is not None:
        config.datasets = args.datasets
    if args.gpu_id is not None:
        config.gpu_id = args.gpu_id
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.epochs is not None:
        config.epochs = args.epochs
        config.T_max = args.epochs
    if args.num_workers is not None:
        config.num_workers = args.num_workers
    if args.seed is not None:
        config.seed = args.seed
    if args.only_test_and_save_figs is not None:
        config.only_test_and_save_figs = args.only_test_and_save_figs
    if args.loss_type is not None:
        config.loss_type = args.loss_type

    if args.guide_type is not None:
        config.guide_type = args.guide_type
    if args.csg_kernel is not None:
        config.csg_kernel = args.csg_kernel
    if args.csg_position is not None:
        config.csg_position = args.csg_position

    if args.data_path is not None:
        config.data_path = resolve_path(base_dir, args.data_path)
    else:
        config.data_path = pick_default_data_path(base_dir, config.datasets)

    config.model_config = copy.deepcopy(config.model_config)
    config.model_config["guide_type"] = config.guide_type
    config.model_config["csg_kernel"] = config.csg_kernel
    config.model_config["csg_position"] = config.csg_position

    # CSG-Mamba 专属 DropPath rate 覆盖（基线模型保持 config 默认值）
    if args.network in ("csgmamba", "vmunet", "vmunetv2") and args.drop_path_rate is not None:
        config.model_config["drop_path_rate"] = args.drop_path_rate
    config.use_ema = args.use_ema and args.network in ("csgmamba", "vmunet", "vmunetv2")

    load_ckpt_path = None if args.disable_pretrain else config.model_config.get("load_ckpt_path")
    if args.load_ckpt_path is not None:
        load_ckpt_path = args.load_ckpt_path
    load_ckpt_path = resolve_path(base_dir, load_ckpt_path)
    if load_ckpt_path and not os.path.exists(load_ckpt_path):
        warnings.warn(f"预训练权重不存在，将跳过加载: {load_ckpt_path}")
        load_ckpt_path = None
    # PraNet uses Res2Net-50 pretrained weights, not VMamba
    if config.network == "pranet" and not args.disable_pretrain:
        default_ckpt = os.path.join(base_dir, "pre_trained_weights", "res2net50_26w_4s-06e79181.pth")
        load_ckpt_path = default_ckpt if os.path.exists(default_ckpt) else None
    config.model_config["load_ckpt_path"] = load_ckpt_path

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.work_dir is not None:
        config.work_dir = resolve_path(base_dir, args.work_dir)
    else:
        exp_name = f"{config.network}_{config.datasets}_{config.guide_type}_{config.csg_position}_k{config.csg_kernel}_{timestamp}"
        config.work_dir = resolve_path(base_dir, os.path.join("results", exp_name))
    if not config.work_dir.endswith(os.sep):
        config.work_dir += os.sep

    if args.best_ckpt_path is not None:
        config.best_ckpt_path = resolve_path(base_dir, args.best_ckpt_path)
    else:
        config.best_ckpt_path = resolve_path(base_dir, getattr(config, "best_ckpt_path", None))
    if args.img_save_path is not None:
        config.img_save_path = resolve_path(base_dir, args.img_save_path)
    else:
        config.img_save_path = resolve_path(base_dir, getattr(config, "img_save_path", None))

    if args.test_data_path:
        config.test_data_path = [resolve_path(base_dir, p) for p in args.test_data_path]
    else:
        config.test_data_path = getattr(config, "test_data_path", [])
    if args.test_data_name:
        config.test_data_name = args.test_data_name
    else:
        config.test_data_name = getattr(config, "test_data_name", [])

    return config


def step_scheduler(config, scheduler, val_loss):
    if scheduler is None:
        return
    if config.sch == "ReduceLROnPlateau":
        scheduler.step(val_loss)
    else:
        scheduler.step()


def configure_runtime(config):
    """Resolve device and use conservative defaults for shared MPS memory."""
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    requested_device = getattr(config, "device", "auto")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this machine; use --device mps or --device cpu for baseline models.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable on this machine; use --device cpu.")
    config.device = str(device)
    config.pin_memory = device.type == "cuda"
    if device.type == "mps":
        if getattr(config, "auto_batch_size", True):
            config.batch_size = min(config.batch_size, 2)
        if getattr(config, "auto_num_workers", True):
            config.num_workers = 0
        fraction = getattr(config, "mps_memory_fraction", 0.6)
        if not 0 < fraction <= 1:
            raise ValueError("--mps_memory_fraction 必须在 (0, 1] 内，禁止使用 0 关闭内存限制。")
        config.mps_memory_fraction = fraction
        torch.mps.set_per_process_memory_fraction(fraction)
    if config.batch_size < 1 or config.num_workers < 0:
        raise ValueError("batch_size 必须大于 0，num_workers 必须大于等于 0。")
    return device


def main(config):
    device = configure_runtime(config)
    print("#----------Creating logger----------#")
    sys.path.append(config.work_dir)
    log_dir = os.path.join(config.work_dir, "log")
    checkpoint_dir = os.path.join(config.work_dir, "checkpoints")
    resume_model = os.path.join(checkpoint_dir, "latest.pth")
    outputs = os.path.join(config.work_dir, "outputs")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(outputs, exist_ok=True)

    global logger
    logger = get_logger("train", log_dir)
    global writer
    writer = SummaryWriter(os.path.join(config.work_dir, "summary"))
    log_config_info(config, logger)

    print("#----------Device init----------#")
    set_seed(config.seed)
    print(f"Using device: {device}, batch_size: {config.batch_size}, num_workers: {config.num_workers}")
    if device.type == "mps":
        print(f"MPS memory fraction: {config.mps_memory_fraction}; 内存不足时请减小 --batch_size，勿关闭内存上限。")

    print("#----------Preparing dataset----------#")
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=config.pin_memory,
        num_workers=config.num_workers,
    )
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=config.pin_memory,
        num_workers=config.num_workers,
        drop_last=False,
    )

    print("#----------Preparing model----------#")
    model = build_model(config.network, config.model_config)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if config.network in ("vmunet", "vmunetv2", "csgmamba"):
        tiny_ckpt = os.path.join(base_dir, "pre_trained_weights", "vssmtiny_dp01_ckpt_epoch_292.pth")
        if os.path.exists(tiny_ckpt):
            if hasattr(model, "load_from"):
                model.load_from(tiny_ckpt)
            print(f"[Mamba] Loaded Tiny checkpoint")
        else:
            print(f"[WARN] VMamba-Tiny not found: {tiny_ckpt}")
            print("[WARN] Download: wget <url> -O pre_trained_weights/vssmtiny_dp01_ckpt_epoch_292.pth")
            if hasattr(model, "load_from"):
                model.load_from(config.model_config.get("load_ckpt_path"))
    else:
        if hasattr(model, "load_from"):
            model.load_from(config.model_config.get("load_ckpt_path"))

    model = model.to(device)
    cal_params_flops(model, config.input_size_h, logger)

    print("#----------Preparing loss, optimizer and scheduler----------#")
    loss_type = getattr(config, "loss_type", "bce_dice")
    if loss_type == "focal_tversky_dice":
        criterion = FocalTverskyDiceLoss(alpha=0.3, beta=0.7, gamma=0.75, wt=1, wd=1)
    else:
        criterion = BceDiceLoss(wb=1, wd=1)
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    # CSG-Mamba 专属 EMA
    ema_model = ModelEMA(model, decay=0.999) if config.use_ema else None
    if ema_model is not None:
        print("[EMA] Enabled for CSG-Mamba (decay=0.999)")

    best_dice = 0
    start_epoch = 1
    best_epoch = 1
    if config.only_test_and_save_figs:
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device("cpu"))
        model.load_state_dict(checkpoint)
        config.work_dir = config.img_save_path
        os.makedirs(os.path.join(config.work_dir, "outputs"), exist_ok=True)
        inference_dataset = NPY_datasets(config.data_path, config, train=False, return_name=True)
        inference_loader = DataLoader(
            inference_dataset,
            batch_size=1,
            shuffle=False,
            pin_memory=config.pin_memory,
            num_workers=config.num_workers,
            drop_last=False,
        )
        test_one_epoch(inference_loader, model, criterion, logger, config)
        # Zero-shot evaluation
        test_data_paths = getattr(config, "test_data_path", []) or []
        test_data_names = getattr(config, "test_data_name", []) or []
        for idx, test_path in enumerate(test_data_paths):
            if not os.path.exists(test_path):
                print(f"#----------Zero-shot test path not found, skip: {test_path}----------#")
                continue
            test_name = test_data_names[idx] if idx < len(test_data_names) else os.path.basename(test_path.rstrip(os.sep))
            print(f"#----------Zero-shot testing on {test_name}----------#")
            test_dataset = NPY_datasets(test_path, config, train=False, external=True, return_name=True)
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=config.pin_memory, num_workers=config.num_workers, drop_last=False)
            test_one_epoch(test_loader, model, criterion, logger, config, test_data_name=test_name)
        return

    if os.path.exists(resume_model):
        print("#----------Resume model----------#")
        checkpoint = torch.load(resume_model, map_location=torch.device("cpu"))
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        saved_epoch = checkpoint["epoch"]
        start_epoch += saved_epoch
        best_dice = checkpoint["best_dice"]
        best_epoch = checkpoint["best_epoch"]
        loss = checkpoint["loss"]
        logger.info(
            f"resuming model from {resume_model}. resume_epoch: {saved_epoch}, "
            f"best_dice: {best_dice:.4f}, best_epoch: {best_epoch}, loss: {loss:.4f}"
        )
        del checkpoint

    step = 0
    print("#----------Training----------#")
    for epoch in range(start_epoch, config.epochs + 1):
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        step = train_one_epoch(train_loader, model, criterion, optimizer, scheduler, epoch, step, logger, config, writer, ema_model=ema_model)

        run_val = epoch == 1 or epoch % config.val_interval == 0 or epoch == config.epochs
        if run_val:
            val_loss, val_dice = val_one_epoch(val_loader, model, criterion, epoch, logger, config, ema_model=ema_model)
            if val_dice > best_dice:
                save_state = ema_model.ema.state_dict() if ema_model is not None else model.state_dict()
                torch.save(save_state, os.path.join(checkpoint_dir, "best.pth"))
                best_dice = val_dice
                best_epoch = epoch
        else:
            val_loss = 0

        step_scheduler(config, scheduler, val_loss)

        torch.save(
            {
                "epoch": epoch,
                "best_dice": best_dice,
                "best_epoch": best_epoch,
                "loss": val_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            os.path.join(checkpoint_dir, "latest.pth"),
        )

    best_path = os.path.join(checkpoint_dir, "best.pth")
    if os.path.exists(best_path):
        print("#----------Testing (in-domain)----------#")
        best_weight = torch.load(best_path, map_location=torch.device("cpu"))
        model.load_state_dict(best_weight)
        test_dataset = NPY_datasets(config.data_path, config, train=False, split="test")
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            pin_memory=config.pin_memory,
            num_workers=config.num_workers,
            drop_last=False,
        )
        test_one_epoch(test_loader, model, criterion, logger, config)
        os.rename(best_path, os.path.join(checkpoint_dir, f"best-epoch{best_epoch}-dice{best_dice:.4f}.pth"))

    test_data_paths = getattr(config, "test_data_path", []) or []
    test_data_names = getattr(config, "test_data_name", []) or []
    for idx, test_path in enumerate(test_data_paths):
        if not os.path.exists(test_path):
            print(f"#----------Zero-shot test path not found, skip: {test_path}----------#")
            continue
        test_name = test_data_names[idx] if idx < len(test_data_names) else os.path.basename(test_path.rstrip(os.sep))
        print(f"#----------Zero-shot testing on {test_name}----------#")
        test_dataset = NPY_datasets(test_path, config, train=False, external=True)
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            pin_memory=config.pin_memory,
            num_workers=config.num_workers,
            drop_last=False,
        )
        test_one_epoch(test_loader, model, criterion, logger, config, test_data_name=test_name)


if __name__ == "__main__":
    args = build_parser().parse_args()
    config = build_config(args)
    main(config)
