from models.csgmamba.csgmamba import CSGMamba
from models.pranet.pranet import PraNet
from models.resunet.resunet import ResUNet
from models.transunet.transunet import TransUNet
from models.unet.unet import UNet
from models.vmunetv2.vmunetv2 import VMUNetV2


def _build_umamba(model_config):
    from models.umamba.umamba import UMamba
    return UMamba(num_classes=model_config["num_classes"], input_channels=model_config["input_channels"])


def build_model(network: str, model_config: dict):
    """统一模型构建入口。后续新增对比模型时只需在这里注册。"""
    if network in ("csgmamba", "vmunet", "vmunetv2"):
        from models.csgmamba.vmamba import selective_scan_fn
        if selective_scan_fn is None:
            raise RuntimeError(
                "CSG-Mamba/VMamba requires the CUDA selective-scan extension. "
                "Install mamba-ssm (or the standalone selective_scan package) on a supported CUDA machine. "
                "On Apple Silicon, use --network unet --device mps to check the baseline pipeline."
            )
    if network == "csgmamba":
        return CSGMamba(
            num_classes=model_config["num_classes"],
            input_channels=model_config["input_channels"],
            depths=model_config["depths"],
            depths_decoder=model_config["depths_decoder"],
            drop_path_rate=model_config["drop_path_rate"],
            load_ckpt_path=model_config["load_ckpt_path"],
            guide_type=model_config["guide_type"],
            csg_kernel=model_config["csg_kernel"],
            csg_position=model_config["csg_position"],
        )
    if network == "unet":
        return UNet(num_classes=model_config["num_classes"], input_channels=model_config["input_channels"])
    if network == "resunet":
        return ResUNet(num_classes=model_config["num_classes"], input_channels=model_config["input_channels"])
    if network == "transunet":
        return TransUNet(num_classes=model_config["num_classes"], input_channels=model_config["input_channels"])
    if network == "umamba":
        return _build_umamba(model_config)
    if network == "pranet":
        return PraNet(num_classes=model_config["num_classes"], input_channels=model_config["input_channels"])
    if network == "vmunet":
        return CSGMamba(
            num_classes=model_config["num_classes"],
            input_channels=model_config["input_channels"],
            depths=model_config["depths"],
            depths_decoder=model_config["depths_decoder"],
            drop_path_rate=model_config["drop_path_rate"],
            load_ckpt_path=model_config["load_ckpt_path"],
            guide_type="none",
            csg_kernel=model_config["csg_kernel"],
            csg_position=model_config["csg_position"],
        )
    if network == "vmunetv2":
        return VMUNetV2(
            input_channels=model_config["input_channels"],
            num_classes=model_config["num_classes"],
            depths=model_config["depths"],
            depths_decoder=model_config["depths_decoder"],
            drop_path_rate=model_config["drop_path_rate"],
            load_ckpt_path=model_config["load_ckpt_path"],
        )
    raise ValueError(f"不支持的 network: {network}")
