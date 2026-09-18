import os

import torch
import torch.nn.functional as F
from torch import nn

from .vmamba import VSSM


class CSGMamba(nn.Module):
    """CSG-Mamba 主模型。
    """

    def __init__(
        self,
        input_channels=3,
        num_classes=1,
        depths=[2, 2, 9, 2],
        depths_decoder=[2, 9, 2, 2],
        drop_path_rate=0.2,
        load_ckpt_path=None,
        guide_type="none",
        csg_kernel=7,
        csg_position="all",
    ):
        super().__init__()
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        self.use_ds = True

        self.backbone = VSSM(
            in_chans=input_channels,
            num_classes=num_classes,
            depths=depths,
            depths_decoder=depths_decoder,
            drop_path_rate=drop_path_rate,
            guide_type=guide_type,
            csg_kernel=csg_kernel,
            csg_position=csg_position,
        )

        if self.use_ds:
            # 深度监督辅助头，分别接 layers_up[1] 和 layers_up[2] 输出
            self.ds_head_s2 = nn.Conv2d(192, num_classes, kernel_size=1)   # layers_up[2]: 32×32 dim=192
            self.ds_head_s3 = nn.Conv2d(384, num_classes, kernel_size=1)   # layers_up[1]: 16×16 dim=384

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        feat, skip_list = self.backbone.forward_features(x)

        if self.use_ds and self.training:
            feat_s2 = None
            feat_s3 = None
            for inx, layer_up in enumerate(self.backbone.layers_up):
                if inx == 0:
                    feat = layer_up(feat)
                else:
                    feat = layer_up(feat + skip_list[-inx])
                if inx == 1:
                    feat_s3 = feat  # (B, 16, 16, 384)
                elif inx == 2:
                    feat_s2 = feat  # (B, 32, 32, 192)

            feat = self.backbone.final_up(feat)
            feat = feat.permute(0, 3, 1, 2)
            out_final = self.backbone.final_conv(feat)
            out_final_s = torch.sigmoid(out_final)

            f_s2 = feat_s2.permute(0, 3, 1, 2)
            out_s2 = torch.sigmoid(self.ds_head_s2(f_s2))
            out_s2 = F.interpolate(out_s2, size=out_final_s.shape[2:], mode="bilinear", align_corners=False)

            f_s3 = feat_s3.permute(0, 3, 1, 2)
            out_s3 = torch.sigmoid(self.ds_head_s3(f_s3))
            out_s3 = F.interpolate(out_s3, size=out_final_s.shape[2:], mode="bilinear", align_corners=False)

            return out_final_s, out_s2, out_s3
        else:
            feat = self.backbone.forward_features_up(feat, skip_list)
            feat = self.backbone.forward_final(feat)
            if self.num_classes == 1:
                return torch.sigmoid(feat)
            return feat

    def load_from(self, pretrained_path=None):
        ckpt_path = pretrained_path if pretrained_path is not None else self.load_ckpt_path
        if not ckpt_path:
            return
        if not os.path.exists(ckpt_path):
            print(f"pretrained checkpoint not found: {ckpt_path}, skip loading.")
            return

        model_checkpoint = torch.load(ckpt_path, map_location="cpu")
        pretrained_dict = model_checkpoint["model"]

        model_dict = self.backbone.state_dict()
        
        matched_encoder = {}
        for k, v in pretrained_dict.items():
            if "csg" in k.lower():
                continue
            if k in model_dict:
                matched_encoder[k] = v
        model_dict.update(matched_encoder)
        print(
            "Total model_dict: {}, Total pretrained_dict: {}, update: {}".format(
                len(model_dict), len(pretrained_dict), len(matched_encoder)
            )
        )
        self.backbone.load_state_dict(model_dict)

        not_loaded_keys = [key for key in pretrained_dict if key not in matched_encoder]
        print("Not loaded keys:", not_loaded_keys)
        print("encoder loaded finished!")

        decoder_pretrained = {}
        for key, value in pretrained_dict.items():
            if "csg" in key.lower():
                continue
            if "layers.0" in key:
                decoder_pretrained[key.replace("layers.0", "layers_up.3")] = value
            elif "layers.1" in key:
                decoder_pretrained[key.replace("layers.1", "layers_up.2")] = value
            elif "layers.2" in key:
                decoder_pretrained[key.replace("layers.2", "layers_up.1")] = value
            elif "layers.3" in key:
                decoder_pretrained[key.replace("layers.3", "layers_up.0")] = value

        model_dict = self.backbone.state_dict()
        matched_decoder = {key: value for key, value in decoder_pretrained.items() if key in model_dict}
        model_dict.update(matched_decoder)
        print(
            "Total model_dict: {}, Total pretrained_dict: {}, update: {}".format(
                len(model_dict), len(decoder_pretrained), len(matched_decoder)
            )
        )
        self.backbone.load_state_dict(model_dict)

        not_loaded_keys = [key for key in decoder_pretrained if key not in matched_decoder]
        print("Not loaded keys:", not_loaded_keys)
        print("decoder loaded finished!")