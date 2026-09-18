"""VM-UNetV2: Vision Mamba UNet with Semantic Difference Injection decoder.

Reuses the VSSM encoder from CSG-Mamba but replaces the mirror decoder with
an SDI-based decoder that computes |enc - dec| differences for sharper boundaries.
"""

import math
import os
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_

from models.csgmamba.vmamba import (
    Final_PatchExpand2D,
    PatchEmbed2D,
    PatchExpand2D,
    PatchMerging2D,
    VSSBlock,
    VSSLayer,
)

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"


class SDI(nn.Module):
    """Semantic Difference Injection module.

    Computes |enc_feat - dec_feat|, applies depthwise-separable conv + sigmoid
    to produce an attention map, then fuses encoder and decoder features via
    multiplicative gating.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

    def forward(self, enc, dec):
        diff = torch.abs(enc - dec)
        diff = diff.permute(0, 3, 1, 2)
        attn = self.conv(diff)
        attn = attn.permute(0, 2, 3, 1)
        return enc * attn + dec * (1 - attn)


class VMUNetV2(nn.Module):
    """VM-UNetV2 with VMamba encoder and SDI decoder."""

    def __init__(
        self,
        input_channels=3,
        num_classes=1,
        depths=[2, 2, 2, 2],
        depths_decoder=[2, 2, 2, 1],
        dims=[96, 192, 384, 768],
        drop_path_rate=0.2,
        d_state=16,
        load_ckpt_path=None,
    ):
        super().__init__()
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.dims = dims

        # ---- Encoder (identical to VSSM encoder) ----
        self.patch_embed = PatchEmbed2D(
            patch_size=4, in_chans=input_channels, embed_dim=dims[0],
            norm_layer=nn.LayerNorm,
        )
        self.pos_drop = nn.Dropout(p=0.0)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=0.0,
                attn_drop=0.0,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=nn.LayerNorm,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                guide_type="none",
                csg_kernel=7,
                use_checkpoint=False,
            )
            self.layers.append(layer)

        # ---- SDI Decoder ----
        dpr_dec = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        # Stage 0: bottleneck processing (no SDI, no skip)
        self.bottleneck_blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dims[3],
                drop_path=dpr_dec[i],
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                attn_drop_rate=0.0,
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                guide_type="none",
                csg_kernel=7,
            )
            for i in range(depths_decoder[0])
        ])

        # Stage 1: upsample 8→16, SDI with layers[2] output (384-dim), then VSSBlocks
        self.up1 = PatchExpand2D(dim=dims[2], dim_scale=2, norm_layer=nn.LayerNorm)
        self.sdi1 = SDI(dims[2])
        self.dec_blocks1 = nn.ModuleList([
            VSSBlock(
                hidden_dim=dims[2],
                drop_path=dpr_dec[depths_decoder[0] + i],
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                attn_drop_rate=0.0,
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                guide_type="none",
                csg_kernel=7,
            )
            for i in range(depths_decoder[1])
        ])

        # Stage 2: upsample 16→32, SDI with layers[1] output (192-dim)
        self.up2 = PatchExpand2D(dim=dims[1], dim_scale=2, norm_layer=nn.LayerNorm)
        self.sdi2 = SDI(dims[1])
        self.dec_blocks2 = nn.ModuleList([
            VSSBlock(
                hidden_dim=dims[1],
                drop_path=dpr_dec[depths_decoder[0] + depths_decoder[1] + i],
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                attn_drop_rate=0.0,
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                guide_type="none",
                csg_kernel=7,
            )
            for i in range(depths_decoder[2])
        ])

        # Stage 3: upsample 32→64, SDI with layers[0] output (96-dim)
        self.up3 = PatchExpand2D(dim=dims[0], dim_scale=2, norm_layer=nn.LayerNorm)
        self.sdi3 = SDI(dims[0])
        self.dec_blocks3 = nn.ModuleList([
            VSSBlock(
                hidden_dim=dims[0],
                drop_path=dpr_dec[depths_decoder[0] + depths_decoder[1] + depths_decoder[2] + i],
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                attn_drop_rate=0.0,
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                guide_type="none",
                csg_kernel=7,
            )
            for i in range(depths_decoder[3])
        ])

        # Final projection
        self.final_up = Final_PatchExpand2D(dim=dims[0], dim_scale=4, norm_layer=nn.LayerNorm)
        self.final_conv = nn.Conv2d(dims[0] // 4, num_classes, 1)

        # Deep Supervision aux heads (same as CSG-Mamba)
        self.ds_head_s2 = nn.Conv2d(dims[1], num_classes, kernel_size=1)   # 32×32 dim=192
        self.ds_head_s3 = nn.Conv2d(dims[2], num_classes, kernel_size=1)   # 16×16 dim=384

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        skip_list = []
        feat = self.patch_embed(x)
        feat = self.pos_drop(feat)

        for layer in self.layers:
            skip_list.append(feat)
            feat = layer(feat)

        # Stage 0: bottleneck
        for blk in self.bottleneck_blocks:
            feat = blk(feat)

        # Stage 1: 8→16, feat at (16,16,384)
        feat = self.up1(feat)
        feat = self.sdi1(skip_list[2], feat)
        for blk in self.dec_blocks1:
            feat = blk(feat)

        if self.training:
            feat_s3 = feat  # (B, 16, 16, 384)

        # Stage 2: 16→32, feat at (32,32,192)
        feat = self.up2(feat)
        feat = self.sdi2(skip_list[1], feat)
        for blk in self.dec_blocks2:
            feat = blk(feat)

        if self.training:
            feat_s2 = feat  # (B, 32, 32, 192)

        # Stage 3: 32→64
        feat = self.up3(feat)
        feat = self.sdi3(skip_list[0], feat)
        for blk in self.dec_blocks3:
            feat = blk(feat)

        feat = self.final_up(feat)
        feat = feat.permute(0, 3, 1, 2)
        out = self.final_conv(feat)
        out_final = torch.sigmoid(out) if self.num_classes == 1 else out

        if self.training:
            f_s2 = feat_s2.permute(0, 3, 1, 2)
            out_s2 = torch.sigmoid(self.ds_head_s2(f_s2))
            out_s2 = F.interpolate(out_s2, size=out_final.shape[2:], mode="bilinear", align_corners=False)

            f_s3 = feat_s3.permute(0, 3, 1, 2)
            out_s3 = torch.sigmoid(self.ds_head_s3(f_s3))
            out_s3 = F.interpolate(out_s3, size=out_final.shape[2:], mode="bilinear", align_corners=False)

            return out_final, out_s2, out_s3

        return out_final

    def load_from(self, pretrained_path=None):
        ckpt_path = pretrained_path if pretrained_path is not None else self.load_ckpt_path
        if not ckpt_path:
            return
        if not os.path.exists(ckpt_path):
            print(f"pretrained checkpoint not found: {ckpt_path}, skip loading.")
            return

        model_checkpoint = torch.load(ckpt_path, map_location="cpu")
        pretrained_dict = model_checkpoint.get("model", model_checkpoint)

        model_dict = self.state_dict()
        matched = {}
        for k, v in pretrained_dict.items():
            if "csg" in k.lower():
                continue
            if k in model_dict and v.shape == model_dict[k].shape:
                matched[k] = v

        model_dict.update(matched)
        self.load_state_dict(model_dict)
        print(
            f"VM-UNetV2 load_from: total={len(model_dict)}, "
            f"pretrained_keys={len(pretrained_dict)}, matched={len(matched)}"
        )
