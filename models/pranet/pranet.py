import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Res2Net-50 backbone
# ---------------------------------------------------------------------------

class Bottle2neck(nn.Module):
    """Res2Net bottleneck: splits 3×3 conv into scale hierarchical groups."""

    expansion = 4

    def __init__(self, inplanes, planes, baseWidth=26, scale=4, stride=1, downsample=None):
        super().__init__()
        width = int(planes * (baseWidth / 64.0))
        self.scale = scale
        self.width = width

        self.conv1 = nn.Conv2d(inplanes, width * scale, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(scale - 1):
            # Only the first group's 3×3 applies spatial reduction
            s = stride if i == 0 else 1
            self.convs.append(nn.Conv2d(width, width, 3, stride=s, padding=1, bias=False))
            self.bns.append(nn.BatchNorm2d(width))

        self.conv3 = nn.Conv2d(width * scale, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, 1)

        out_sp = []
        for i in range(self.scale):
            if i == 0:
                sp = spx[i]
            else:
                # spx[i] originates from the non-strided 1×1 conv output (H×W).
                # When stride > 1, reduce it via avg_pool to match out_sp[-1].
                sp = spx[i]
                if self.stride > 1 and sp.shape[-2:] != out_sp[-1].shape[-2:]:
                    sp = F.avg_pool2d(sp, self.stride, self.stride)
                sp = sp + out_sp[-1]

            if i < self.scale - 1:
                sp = self.convs[i](sp)
                sp = self.relu(self.bns[i](sp))
            out_sp.append(sp)

        out = torch.cat(out_sp, dim=1)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        return self.relu(out + residual)


class Res2Net(nn.Module):
    """Res2Net-50 (baseWidth=26, scale=4) — feature extraction backbone."""

    def __init__(self, layers=(3, 4, 6, 3), baseWidth=26, scale=4):
        super().__init__()
        self.inplanes = 64
        self.baseWidth = baseWidth
        self.scale = scale

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottle2neck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * Bottle2neck.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * Bottle2neck.expansion),
            )

        layer = [Bottle2neck(self.inplanes, planes, self.baseWidth, self.scale, stride, downsample)]
        self.inplanes = planes * Bottle2neck.expansion
        for _ in range(1, blocks):
            layer.append(Bottle2neck(self.inplanes, planes, self.baseWidth, self.scale))
        return nn.Sequential(*layer)


# ---------------------------------------------------------------------------
# PraNet decoder modules (unchanged)
# ---------------------------------------------------------------------------

class PartialDecoder(nn.Module):
    """Parallel Partial Decoder: fuses f3, f4, f5."""

    def __init__(self, channels=(512, 1024, 2048)):
        super().__init__()
        self.conv3 = nn.Sequential(nn.Conv2d(channels[0], 64, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.conv4 = nn.Sequential(nn.Conv2d(channels[1], 64, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.conv5 = nn.Sequential(nn.Conv2d(channels[2], 64, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.cat_conv = nn.Sequential(
            nn.Conv2d(192, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
        )
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, f3, f4, f5):
        sz = f3.shape[2:]
        f5_up = F.interpolate(self.conv5(f5), size=sz, mode="bilinear", align_corners=True)
        f4_up = F.interpolate(self.conv4(f4), size=sz, mode="bilinear", align_corners=True)
        f3_p = self.conv3(f3)
        feat = self.cat_conv(torch.cat([f3_p, f4_up, f5_up], dim=1))
        return self.out(feat), feat


class ReverseAttention(nn.Module):
    """Reverse Attention: (1 - sigmoid(prev_pred)) gates the skip feature."""

    def __init__(self, skip_ch, mid_ch=64):
        super().__init__()
        self.skip_conv = nn.Sequential(
            nn.Conv2d(skip_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(True))
        self.pred_conv = nn.Sequential(
            nn.Conv2d(1, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(True))
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 2, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(True))
        self.out = nn.Conv2d(mid_ch, 1, 1)

    def forward(self, skip_feat, prev_pred):
        rev = -1 * torch.sigmoid(prev_pred) + 1
        fused = self.fuse(torch.cat([self.skip_conv(skip_feat), self.pred_conv(rev)], dim=1))
        return self.out(fused)


# ---------------------------------------------------------------------------
# PraNet
# ---------------------------------------------------------------------------

class PraNet(nn.Module):
    """PraNet: Parallel Reverse Attention Network for Polyp Segmentation.

    Reference: Fan et al., MICCAI 2020.
    Backbone: Res2Net-50 (baseWidth=26, scale=4) with ImageNet pretrained weights.
    """

    def __init__(self, num_classes=1, input_channels=3, **kwargs):
        super().__init__()
        self.num_classes = num_classes

        self.encoder = Res2Net()

        self.ppd = PartialDecoder(channels=(512, 1024, 2048))
        self.ra1 = ReverseAttention(skip_ch=256)
        self.ra2 = ReverseAttention(skip_ch=64)

    def load_from(self, pretrained_path=None):
        """Load ImageNet pretrained Res2Net-50 weights.

        Args:
            pretrained_path: Path to .pth file. If None, skip loading.
        """
        if pretrained_path is None:
            print("[PraNet] pretrained_path is None, training from scratch.")
            return

        ckpt_path = pretrained_path
        if not os.path.exists(ckpt_path):
            print(f"[PraNet] pretrained weights not found at {ckpt_path}, training from scratch.")
            return

        pretrained = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model_dict = self.encoder.state_dict()
        # Only load backbone keys (strip 'fc' classifier head)
        matched = {k: v for k, v in pretrained.items() if k in model_dict}
        model_dict.update(matched)
        self.encoder.load_state_dict(model_dict)
        print(f"[PraNet] loaded {len(matched)} Res2Net-50 pretrained parameters "
              f"(skipped {len(pretrained) - len(matched)} classifier keys)")

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        # Encoder
        f1 = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))  # H/2, 64
        f2 = self.encoder.layer1(self.encoder.maxpool(f1))                # H/4, 256
        f3 = self.encoder.layer2(f2)                                       # H/8, 512
        f4 = self.encoder.layer3(f3)                                       # H/16, 1024
        f5 = self.encoder.layer4(f4)                                       # H/32, 2048

        # Decoder
        s3, _ = self.ppd(f3, f4, f5)
        s3_up = F.interpolate(s3, size=f2.shape[2:], mode="bilinear", align_corners=True)
        s2 = self.ra1(f2, s3_up)
        s2_up = F.interpolate(s2, size=f1.shape[2:], mode="bilinear", align_corners=True)
        s1 = self.ra2(f1, s2_up)

        out_size = x.shape[2:]
        s1_out = F.interpolate(s1, size=out_size, mode="bilinear", align_corners=True)

        if self.training:
            s2_out = F.interpolate(s2, size=out_size, mode="bilinear", align_corners=True)
            s3_out = F.interpolate(s3, size=out_size, mode="bilinear", align_corners=True)
            return (torch.sigmoid(s1_out), torch.sigmoid(s2_out), torch.sigmoid(s3_out))

        if self.num_classes == 1:
            return torch.sigmoid(s1_out)
        return s1_out
