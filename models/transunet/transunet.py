import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class DoubleConv(nn.Module):
    """3×3 → BN → ReLU → 3×3 → BN → ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class TransUNet(nn.Module):
    """TransUNet: ResNet-50 encoder + ViT-B/16 bottleneck + CNN decoder.

    Both ResNet-50 and ViT-B/16 are initialised from ImageNet pretrained
    weights; no separate load_from() call is needed.

    Reference: Chen et al., "TransUNet: Transformers Make Strong Encoders
    for Medical Image Segmentation", 2021.
    """

    def __init__(self, num_classes=1, input_channels=3, **kwargs):
        super().__init__()
        self.num_classes = num_classes

        # ---- ResNet-50 encoder (ImageNet pretrained) ----
        resnet = models.resnet50(weights="DEFAULT")
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1   # H/4,  256
        self.layer2 = resnet.layer2   # H/8,  512
        self.layer3 = resnet.layer3   # H/16, 1024

        # ---- ViT-B/16 bottleneck (ImageNet pretrained) ----
        vit = models.vit_b_16(weights="DEFAULT")
        self.vit_hidden = 768
        self.patch_proj = nn.Conv2d(1024, self.vit_hidden, 1)
        self.vit_blocks = vit.encoder.layers   # 12 × TransformerEncoderBlock
        self.vit_norm = vit.encoder.ln

        # Position embedding for 16×16 grid (256 patches @ H/16)
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, self.vit_hidden))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # ---- CNN decoder ----
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec3 = DoubleConv(self.vit_hidden + 512, 256)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec2 = DoubleConv(256 + 256, 128)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec1 = DoubleConv(128 + 64, 64)

        self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        # Encoder
        s0 = self.stem(x)                  # H/2, 64
        s1 = self.layer1(self.maxpool(s0)) # H/4, 256
        s2 = self.layer2(s1)               # H/8, 512
        s3 = self.layer3(s2)               # H/16, 1024

        # ViT bottleneck
        B, C, H, W = s3.shape
        tokens = self.patch_proj(s3)                       # (B, 768, H, W)
        tokens = tokens.flatten(2).transpose(1, 2)         # (B, H*W, 768)
        tokens = tokens + self.pos_embed
        for blk in self.vit_blocks:
            tokens = blk(tokens)
        tokens = self.vit_norm(tokens)
        vit_out = tokens.transpose(1, 2).view(B, self.vit_hidden, H, W)

        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(vit_out), s2], dim=1))  # 32×32
        d2 = self.dec2(torch.cat([self.up2(d3),      s1], dim=1))  # 64×64
        d1 = self.dec1(torch.cat([self.up1(d2),      s0], dim=1))  # 128×128

        out = self.out_conv(self.final_up(d1))  # 256×256
        if self.num_classes == 1:
            return torch.sigmoid(out)
        return out
