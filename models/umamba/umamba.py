import torch
import torch.nn as nn

# U-Mamba uses the standard 1D Mamba block from mamba_ssm for bottleneck
# sequence modelling, distinct from the 2D-selective-scan used by vmamba.py.
try:
    from mamba_ssm import Mamba
except ImportError:
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError:
        Mamba = None


# ---------------------------------------------------------------------------
# Residual CNN Block
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    """Two 3x3 convs + identity skip (1x1 proj if dims differ)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.act(out)


# ---------------------------------------------------------------------------
# Mamba Bottleneck Wrapper (1D sequence modelling)
# ---------------------------------------------------------------------------

class MambaBlock(nn.Module):
    """LayerNorm + Mamba + residual, operating on (B, L, D) sequences."""

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "mamba_ssm.Mamba is required for U-Mamba but not found. "
                "Install it via: pip install mamba-ssm"
            )
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        return x + self.mamba(self.norm(x))


class MambaBottleneck(nn.Module):
    """Stack of Mamba blocks that processes a 2D feature map as a 1D sequence."""

    def __init__(self, dim, num_blocks=12, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.blocks = nn.ModuleList([MambaBlock(dim, d_state, d_conv, expand) for _ in range(num_blocks)])

    def forward(self, x):
        # x: (B, C, H, W) -> flatten to (B, H*W, C) for 1D Mamba
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, L, C)
        for blk in self.blocks:
            x = blk(x)
        x = x.transpose(1, 2).view(B, C, H, W)  # back to (B, C, H, W)
        return x


# ---------------------------------------------------------------------------
# U-Mamba 主模型
# ---------------------------------------------------------------------------

class UMamba(nn.Module):
    """U-Mamba: CNN encoder-decoder with Mamba bottleneck.

    Reference: Ma et al., "U-Mamba: Enhancing Long-range Dependency for
    Biomedical Image Segmentation", 2024.

    Implements the U-Mamba_Bot variant: Mamba blocks are placed only at the
    deepest bottleneck, while encoder/decoder use standard residual CNN blocks.
    """

    def __init__(self, input_channels=3, num_classes=1,
                 mamba_blocks=12, **kwargs):
        super().__init__()
        self.num_classes = num_classes

        # ---- Stem ----
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 64, 7, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # ---- Encoder ----
        enc_chs = [64, 128, 256, 512]
        self.enc_stages = nn.ModuleList()
        self.down_convs = nn.ModuleList()

        in_ch = 64
        for out_ch in enc_chs:
            stage = nn.Sequential(
                ResBlock(in_ch, out_ch),
                ResBlock(out_ch, out_ch),
            )
            self.enc_stages.append(stage)
            in_ch = out_ch
            # Downsample (except after last stage)
            self.down_convs.append(
                nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1, bias=False)
            )

        # ---- Bottleneck ----
        bottleneck_dim = enc_chs[-1]  # 512
        self.bottleneck = nn.Sequential(
            ResBlock(bottleneck_dim, bottleneck_dim),
            ResBlock(bottleneck_dim, bottleneck_dim),
        )
        self.mamba = MambaBottleneck(dim=bottleneck_dim, num_blocks=mamba_blocks)

        # ---- Decoder ----
        dec_chs = [512, 256, 128, 64]
        self.up_convs = nn.ModuleList()
        self.dec_stages = nn.ModuleList()

        for dec_ch in dec_chs:
            # Upsample: halve channels, double spatial dims
            self.up_convs.append(
                nn.ConvTranspose2d(in_ch, dec_ch, 2, stride=2, bias=False)
            )
            in_ch = dec_ch

        # Each decoder stage receives concat(upsampled, skip) -> 2*dec_ch channels
        for i, dec_ch in enumerate(dec_chs):
            concat_ch = dec_ch * 2
            stage = nn.Sequential(
                ResBlock(concat_ch, dec_ch),
                ResBlock(dec_ch, dec_ch),
            )
            self.dec_stages.append(stage)

        self.out_conv = nn.Conv2d(dec_chs[-1], num_classes, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # Stem
        x = self.stem(x)  # (B, 64, 256, 256)

        # Encoder
        skips = []
        for i, (stage, down) in enumerate(zip(self.enc_stages, self.down_convs)):
            x = stage(x)
            skips.append(x)
            x = down(x)

        # Bottleneck (CNN residual + Mamba)
        x = self.bottleneck(x)
        x = self.mamba(x)

        # Decoder
        for i, (up, stage) in enumerate(zip(self.up_convs, self.dec_stages)):
            x = up(x)
            skip = skips[-i - 1]
            x = torch.cat([x, skip], dim=1)
            x = stage(x)

        out = self.out_conv(x)
        if self.num_classes == 1:
            return torch.sigmoid(out)
        return out
