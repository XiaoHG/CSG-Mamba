import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Two 3x3 convs with residual connection."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.skip(x)
        out = self.conv(x)
        out += identity
        return self.relu(out)


class ResUNet(nn.Module):
    """ResUNet: U-Net with residual blocks replacing plain double-conv blocks.

    Reference: Zhang et al., "Road Extraction by Deep Residual U-Net", IEEE GRSL 2018.
    """

    def __init__(self, input_channels=3, num_classes=1, **kwargs):
        super().__init__()
        self.num_classes = num_classes

        self.pool = nn.MaxPool2d(2)

        # Encoder
        self.enc1 = nn.Sequential(
            ResidualBlock(input_channels, 64),
            ResidualBlock(64, 64),
        )
        self.enc2 = nn.Sequential(
            ResidualBlock(64, 128),
            ResidualBlock(128, 128),
        )
        self.enc3 = nn.Sequential(
            ResidualBlock(128, 256),
            ResidualBlock(256, 256),
        )
        self.enc4 = nn.Sequential(
            ResidualBlock(256, 512),
            ResidualBlock(512, 512),
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock(512, 1024),
            ResidualBlock(1024, 1024),
        )

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = nn.Sequential(
            ResidualBlock(1024, 512),
            ResidualBlock(512, 512),
        )
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = nn.Sequential(
            ResidualBlock(512, 256),
            ResidualBlock(256, 256),
        )
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = nn.Sequential(
            ResidualBlock(256, 128),
            ResidualBlock(128, 128),
        )
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = nn.Sequential(
            ResidualBlock(128, 64),
            ResidualBlock(64, 64),
        )

        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        out = self.out_conv(d1)
        if self.num_classes == 1:
            return torch.sigmoid(out)
        return out
