"""
models/encoder.py
-----------------
Encoder CNN untuk menyisipkan logo watermark ke citra medis.
Arsitektur: HiDDeN (Zhu et al., 2018) — terbukti bekerja.

Input:
    image  : (B, 1, H, W)  — citra medis grayscale [-1, 1]
    logo   : (B, 1, Lh, Lw) — logo watermark grayscale [-1, 1]

Output:
    encoded: (B, 1, H, W)  — citra watermarked [-1, 1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, logo_size: int = 32, channels: int = 64):
        """
        logo_size : ukuran logo (logo_size x logo_size piksel)
        channels  : jumlah channel internal CNN
        """
        super().__init__()
        self.logo_size = logo_size

        # Ekstrak fitur dari citra medis
        self.image_features = nn.Sequential(
            ConvBnRelu(1, channels),
            ConvBnRelu(channels, channels),
            ConvBnRelu(channels, channels),
        )

        # Ekstrak dan encode logo menjadi feature map
        self.logo_features = nn.Sequential(
            ConvBnRelu(1, channels),
            ConvBnRelu(channels, channels),
        )

        # Gabung fitur citra + logo lalu embed
        self.combine = nn.Sequential(
            ConvBnRelu(channels * 2, channels),
            ConvBnRelu(channels, channels),
            ConvBnRelu(channels, channels // 2),
            ConvBnRelu(channels // 2, channels // 4),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, image: torch.Tensor,
                logo: torch.Tensor) -> torch.Tensor:
        B, _, H, W = image.shape

        # Resize logo ke ukuran citra
        logo_resized = F.interpolate(
            logo, size=(H, W),
            mode='bilinear', align_corners=False
        )   # (B, 1, H, W)

        # Ekstrak fitur
        img_feat  = self.image_features(image)        # (B, C, H, W)
        logo_feat = self.logo_features(logo_resized)  # (B, C, H, W)

        # Gabung dan embed
        combined = torch.cat([img_feat, logo_feat], dim=1)  # (B, 2C, H, W)
        residual = self.combine(combined)                    # (B, 1, H, W)

        # Residual connection — perubahan kecil dari citra asli
        encoded = image + 0.2 * residual
        return torch.clamp(encoded, -1.0, 1.0)
