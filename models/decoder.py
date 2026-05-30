"""
models/decoder.py
-----------------
Decoder CNN untuk mengekstrak logo watermark dari citra watermarked.

Input:
    noised_image: (B, 1, H, W) — citra watermarked (mungkin sudah diserang)

Output:
    logo_pred   : (B, 1, Lh, Lw) — logo yang diekstrak (logits, sebelum sigmoid)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3,
                 stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel,
                      stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, logo_size: int = 32, channels: int = 64):
        super().__init__()
        self.logo_size = logo_size

        # Feature extraction dengan downsampling bertahap
        self.features = nn.Sequential(
            ConvBnRelu(1, channels),
            ConvBnRelu(channels, channels),
            ConvBnRelu(channels, channels, stride=2),   # /2
            ConvBnRelu(channels, channels * 2),
            ConvBnRelu(channels * 2, channels * 2),
            ConvBnRelu(channels * 2, channels * 2, stride=2),  # /4
            ConvBnRelu(channels * 2, channels * 4),
            ConvBnRelu(channels * 4, channels * 4),
        )

        # Rekonstruksi logo dari fitur
        self.reconstruct = nn.Sequential(
            nn.ConvTranspose2d(channels * 4, channels * 2,
                               kernel_size=4, stride=2, padding=1),  # x2
            nn.BatchNorm2d(channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(channels * 2, channels,
                               kernel_size=4, stride=2, padding=1),  # x4
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, kernel_size=1),
        )

    def forward(self, noised_image: torch.Tensor) -> torch.Tensor:
        feat      = self.features(noised_image)     # (B, C*4, H/4, W/4)
        logo_pred = self.reconstruct(feat)          # (B, 1, H, W)

        # Resize ke ukuran logo target
        logo_pred = F.interpolate(
            logo_pred, size=(self.logo_size, self.logo_size),
            mode='bilinear', align_corners=False
        )   # (B, 1, logo_size, logo_size)

        return logo_pred
