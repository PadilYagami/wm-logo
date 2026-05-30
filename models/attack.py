"""
models/attack.py
----------------
STN Attack Layer untuk training watermarking logo.
Semua serangan differentiable agar gradient mengalir ke encoder+decoder.
Serangan sesuai Tabel 5 jurnal Beggari et al. (2025).
"""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.filters as KF


class AttackLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.epoch     = 0
        self.max_epoch = 100

    def set_epoch(self, epoch: int, total_epochs: int = 100):
        self.epoch     = epoch
        self.max_epoch = total_epochs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Curriculum: 30 epoch pertama pakai identity lebih sering
        progress = min(self.epoch / max(self.max_epoch * 0.4, 1), 1.0)
        p_id     = max(0.5 * (1.0 - progress), 0.1)

        choices  = ['identity', 'gaussian', 'jpeg', 'dropout', 'rotation', 'scale']
        weights  = [
            p_id,
            0.2 * (1 - p_id),
            0.2 * (1 - p_id),
            0.2 * (1 - p_id),
            0.2 * (1 - p_id),
            0.2 * (1 - p_id),
        ]
        attack = random.choices(choices, weights=weights, k=1)[0]

        if attack == 'gaussian':
            std  = random.uniform(0.01, 0.05)
            return torch.clamp(x + torch.randn_like(x) * std, -1, 1)

        elif attack == 'jpeg':
            noise = torch.randn_like(x) * random.uniform(0.02, 0.08)
            return torch.clamp(x + noise, -1, 1)

        elif attack == 'dropout':
            mask = torch.bernoulli(
                torch.ones_like(x) * random.uniform(0.85, 0.95)
            )
            return x * mask

        elif attack == 'rotation':
            angle = random.uniform(-20, 20)
            rad   = torch.tensor(angle * 3.14159265 / 180.0)
            cos_a = torch.cos(rad).to(x.device)
            sin_a = torch.sin(rad).to(x.device)
            B     = x.shape[0]
            M     = torch.zeros(B, 2, 3, device=x.device)
            M[:, 0, 0] =  cos_a
            M[:, 0, 1] =  sin_a
            M[:, 1, 0] = -sin_a
            M[:, 1, 1] =  cos_a
            grid  = F.affine_grid(M, x.shape, align_corners=False)
            return F.grid_sample(x, grid, align_corners=False,
                                 padding_mode='reflection')

        elif attack == 'scale':
            factor  = random.uniform(0.8, 1.2)
            H, W    = x.shape[2], x.shape[3]
            scaled  = F.interpolate(x, scale_factor=factor,
                                    mode='bilinear', align_corners=False)
            return F.interpolate(scaled, size=(H, W),
                                 mode='bilinear', align_corners=False)

        else:
            return x  # identity


class EvalAttack:
    """Serangan untuk evaluasi (tidak perlu differentiable)."""

    @staticmethod
    def identity(x):
        return x

    @staticmethod
    def gaussian_noise(x, std=0.05):
        return torch.clamp(x + torch.randn_like(x) * std, -1, 1)

    @staticmethod
    def gaussian_filter(x, ks=3):
        return KF.gaussian_blur2d(x, (ks, ks), (1.0, 1.0))

    @staticmethod
    def median_filter(x, ks=3):
        return KF.median_blur(x, (ks, ks))

    @staticmethod
    def salt_pepper(x, d=0.01):
        n = x.clone()
        m = torch.rand_like(x)
        n[m < d / 2]     = -1.0
        n[m > 1 - d / 2] =  1.0
        return n

    @staticmethod
    def rotation(x, angle=30.0):
        B   = x.shape[0]
        rad = torch.tensor(angle * 3.14159265 / 180.0)
        cos_a = torch.cos(rad).to(x.device)
        sin_a = torch.sin(rad).to(x.device)
        M     = torch.zeros(B, 2, 3, device=x.device)
        M[:, 0, 0] =  cos_a
        M[:, 0, 1] =  sin_a
        M[:, 1, 0] = -sin_a
        M[:, 1, 1] =  cos_a
        grid  = F.affine_grid(M, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False,
                             padding_mode='reflection')

    @staticmethod
    def scaling(x, factor=0.5):
        H, W   = x.shape[2], x.shape[3]
        scaled = F.interpolate(x, scale_factor=factor,
                               mode='bilinear', align_corners=False)
        return F.interpolate(scaled, size=(H, W),
                             mode='bilinear', align_corners=False)
