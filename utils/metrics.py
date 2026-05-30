"""
utils/metrics.py
----------------
Metrik evaluasi sesuai jurnal Beggari et al. (2025).
Disesuaikan untuk logo watermarking.
"""

import torch
import numpy as np
from skimage import metrics as sk


def to_uint8(t: torch.Tensor) -> np.ndarray:
    """Tensor [-1,1] → numpy uint8 [0,255]."""
    arr = ((t.detach().cpu().squeeze().numpy() + 1) * 127.5)
    return arr.clip(0, 255).astype(np.uint8)


def psnr(img_orig: torch.Tensor,
         img_wm: torch.Tensor) -> float:
    """PSNR antara citra asli dan watermarked. Target >= 39.38 dB."""
    return float(sk.peak_signal_noise_ratio(
        to_uint8(img_orig), to_uint8(img_wm), data_range=255
    ))


def ssim(img_orig: torch.Tensor,
         img_wm: torch.Tensor) -> float:
    """SSIM antara citra asli dan watermarked. Target >= 0.9998."""
    return float(sk.structural_similarity(
        to_uint8(img_orig), to_uint8(img_wm), data_range=255
    ))


def ncc_logo(logo_orig: torch.Tensor,
             logo_pred: torch.Tensor) -> float:
    """
    NCC antara logo asli dan logo terekstrak.
    Persamaan (10) jurnal: NCC = sum(I*J) / sum(I^2)
    Target >= 0.85
    """
    I = logo_orig.detach().cpu().float().flatten()
    J = torch.tanh(logo_pred).detach().cpu().float().flatten()
    den = torch.sum(I ** 2)
    if den == 0:
        return 0.0
    return float(torch.sum(I * J) / den)


def cetak_hasil(psnr_v, ssim_v, ncc_v, attack='Identity'):
    print(f"\n  {'='*55}")
    print(f"  EVALUASI — CNN+STN Logo Watermarking")
    print(f"  Serangan: {attack}")
    print(f"  {'='*55}")
    print(f"  {'Metrik':<20} {'Hasil':>10}   {'Target Jurnal'}")
    print(f"  {'-'*53}")
    print(f"  {'PSNR (dB)':<20} {psnr_v:>10.4f}   >= 39.38  "
          f"{'LULUS' if psnr_v >= 39.38 else 'BELUM'}")
    print(f"  {'SSIM':<20} {ssim_v:>10.4f}   >= 0.9998 "
          f"{'LULUS' if ssim_v >= 0.9998 else 'BELUM'}")
    print(f"  {'NCC logo':<20} {ncc_v:>10.4f}   >= 0.85   "
          f"{'LULUS' if ncc_v >= 0.85 else 'BELUM'}")
    print(f"  {'='*55}")
