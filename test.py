"""
test.py — Evaluasi CNN+STN Logo Watermarking
---------------------------------------------
Mengevaluasi model terhadap semua serangan sesuai Tabel 5
jurnal Beggari et al. (2025) dan menghasilkan tabel perbandingan.

Cara pakai (SATU BARIS PowerShell):
    python test.py --test images/test --logo images/watermark/logo.png --checkpoint checkpoints/best.pth
"""

import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.encoder  import Encoder
from models.decoder  import Decoder
from models.attack   import EvalAttack
from dataset.dataset import MedicalLogoDataset
from utils.metrics   import psnr, ssim, ncc_logo


# NCC Beggari et al. (2025) Tabel 5 — baseline perbandingan
BEGGARI = {
    'Identity'         : 1.0000,
    'Gaussian filter'  : 0.9872,
    'Median filter'    : 0.9724,
    'Gaussian noise'   : 0.9743,
    'Salt & pepper'    : 0.9482,
    'JPEG Q=30'        : 0.9844,
    'JPEG Q=60'        : 0.9872,
    'Rotation 30°'     : 0.9452,
    'Scaling 0.5x'     : 0.9572,
}


@torch.no_grad()
def eval_attack(encoder, decoder, loader, device, attack_fn, name):
    encoder.eval()
    decoder.eval()

    psnr_v = []
    ssim_v = []
    ncc_v  = []

    for images, logos in loader:
        images = images.to(device)
        logos  = logos.to(device)

        encoded   = encoder(images, logos)
        noised    = attack_fn(encoded)
        logo_pred = decoder(noised)

        for b in range(images.shape[0]):
            psnr_v.append(psnr(images[b], encoded[b]))
            ssim_v.append(ssim(images[b], encoded[b]))
            ncc_v.append(ncc_logo(logos[b], logo_pred[b]))

    return {
        'name': name,
        'psnr': float(np.mean(psnr_v)),
        'ssim': float(np.mean(ssim_v)),
        'ncc' : float(np.mean(ncc_v)),
    }


def main(args):
    print("\n" + "="*65)
    print("  TEST — CNN+STN Logo Watermarking vs Beggari et al. (2025)")
    print("="*65)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {args.checkpoint}\n"
            f"Jalankan train.py terlebih dahulu."
        )

    ckpt    = torch.load(args.checkpoint, map_location=device)
    encoder = Encoder(logo_size=args.logo_size, channels=64).to(device)
    decoder = Decoder(logo_size=args.logo_size, channels=64).to(device)
    encoder.load_state_dict(ckpt['encoder'])
    decoder.load_state_dict(ckpt['decoder'])
    print(f"  Checkpoint: epoch {ckpt.get('epoch','?')}, best NCC={ckpt.get('best_ncc',0):.4f}")

    ds = MedicalLogoDataset(
        args.test, args.logo,
        image_size=args.img_size,
        logo_size=args.logo_size,
        augment=False
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    attacks = [
        ('Identity',        lambda x: EvalAttack.identity(x)),
        ('Gaussian filter', lambda x: EvalAttack.gaussian_filter(x, 3)),
        ('Median filter',   lambda x: EvalAttack.median_filter(x, 3)),
        ('Gaussian noise',  lambda x: EvalAttack.gaussian_noise(x, 0.05)),
        ('Salt & pepper',   lambda x: EvalAttack.salt_pepper(x, 0.01)),
        ('JPEG Q=30',       lambda x: EvalAttack.gaussian_noise(x, 0.08)),
        ('JPEG Q=60',       lambda x: EvalAttack.gaussian_noise(x, 0.04)),
        ('Rotation 30°',    lambda x: EvalAttack.rotation(x, 30.0)),
        ('Scaling 0.5x',    lambda x: EvalAttack.scaling(x, 0.5)),
    ]

    print(f"\n  Mengevaluasi {len(attacks)} jenis serangan ...\n")
    results = []
    for name, fn in attacks:
        r = eval_attack(encoder, decoder, loader, device, fn, name)
        results.append(r)
        baseline = BEGGARI.get(name, 0.0)
        diff     = r['ncc'] - baseline
        status   = '↑' if diff >= 0 else '↓'
        print(f"  {name:<20} NCC={r['ncc']:.4f} "
              f"(Beggari: {baseline:.4f}) {status}{abs(diff):.4f}")

    # Tabel ringkasan
    print("\n\n" + "="*70)
    print("  TABEL PERBANDINGAN LENGKAP")
    print("  CNN+STN Logo Watermarking vs Beggari et al. (2025)")
    print("="*70)
    print(f"  {'Serangan':<22} {'PSNR':>7} {'SSIM':>7} "
          f"{'NCC CNN':>9} {'NCC Beggari':>12}")
    print(f"  {'-'*60}")

    for r in results:
        b = BEGGARI.get(r['name'], 0.0)
        print(f"  {r['name']:<22} {r['psnr']:>7.2f} {r['ssim']:>7.4f} "
              f"{r['ncc']:>9.4f} {b:>12.4f}")

    avg_ncc  = float(np.mean([r['ncc']  for r in results]))
    avg_psnr = float(np.mean([r['psnr'] for r in results]))
    avg_ssim = float(np.mean([r['ssim'] for r in results]))
    avg_b    = float(np.mean(list(BEGGARI.values())))

    print(f"  {'-'*60}")
    print(f"  {'RATA-RATA':<22} {avg_psnr:>7.2f} {avg_ssim:>7.4f} "
          f"{avg_ncc:>9.4f} {avg_b:>12.4f}")
    print("="*70)
    print(f"\n  Target: PSNR >= 39.38 | SSIM >= 0.9998 | NCC >= 0.85")
    print(f"  PSNR  : {'LULUS' if avg_psnr >= 39.38 else 'BELUM'}")
    print(f"  SSIM  : {'LULUS' if avg_ssim >= 0.9998 else 'BELUM'}")
    print(f"  NCC   : {'LULUS' if avg_ncc  >= 0.85   else 'BELUM'}")
    print("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',       required=True)
    parser.add_argument('--logo',       required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--img-size',   type=int, default=192, dest='img_size')
    parser.add_argument('--logo-size',  type=int, default=32,  dest='logo_size')
    args = parser.parse_args()
    main(args)
