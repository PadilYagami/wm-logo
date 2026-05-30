"""
embed.py — Sisipkan logo ke citra medis
----------------------------------------
Output citra watermarked SAMA UKURAN dengan input asli.

Cara pakai:
    python embed.py --input images/input/MRI.jpg --logo images/watermark/logo.png --checkpoint checkpoints/best.pth
"""

import argparse
import os
import sys
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.encoder import Encoder
from utils.metrics  import psnr, ssim


def load_image_tensor(path, size=192):
    """Load citra → tensor (1,1,H,W) [-1,1] untuk model."""
    tf = T.Compose([
        T.Grayscale(1),
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    return tf(Image.open(path).convert('RGB')).unsqueeze(0)


def load_logo_tensor(path, size=32):
    """Load logo → tensor (1,1,Lh,Lw) [-1,1]."""
    tf = T.Compose([
        T.Grayscale(1),
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    return tf(Image.open(path).convert('RGB')).unsqueeze(0)


def embed(path_input, path_logo, checkpoint,
          img_size=192, logo_size=32, path_output=None):

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt   = torch.load(checkpoint, map_location=device)

    encoder = Encoder(logo_size=logo_size, channels=64).to(device)
    encoder.load_state_dict(ckpt['encoder'])
    encoder.eval()

    # Simpan ukuran asli citra input
    img_pil_asli = Image.open(path_input).convert('L')
    ukuran_asli  = img_pil_asli.size   # (W, H) PIL format

    # Load sebagai tensor untuk model
    img_tensor  = load_image_tensor(path_input, img_size).to(device)
    logo_tensor = load_logo_tensor(path_logo, logo_size).to(device)

    print(f"\n  Input      : {path_input}")
    print(f"  Ukuran asli: {ukuran_asli[0]}×{ukuran_asli[1]} piksel")
    print(f"  Logo       : {path_logo}  ({logo_size}×{logo_size})")
    print(f"  Checkpoint : epoch {ckpt.get('epoch','?')}, NCC={ckpt.get('best_ncc',0):.4f}")

    with torch.no_grad():
        encoded = encoder(img_tensor, logo_tensor)   # (1,1,192,192)

    # Hitung metrik pada ukuran model (192x192)
    psnr_v = psnr(img_tensor[0], encoded[0])
    ssim_v = ssim(img_tensor[0], encoded[0])
    print(f"\n  PSNR : {psnr_v:.4f} dB")
    print(f"  SSIM : {ssim_v:.6f}")

    # Konversi hasil ke PIL 192x192
    arr_192 = ((encoded[0, 0].cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    img_wm_192 = Image.fromarray(arr_192, mode='L')

    # Resize kembali ke ukuran asli input
    img_wm_asli = img_wm_192.resize(ukuran_asli, Image.LANCZOS)

    # Tentukan path output
    if path_output is None:
        base = os.path.splitext(os.path.basename(path_input))[0]
        os.makedirs('images/output', exist_ok=True)
        path_output = f"images/output/{base}_watermarked.png"

    img_wm_asli.save(path_output)
    print(f"\n  Output     : {path_output}")
    print(f"  Ukuran out : {ukuran_asli[0]}×{ukuran_asli[1]} piksel (sama dengan input)")

    # Simpan logo referensi untuk verifikasi
    base_out = os.path.splitext(path_output)[0]
    np.save(base_out + '_logo.npy', logo_tensor[0].cpu().numpy())
    print(f"  Logo ref   : {base_out}_logo.npy")
    print(f"\n  Jalankan extract.py untuk verifikasi.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Embed logo ke citra medis — output ukuran sama dengan input'
    )
    parser.add_argument('--input',      required=True,
                        help='Path citra medis input (PNG/JPG)')
    parser.add_argument('--logo',       required=True,
                        help='Path logo watermark (PNG/JPG)')
    parser.add_argument('--checkpoint', required=True,
                        help='Path checkpoint best.pth')
    parser.add_argument('--output',     default=None,
                        help='Path output (auto jika kosong)')
    parser.add_argument('--img-size',   type=int, default=192, dest='img_size',
                        help='Ukuran internal model (default 192)')
    parser.add_argument('--logo-size',  type=int, default=32,  dest='logo_size',
                        help='Ukuran logo (default 32)')
    args = parser.parse_args()
    embed(args.input, args.logo, args.checkpoint,
          args.img_size, args.logo_size, args.output)