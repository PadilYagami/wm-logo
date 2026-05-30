"""
extract.py
----------
Ekstrak logo dari citra watermarked.
Perbaikan: tidak ada double resize agar NCC tidak turun.

Cara pakai:
    python extract.py --input images/output/Te-gl_1_watermarked.png --checkpoint checkpoints/best.pth --asli images/input/Te-gl_1.jpg --logo-size 64
"""

import argparse
import os
import sys
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.decoder import Decoder
from utils.metrics  import psnr, ssim, ncc_logo, cetak_hasil


def load_image_tensor(path, size=192):
    tf = T.Compose([
        T.Grayscale(1),
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    return tf(Image.open(path).convert('RGB')).unsqueeze(0)


def extract(path_input, checkpoint, path_asli=None,
            path_ref=None, img_size=192, logo_size=64,
            logo_display_size=256):

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt   = torch.load(checkpoint, map_location=device)

    decoder = Decoder(logo_size=logo_size, channels=64).to(device)
    decoder.load_state_dict(ckpt['decoder'])
    decoder.eval()

    # Load langsung ke 192x192 — tidak double resize
    img_tensor = load_image_tensor(path_input, img_size).to(device)

    print(f"\n  Input WM   : {path_input}")
    print(f"  Checkpoint : epoch {ckpt.get('epoch','?')}")

    with torch.no_grad():
        logo_pred = decoder(img_tensor)
        logo_out  = torch.tanh(logo_pred)

    # Konversi ke PIL
    arr_raw  = ((logo_out[0, 0].cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    pil_raw  = Image.fromarray(arr_raw, mode='L')
    pil_big  = pil_raw.resize((logo_display_size, logo_display_size), Image.LANCZOS)

    # Simpan
    base_out      = os.path.splitext(path_input)[0]
    path_raw      = base_out + f'_extracted_logo_{logo_size}px.png'
    path_big      = base_out + '_extracted_logo_256px.png'
    pil_raw.save(path_raw)
    pil_big.save(path_big)

    print(f"\n  Logo ({logo_size}px) : {path_raw}")
    print(f"  Logo (256px): {path_big}  ← buka ini")

    # Auto-detect referensi
    if path_ref is None:
        cand = base_out + '_logo.npy'
        if os.path.exists(cand):
            path_ref = cand

    ncc_v = psnr_v = ssim_v = None

    if path_ref and os.path.exists(path_ref):
        logo_ref = torch.tensor(np.load(path_ref)).to(device)
        ncc_v    = ncc_logo(logo_ref, logo_pred[0])
        print(f"\n  NCC logo   : {ncc_v:.4f}  (target >= 0.85)")
        print(f"  Status     : {'OTENTIK ✓' if ncc_v >= 0.85 else 'PERHATIAN — di bawah 0.85'}")

        # Logo asli 256px untuk perbandingan
        ref_arr = ((np.load(path_ref)[0] + 1) * 127.5).clip(0, 255).astype(np.uint8)
        ref_pil = Image.fromarray(ref_arr, mode='L').resize(
            (logo_display_size, logo_display_size), Image.LANCZOS
        )
        path_ref_big = base_out + '_logo_asli_256px.png'
        ref_pil.save(path_ref_big)
        print(f"  Logo asli  : {path_ref_big}  ← bandingkan")

    if path_asli and os.path.exists(path_asli):
        img_asli = load_image_tensor(path_asli, img_size).to(device)
        psnr_v   = psnr(img_asli[0], img_tensor[0])
        ssim_v   = ssim(img_asli[0], img_tensor[0])
        print(f"  PSNR       : {psnr_v:.4f} dB")
        print(f"  SSIM       : {ssim_v:.6f}")

    if psnr_v and ssim_v and ncc_v:
        cetak_hasil(psnr_v, ssim_v, ncc_v)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',        required=True)
    parser.add_argument('--checkpoint',   required=True)
    parser.add_argument('--asli',         default=None)
    parser.add_argument('--ref',          default=None)
    parser.add_argument('--img-size',     type=int, default=192, dest='img_size')
    parser.add_argument('--logo-size',    type=int, default=64,  dest='logo_size')
    parser.add_argument('--display-size', type=int, default=256, dest='logo_display_size')
    args = parser.parse_args()
    extract(args.input, args.checkpoint, args.asli,
            args.ref, args.img_size, args.logo_size,
            args.logo_display_size)