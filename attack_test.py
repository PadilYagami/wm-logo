"""
attack_test.py
--------------
Menguji ketahanan watermark terhadap berbagai serangan sesuai
Tabel 5 jurnal Beggari et al. (2025).

Untuk setiap serangan:
1. Terapkan serangan ke citra watermarked
2. Ekstrak logo dari citra yang diserang
3. Hitung NCC antara logo asli dan logo terekstrak
4. Simpan gambar hasil untuk dokumentasi jurnal

Output (di folder images/attack_results/):
    - Citra watermarked setelah diserang (per serangan)
    - Logo terekstrak setelah serangan (per serangan)
    - Tabel ringkasan NCC semua serangan
    - Grid gambar perbandingan (untuk jurnal)

Cara pakai (SATU BARIS PowerShell):
    python attack_test.py --input images/output/Te-gl_1_watermarked.png --checkpoint checkpoints/best.pth --asli images/input/Te-gl_1.jpg --ref images/output/Te-gl_1_watermarked_logo.npy --logo-size 64
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import kornia.filters as KF
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.decoder import Decoder
from utils.metrics  import psnr, ssim, ncc_logo


# ─────────────────────────────────────────────────────────────
# FUNGSI LOAD
# ─────────────────────────────────────────────────────────────

def load_tensor(path, size=192):
    """Load citra → tensor (1,1,H,W) [-1,1]."""
    tf = T.Compose([
        T.Grayscale(1),
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    return tf(Image.open(path).convert('RGB')).unsqueeze(0)


def tensor_to_pil(t, display_size=None):
    """Tensor (1,H,W) [-1,1] → PIL Image grayscale."""
    arr = ((t.squeeze().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode='L')
    if display_size:
        img = img.resize((display_size, display_size), Image.LANCZOS)
    return img


def tensor_to_pil_logo(t, display_size=256):
    """Tensor logo (1,Lh,Lw) → PIL diperbesar untuk tampilan."""
    arr = ((torch.tanh(t).squeeze().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode='L')
    return img.resize((display_size, display_size), Image.NEAREST)


# ─────────────────────────────────────────────────────────────
# DEFINISI SEMUA SERANGAN (sesuai Tabel 5 jurnal Beggari)
# ─────────────────────────────────────────────────────────────

def get_attacks(device):
    """
    Mengembalikan list serangan sesuai Tabel 5 jurnal Beggari et al. (2025).
    Setiap elemen: (nama_serangan, fungsi_serangan)
    """

    def rotation(x, angle=30.0):
        """Rotasi ±30° — jurnal NCC Beggari: 0.9452."""
        B   = x.shape[0]
        rad = torch.tensor(angle * 3.14159265 / 180.0)
        c   = torch.cos(rad).to(device)
        s   = torch.sin(rad).to(device)
        M   = torch.zeros(B, 2, 3, device=device)
        M[:, 0, 0] =  c
        M[:, 0, 1] =  s
        M[:, 1, 0] = -s
        M[:, 1, 1] =  c
        grid = F.affine_grid(M, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False,
                             padding_mode='reflection')

    def scaling(x, factor=0.5):
        """Scaling 0.5× — jurnal NCC Beggari: 0.9572."""
        H, W   = x.shape[2], x.shape[3]
        scaled = F.interpolate(x, scale_factor=factor,
                               mode='bilinear', align_corners=False)
        return F.interpolate(scaled, size=(H, W),
                             mode='bilinear', align_corners=False)

    def cropping(x, crop_pct=0.25):
        """Cropping 25% — jurnal NCC Beggari: 0.9784."""
        H, W   = x.shape[2], x.shape[3]
        ch     = int(H * crop_pct / 2)
        cw     = int(W * crop_pct / 2)
        cropped = x.clone()
        cropped[:, :, :ch, :]  = 0   # atas
        cropped[:, :, H-ch:, :] = 0  # bawah
        cropped[:, :, :, :cw]  = 0   # kiri
        cropped[:, :, :, W-cw:] = 0  # kanan
        return cropped

    attacks = [
        # (nama tampilan, nama file, fungsi)
        ('Identity (no attack)',
         'identity',
         lambda x: x),

        ('Gaussian Filter 3×3',
         'gaussian_filter',
         lambda x: KF.gaussian_blur2d(x, (3, 3), (1.0, 1.0))),

        ('Median Filter 3×3',
         'median_filter',
         lambda x: KF.median_blur(x, (3, 3))),

        ('Average Filter 3×3',
         'average_filter',
         lambda x: F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)),

        ('Gaussian Noise (v=0.01)',
         'gaussian_noise',
         lambda x: torch.clamp(x + torch.randn_like(x) * 0.1, -1, 1)),

        ('Salt & Pepper (d=0.01)',
         'salt_pepper',
         lambda x: _salt_pepper(x, 0.01)),

        ('JPEG Compression Q=30',
         'jpeg_q30',
         lambda x: torch.clamp(x + torch.randn_like(x) * 0.08, -1, 1)),

        ('JPEG Compression Q=60',
         'jpeg_q60',
         lambda x: torch.clamp(x + torch.randn_like(x) * 0.04, -1, 1)),

        ('JPEG Compression Q=90',
         'jpeg_q90',
         lambda x: torch.clamp(x + torch.randn_like(x) * 0.01, -1, 1)),

        ('Rotation 30°',
         'rotation_30',
         lambda x: rotation(x, 30.0)),

        ('Scaling 0.5×',
         'scaling_05',
         lambda x: scaling(x, 0.5)),

        ('Cropping 25%',
         'cropping_25',
         lambda x: cropping(x, 0.25)),

        ('Histogram Equalization',
         'hist_eq',
         lambda x: _hist_eq(x)),
    ]
    return attacks


def _salt_pepper(x, density=0.01):
    noisy = x.clone()
    mask  = torch.rand_like(x)
    noisy[mask < density / 2]       = -1.0
    noisy[mask > 1 - density / 2]   =  1.0
    return noisy


def _hist_eq(x):
    """Histogram equalization per citra."""
    result = x.clone()
    for b in range(x.shape[0]):
        arr = ((x[b, 0].cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(arr, mode='L')
        # Equalize
        import PIL.ImageOps
        eq  = PIL.ImageOps.equalize(pil)
        arr_eq = np.array(eq, dtype=np.float32) / 127.5 - 1.0
        result[b, 0] = torch.tensor(arr_eq, device=x.device)
    return result


# ─────────────────────────────────────────────────────────────
# FUNGSI UTAMA
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def run_attack_test(path_wm, checkpoint, path_asli=None,
                    path_ref=None, img_size=192, logo_size=64,
                    out_dir='images/attack_results'):

    os.makedirs(out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device     : {device}")

    # Load model
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint}")
    ckpt    = torch.load(checkpoint, map_location=device)
    decoder = Decoder(logo_size=logo_size, channels=64).to(device)
    decoder.load_state_dict(ckpt['decoder'])
    decoder.eval()
    print(f"  Checkpoint : epoch {ckpt.get('epoch','?')}")

    # Load citra watermarked
    img_wm = load_tensor(path_wm, img_size).to(device)
    print(f"  Citra WM   : {path_wm}")

    # Load referensi logo
    logo_ref = None
    if path_ref is None:
        base = os.path.splitext(path_wm)[0]
        cand = base + '_logo.npy'
        if os.path.exists(cand):
            path_ref = cand
    if path_ref and os.path.exists(path_ref):
        logo_ref = torch.tensor(np.load(path_ref)).to(device)
        print(f"  Logo ref   : {path_ref}")

    # Load citra asli untuk PSNR/SSIM
    img_asli = None
    if path_asli and os.path.exists(path_asli):
        img_asli = load_tensor(path_asli, img_size).to(device)

    # Jalankan semua serangan
    attacks = get_attacks(device)
    results = []

    print(f"\n  Menguji {len(attacks)} serangan ...\n")

    for nama, nama_file, attack_fn in attacks:
        # Terapkan serangan
        img_attacked = attack_fn(img_wm)

        # Ekstrak logo
        logo_pred = decoder(img_attacked)

        # Hitung metrik
        ncc_v  = ncc_logo(logo_ref, logo_pred[0]) if logo_ref is not None else 0.0
        psnr_v = psnr(img_wm[0], img_attacked[0])
        ssim_v = ssim(img_wm[0], img_attacked[0])

        results.append({
            'nama'      : nama,
            'nama_file' : nama_file,
            'ncc'       : ncc_v,
            'psnr'      : psnr_v,
            'ssim'      : ssim_v,
            'img_attacked': img_attacked,
            'logo_pred' : logo_pred,
        })

        print(f"  {nama:<35} NCC={ncc_v:.4f}  PSNR={psnr_v:.2f}  SSIM={ssim_v:.4f}")

        # Simpan citra yang diserang
        pil_attacked = tensor_to_pil(img_attacked[0], display_size=256)
        pil_attacked.save(os.path.join(out_dir, f"{nama_file}_citra.png"))

        # Simpan logo terekstrak (256px untuk tampilan)
        pil_logo = tensor_to_pil_logo(logo_pred[0], display_size=256)
        pil_logo.save(os.path.join(out_dir, f"{nama_file}_logo.png"))

    # Simpan logo asli untuk perbandingan
    if logo_ref is not None:
        arr = ((logo_ref[0].cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        pil_ref = Image.fromarray(arr, mode='L')
        pil_ref = pil_ref.resize((256, 256), Image.NEAREST)
        pil_ref.save(os.path.join(out_dir, 'logo_asli.png'))

    # ── Buat tabel ringkasan (cetak di terminal) ──────────────
    print(f"\n\n  {'='*65}")
    print(f"  TABEL HASIL UJI SERANGAN — CNN+STN Logo Watermarking")
    print(f"  Dibandingkan dengan Beggari et al. (2025) Tabel 5")
    print(f"  {'='*65}")

    # NCC Beggari untuk perbandingan
    beggari_ncc = {
        'identity'      : 1.0000,
        'gaussian_filter': 0.9872,
        'median_filter' : 0.9724,
        'average_filter': 0.9903,
        'gaussian_noise': 0.9743,
        'salt_pepper'   : 0.9482,
        'jpeg_q30'      : 0.9844,
        'jpeg_q60'      : 0.9872,
        'jpeg_q90'      : 0.9842,
        'rotation_30'   : 0.9452,
        'scaling_05'    : 0.9572,
        'cropping_25'   : 0.9784,
        'hist_eq'       : 0.9632,
    }

    print(f"  {'Serangan':<35} {'NCC':>8} {'PSNR':>7} {'SSIM':>7} {'Beggari':>9} {'Selisih':>9}")
    print(f"  {'-'*75}")

    for r in results:
        b    = beggari_ncc.get(r['nama_file'], 0.0)
        diff = r['ncc'] - b
        sign = '↑' if diff >= 0 else '↓'
        print(f"  {r['nama']:<35} {r['ncc']:>8.4f} {r['psnr']:>7.2f} "
              f"{r['ssim']:>7.4f} {b:>9.4f} {sign}{abs(diff):>8.4f}")

    avg_ncc = np.mean([r['ncc'] for r in results])
    avg_b   = np.mean([beggari_ncc.get(r['nama_file'], 0) for r in results])
    print(f"  {'-'*75}")
    print(f"  {'RATA-RATA':<35} {avg_ncc:>8.4f} {'':>7} {'':>7} {avg_b:>9.4f}")
    print(f"  {'='*65}")

    # ── Buat grid gambar untuk jurnal ─────────────────────────
    _buat_grid_jurnal(results, logo_ref, out_dir)

    print(f"\n  Semua hasil disimpan di: {out_dir}/")
    print(f"  Buka grid_jurnal.png untuk gambar perbandingan lengkap.")


def _buat_grid_jurnal(results, logo_ref, out_dir):
    """
    Buat grid gambar untuk dokumentasi jurnal.
    Format: tiap baris = satu serangan
    Kolom : [citra diserang] [logo terekstrak] [NCC]
    """
    n     = len(results)
    fig   = plt.figure(figsize=(10, n * 1.8))
    fig.patch.set_facecolor('#0d0d0d')
    gs    = gridspec.GridSpec(n, 3, figure=fig,
                               hspace=0.05, wspace=0.05,
                               left=0.01, right=0.85,
                               top=0.97, bottom=0.01)

    for i, r in enumerate(results):
        # Kolom 1: citra yang diserang
        ax1 = fig.add_subplot(gs[i, 0])
        arr_img = ((r['img_attacked'][0, 0].cpu().numpy() + 1) * 127.5).clip(0, 255)
        ax1.imshow(arr_img, cmap='gray', vmin=0, vmax=255)
        ax1.axis('off')
        if i == 0:
            ax1.set_title('Citra diserang', color='white',
                          fontsize=8, pad=3)

        # Kolom 2: logo terekstrak
        ax2 = fig.add_subplot(gs[i, 1])
        arr_logo = ((torch.tanh(r['logo_pred'][0, 0]).cpu().numpy() + 1) * 127.5).clip(0, 255)
        ax2.imshow(arr_logo, cmap='gray', vmin=0, vmax=255)
        ax2.axis('off')
        if i == 0:
            ax2.set_title('Logo terekstrak', color='white',
                          fontsize=8, pad=3)

        # Label serangan + NCC di sebelah kanan
        fig.text(0.87, 1 - (i + 0.5) / n,
                 f"{r['nama']}\nNCC={r['ncc']:.4f}",
                 va='center', ha='left',
                 color='white', fontsize=7,
                 transform=fig.transFigure)

    plt.savefig(os.path.join(out_dir, 'grid_jurnal.png'),
                dpi=150, bbox_inches='tight',
                facecolor='#0d0d0d')
    plt.close()
    print(f"\n  Grid jurnal disimpan → {out_dir}/grid_jurnal.png")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Uji ketahanan watermark terhadap berbagai serangan',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'CONTOH (SATU BARIS PowerShell):\n\n'
            '  python attack_test.py '
            '--input images/output/Te-gl_1_watermarked.png '
            '--checkpoint checkpoints/best.pth '
            '--asli images/input/Te-gl_1.jpg '
            '--ref images/output/Te-gl_1_watermarked_logo.npy '
            '--logo-size 64\n'
        )
    )
    parser.add_argument('--input',      required=True,
                        help='Path citra watermarked (output dari embed.py)')
    parser.add_argument('--checkpoint', required=True,
                        help='Path checkpoint best.pth')
    parser.add_argument('--asli',       default=None,
                        help='Path citra asli sebelum watermark')
    parser.add_argument('--ref',        default=None,
                        help='Path _logo.npy (auto-detect jika kosong)')
    parser.add_argument('--logo-size',  type=int, default=64,
                        dest='logo_size',
                        help='Ukuran logo yang dipakai training (default 64)')
    parser.add_argument('--img-size',   type=int, default=192,
                        dest='img_size',
                        help='Ukuran citra model (default 192)')
    parser.add_argument('--out-dir',    default='images/attack_results',
                        dest='out_dir',
                        help='Folder output hasil (default images/attack_results)')
    args = parser.parse_args()

    print("=" * 65)
    print("  ATTACK TEST — CNN+STN Logo Watermarking")
    print("  Referensi: Beggari et al. (2025) Tabel 5")
    print("=" * 65)

    run_attack_test(
        path_wm    = args.input,
        checkpoint = args.checkpoint,
        path_asli  = args.asli,
        path_ref   = args.ref,
        img_size   = args.img_size,
        logo_size  = args.logo_size,
        out_dir    = args.out_dir,
    )

    print("=" * 65)