================================================================
CNN+STN Logo Watermarking untuk Citra Medis
Referensi baseline: Beggari et al. (2025)
================================================================

STRUKTUR FILE
─────────────
wm_logo/
├── train.py              ← Training (jalankan ini dulu)
├── test.py               ← Evaluasi semua serangan
├── embed.py              ← Sisipkan logo ke citra medis
├── extract.py            ← Ekstrak logo dari citra watermarked
├── README.txt
│
├── models/
│   ├── encoder.py        ← CNN Encoder (sisipkan logo)
│   ├── decoder.py        ← CNN Decoder (ekstrak logo)
│   └── attack.py         ← STN Attack Layer + EvalAttack
│
├── dataset/
│   └── dataset.py        ← DataLoader citra medis + logo
│
├── utils/
│   ├── losses.py         ← L_image + L_logo
│   └── metrics.py        ← PSNR, SSIM, NCC
│
├── images/
│   ├── train/            ← Dataset training (pindah dari hidden_medical)
│   ├── val/              ← Dataset validasi
│   ├── test/             ← Dataset test
│   ├── watermark/        ← Taruh logo.png di sini
│   └── output/           ← Hasil embed tersimpan di sini
│
└── checkpoints/          ← Model tersimpan saat training


PERSIAPAN SEBELUM TRAINING
───────────────────────────
1. Pindahkan dataset dari hidden_medical ke wm_logo:

   Buka PowerShell di folder wm_logo, lalu:

   Move-Item ..\hidden_medical\images\train\* images\train\
   Move-Item ..\hidden_medical\images\val\* images\val\
   Move-Item ..\hidden_medical\images\test\* images\test\

2. Siapkan logo watermark:

   Taruh file logo (PNG/JPG) ke:
       images\watermark\logo.png

   Logo bisa berupa:
   - Logo rumah sakit
   - Logo institusi
   - Tanda tangan digital
   - Gambar apapun ukuran bebas (akan di-resize ke 32x32)

   Buat logo sederhana jika belum ada:
       python -c "
from PIL import Image, ImageDraw, ImageFont
img = Image.new('L', (64, 64), color=0)
d = ImageDraw.Draw(img)
d.rectangle([5,5,59,59], outline=255, width=3)
d.text((12,20), 'RS', fill=255)
import os; os.makedirs('images/watermark', exist_ok=True)
img.save('images/watermark/logo.png')
print('Logo dibuat: images/watermark/logo.png')
"


CARA TRAINING
─────────────
!! WINDOWS POWERSHELL: tulis SATU BARIS !!

Training dasar:
    python train.py --train images/train --val images/val --logo images/watermark/logo.png

Training dengan semua parameter:
    python train.py --train images/train --val images/val --logo images/watermark/logo.png --epochs 100 --batch 16 --lr 0.0003 --logo-size 32

Lanjut dari checkpoint:
    python train.py --train images/train --val images/val --logo images/watermark/logo.png --epochs 150 --resume checkpoints/best.pth


CARA EVALUASI
─────────────
    python test.py --test images/test --logo images/watermark/logo.png --checkpoint checkpoints/best.pth


CARA PAKAI SETELAH TRAINING
────────────────────────────
Sisipkan logo ke satu citra:
    python embed.py --input images/input/MRI.jpg --logo images/watermark/logo.png --checkpoint checkpoints/best.pth

Ekstrak dan verifikasi logo:
    python extract.py --input images/output/MRI_watermarked.png --checkpoint checkpoints/best.pth --asli images/input/MRI.jpg


YANG DIHARAPKAN SAAT TRAINING
──────────────────────────────
Pantau kolom ini di setiap epoch summary:
    logo  : harus turun dari epoch ke epoch
    NCC   : harus naik, target >= 0.85
    PSNR  : target >= 39.38 dB

Epoch 5    : NCC 0.3-0.5 (normal)
Epoch 20   : NCC 0.5-0.7
Epoch 50   : NCC 0.7-0.85
Epoch 80-100: NCC >= 0.85 (target tercapai)

TARGET METRIK JURNAL
────────────────────
PSNR  >= 39.38 dB
SSIM  >= 0.9998
NCC   >= 0.85
================================================================
