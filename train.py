"""
train.py — Logo Watermarking CNN+STN
--------------------------------------
Training encoder+decoder untuk menyisipkan logo ke citra medis.

Cara pakai (SATU BARIS di PowerShell):
    python train.py --train images/train --val images/val --logo images/watermark/logo.png

Dengan semua parameter:
    python train.py --train images/train --val images/val --logo images/watermark/logo.png --epochs 100 --batch 16 --lr 0.0003 --logo-size 32
"""

import argparse
import os
import sys
import time
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.encoder  import Encoder
from models.decoder  import Decoder
from models.attack   import AttackLayer
from dataset.dataset import get_dataloaders
from utils.losses    import WatermarkLoss
from utils.metrics   import psnr, ssim, ncc_logo


def train_epoch(encoder, decoder, attack, optimizer,
                loss_fn, loader, device, epoch, total_epochs):
    encoder.train()
    decoder.train()

    if hasattr(attack,   'set_epoch'): attack.set_epoch(epoch, total_epochs)
    if hasattr(loss_fn,  'set_epoch'): loss_fn.set_epoch(epoch)

    total_loss = total_img = total_logo = 0.0
    n = len(loader)

    for i, (images, logos) in enumerate(loader):
        images = images.to(device)
        logos  = logos.to(device)

        # Forward
        encoded    = encoder(images, logos)
        noised     = attack(encoded)
        logo_pred  = decoder(noised)

        loss, l_img, l_logo = loss_fn(images, encoded, logos, logo_pred)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(decoder.parameters()),
            max_norm=1.0
        )
        optimizer.step()

        total_loss += loss.item()
        total_img  += l_img.item()
        total_logo += l_logo.item()

        if (i + 1) % 20 == 0 or (i + 1) == n:
            print(f"  Epoch {epoch:03d} [{i+1:4d}/{n}] "
                  f"loss={loss.item():.4f} "
                  f"img={l_img.item():.4f} "
                  f"logo={l_logo.item():.4f}")

    return total_loss/n, total_img/n, total_logo/n


@torch.no_grad()
def validate(encoder, decoder, attack, loss_fn, loader, device):
    encoder.eval()
    decoder.eval()

    psnr_vals = []
    ssim_vals = []
    ncc_vals  = []
    total_loss = 0.0

    for images, logos in loader:
        images = images.to(device)
        logos  = logos.to(device)

        encoded   = encoder(images, logos)
        noised    = attack(encoded)
        logo_pred = decoder(noised)

        loss, _, _ = loss_fn(images, encoded, logos, logo_pred)
        total_loss += loss.item()

        for b in range(images.shape[0]):
            psnr_vals.append(psnr(images[b], encoded[b]))
            ssim_vals.append(ssim(images[b], encoded[b]))
            ncc_vals.append(ncc_logo(logos[b], logo_pred[b]))

    return {
        'loss': total_loss / len(loader),
        'psnr': sum(psnr_vals) / len(psnr_vals),
        'ssim': sum(ssim_vals) / len(ssim_vals),
        'ncc' : sum(ncc_vals)  / len(ncc_vals),
    }


def main(args):
    print("\n" + "="*60)
    print("  CNN+STN Logo Watermarking")
    print("  Referensi baseline: Beggari et al. (2025)")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")

    # Dataset
    print("\n  [DATA] Memuat dataset ...")
    train_loader, val_loader, _ = get_dataloaders(
        train_dir  = args.train,
        val_dir    = args.val,
        test_dir   = args.val,
        logo_path  = args.logo,
        image_size = args.img_size,
        logo_size  = args.logo_size,
        batch_size = args.batch,
        num_workers= args.workers,
    )

    # Model
    print("\n  [MODEL] Membangun arsitektur ...")
    encoder = Encoder(logo_size=args.logo_size, channels=64).to(device)
    decoder = Decoder(logo_size=args.logo_size, channels=64).to(device)
    attack  = AttackLayer().to(device)

    n_enc = sum(p.numel() for p in encoder.parameters())
    n_dec = sum(p.numel() for p in decoder.parameters())
    print(f"  Encoder params: {n_enc:,}")
    print(f"  Decoder params: {n_dec:,}")

    optimizer = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=args.lr, weight_decay=1e-5
    )
    scheduler = ReduceLROnPlateau(optimizer, mode='max',
                                   factor=0.5, patience=10)
    loss_fn   = WatermarkLoss(lambda_image=args.lambda_img,
                               lambda_logo=args.lambda_logo)

    # Resume
    start_epoch = 1
    best_ncc    = 0.0
    if args.resume and os.path.exists(args.resume):
        print(f"\n  [RESUME] {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        encoder.load_state_dict(ckpt['encoder'])
        decoder.load_state_dict(ckpt['decoder'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_ncc    = ckpt.get('best_ncc', 0.0)
        print(f"  Lanjut dari epoch {start_epoch}, best NCC={best_ncc:.4f}")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    print(f"\n  [TRAIN] {args.epochs} epoch | target NCC >= 0.85\n")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_img, tr_logo = train_epoch(
            encoder, decoder, attack, optimizer, loss_fn,
            train_loader, device, epoch, args.epochs
        )

        if epoch % 5 == 0 or epoch == args.epochs:
            val = validate(encoder, decoder, attack,
                           loss_fn, val_loader, device)
            scheduler.step(val['ncc'])

            print(f"\n  ── Epoch {epoch:03d} ({time.time()-t0:.1f}s) ──")
            print(f"  Train: loss={tr_loss:.4f} img={tr_img:.4f} logo={tr_logo:.4f}")
            print(f"  Val  : PSNR={val['psnr']:.2f} "
                  f"SSIM={val['ssim']:.4f} NCC={val['ncc']:.4f}")

            if val['ncc'] > best_ncc:
                best_ncc = val['ncc']
                path = os.path.join(args.ckpt_dir, 'best.pth')
                torch.save({
                    'epoch'  : epoch,
                    'encoder': encoder.state_dict(),
                    'decoder': decoder.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_ncc': best_ncc,
                    'args'   : vars(args),
                }, path)
                print(f"  ✓ Best model disimpan → {path} (NCC={best_ncc:.4f})")
            print()

        # Simpan checkpoint setiap 10 epoch
        if epoch % 10 == 0:
            path = os.path.join(args.ckpt_dir, f'epoch_{epoch:03d}.pth')
            torch.save({
                'epoch'  : epoch,
                'encoder': encoder.state_dict(),
                'decoder': decoder.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_ncc': best_ncc,
            }, path)

    print("="*60)
    print(f"  Training selesai. Best NCC: {best_ncc:.4f}")
    print(f"  Jalankan test.py untuk evaluasi lengkap.")
    print("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Training CNN+STN Logo Watermarking',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--train',       required=True)
    parser.add_argument('--val',         required=True)
    parser.add_argument('--logo',        required=True,
                        help='Path file logo watermark (PNG/JPG)')
    parser.add_argument('--epochs',      type=int,   default=100)
    parser.add_argument('--batch',       type=int,   default=16)
    parser.add_argument('--lr',          type=float, default=3e-4)
    parser.add_argument('--img-size',    type=int,   default=192,  dest='img_size')
    parser.add_argument('--logo-size',   type=int,   default=32,   dest='logo_size')
    parser.add_argument('--lambda-img',  type=float, default=0.5,  dest='lambda_img')
    parser.add_argument('--lambda-logo', type=float, default=0.5,  dest='lambda_logo')
    parser.add_argument('--workers',     type=int,   default=4)
    parser.add_argument('--ckpt-dir',    default='checkpoints',    dest='ckpt_dir')
    parser.add_argument('--resume',      default=None)
    args = parser.parse_args()
    main(args)
