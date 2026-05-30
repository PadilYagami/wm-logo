"""
dataset/dataset.py
------------------
DataLoader untuk training watermarking logo pada citra medis.

Cara pakai:
    from dataset.dataset import get_dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(
        train_dir  = 'images/train',
        val_dir    = 'images/val',
        test_dir   = 'images/test',
        logo_path  = 'images/watermark/logo.png',
        image_size = 192,
        logo_size  = 32,
        batch_size = 16
    )
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T


FORMATS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif')


class MedicalLogoDataset(Dataset):
    """
    Dataset citra medis + logo watermark.

    Setiap item mengembalikan:
        image : (1, H, W) float32 [-1, 1]  — citra medis grayscale
        logo  : (1, Lh, Lw) float32 [-1,1] — logo watermark grayscale
    """

    def __init__(self, root_dir: str, logo_path: str,
                 image_size: int = 192, logo_size: int = 32,
                 augment: bool = False):

        self.logo_size  = logo_size
        self.image_size = image_size

        # Kumpulkan semua file citra
        self.files = []
        for ext in FORMATS:
            self.files += glob.glob(
                os.path.join(root_dir, '**', ext), recursive=True
            )
        self.files = sorted(self.files)

        if len(self.files) == 0:
            raise FileNotFoundError(
                f"Tidak ada citra ditemukan di: {root_dir}\n"
                f"Pastikan dataset sudah ada di folder tersebut."
            )

        # Load logo watermark
        if not os.path.exists(logo_path):
            raise FileNotFoundError(
                f"Logo tidak ditemukan: {logo_path}\n"
                f"Taruh file logo (PNG/JPG) di images/watermark/logo.png"
            )
        logo_pil = Image.open(logo_path).convert('L')
        logo_transform = T.Compose([
            T.Resize((logo_size, logo_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])
        self.logo = logo_transform(logo_pil)  # (1, Lh, Lw)

        # Transform citra medis
        ops = [
            T.Grayscale(num_output_channels=1),
            T.Resize((image_size, image_size)),
        ]
        if augment:
            ops += [T.RandomHorizontalFlip(p=0.3)]
        ops += [
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ]
        self.transform = T.Compose(ops)

        print(f"  Dataset   : {root_dir}")
        print(f"  Citra     : {len(self.files)}")
        print(f"  Logo      : {logo_path}  ({logo_size}×{logo_size})")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        img = self.transform(img)        # (1, H, W)
        return img, self.logo.clone()    # citra, logo


def get_dataloaders(train_dir, val_dir, test_dir, logo_path,
                    image_size=192, logo_size=32,
                    batch_size=16, num_workers=4):

    train_ds = MedicalLogoDataset(train_dir, logo_path,
                                   image_size, logo_size, augment=True)
    val_ds   = MedicalLogoDataset(val_dir, logo_path,
                                   image_size, logo_size, augment=False)
    test_ds  = MedicalLogoDataset(test_dir, logo_path,
                                   image_size, logo_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0,
                              pin_memory=False, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size,
                              shuffle=False, num_workers=0,
                              pin_memory=False)
    test_loader  = DataLoader(test_ds, batch_size=1,
                              shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader