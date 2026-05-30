"""
utils/losses.py
---------------
Loss function untuk logo watermarking.

L_image : MSE antara citra asli dan watermarked (jaga PSNR)
L_logo  : MSE antara logo asli dan logo terekstrak (jaga NCC logo)
L_total : lambda_image * L_image + lambda_logo * L_logo
"""

import torch
import torch.nn as nn


class WatermarkLoss(nn.Module):
    def __init__(self, lambda_image=0.5, lambda_logo=0.5):
        super().__init__()
        self.lambda_image = lambda_image
        self.lambda_logo  = lambda_logo
        self.mse          = nn.MSELoss()
        self.current_epoch = 1

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def forward(self, image_orig, image_encoded,
                logo_orig, logo_pred):
        """
        image_orig   : (B, 1, H, W)
        image_encoded: (B, 1, H, W)
        logo_orig    : (B, 1, Lh, Lw) — nilai [-1, 1]
        logo_pred    : (B, 1, Lh, Lw) — logits dari decoder
        """
        loss_image = self.mse(image_encoded, image_orig)

        # Warmup: 20 epoch pertama fokus ke logo
        if self.current_epoch <= 20:
            limg, llogo = 0.2, 0.8
        else:
            limg, llogo = self.lambda_image, self.lambda_logo

        # Logo loss: MSE antara logo asli dan prediksi
        # logo_orig di [-1,1], logo_pred adalah output decoder (tanh tidak ada)
        # gunakan tanh pada pred sebelum MSE
        logo_pred_tanh = torch.tanh(logo_pred)
        loss_logo = self.mse(logo_pred_tanh, logo_orig)

        loss_total = limg * loss_image + llogo * loss_logo
        return loss_total, loss_image, loss_logo
