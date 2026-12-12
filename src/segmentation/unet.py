"""Hasar segmentasyonu için standart U-Net (Ronneberger ve ark., 2015).

4 kodlayıcı seviyesi (32→64→128→256 kanal) + 256 kanallı darboğaz, her blokta
2 × (Conv3×3 + BatchNorm + ReLU). Kod çözücüde bilineer büyütme + atlama bağlantısı.
Çıktı: 5 sınıf logit (0 arka plan, 1 çizik, 2 yırtık, 3 leke, 4 eksik), girdiyle aynı H×W.
H ve W 16'nın katı olmalı (4 kez yarıya iniyor); predict_mask gerekirse dolgu yapar.

Karmaşıklık: bir ileri geçiş O(HW · Σ_l C_l² k² / 4^l), piksel sayısında doğrusal.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int):
        super().__init__()
        self.conv = DoubleConv(c_in + c_skip, c_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, n_classes: int = 5, base: int = 32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]          # 32, 64, 128, 256
        self.enc = nn.ModuleList([DoubleConv(in_channels, c[0])] +
                                 [DoubleConv(c[i - 1], c[i]) for i in range(1, 4)])
        self.bottleneck = DoubleConv(c[3], c[3])
        self.up = nn.ModuleList([Up(c[3], c[3], c[2]), Up(c[2], c[2], c[1]),
                                 Up(c[1], c[1], c[0]), Up(c[0], c[0], c[0])])
        self.head = nn.Conv2d(c[0], n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = self.bottleneck(F.max_pool2d(x, 2))
        for up, skip in zip(self.up, reversed(skips)):
            x = up(x, skip)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
