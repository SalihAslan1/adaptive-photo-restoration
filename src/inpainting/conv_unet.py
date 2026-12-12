"""Ablasyon: PConv U-Net ile aynı mimari, normal Conv2d ile.

Girdi 4 kanal: deliği sıfırlanmış görüntü ⊕ delik maskesi (1 = hasarlı).
Böylece iki ağ arasındaki tek fark kısmi evrişimin kendisidir.
"""
from __future__ import annotations

import torch

from .pconv import InpaintUNet


class ConvUNet(InpaintUNet):
    def __init__(self, base_channels: int = 32):
        super().__init__(base_channels=base_channels, partial=False, in_channels=4)

    def forward(self, img: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img * valid, 1.0 - valid], 1)
        return super().forward(x, torch.ones_like(valid))
