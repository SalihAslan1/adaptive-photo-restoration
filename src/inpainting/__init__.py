"""Inpainting yöntemleri için ortak arayüz.

    inpainter = get_inpainter("pconv", checkpoint="checkpoints/inpainting/pconv/seed0/best.pt")
    restored = inpainter(damaged_rgb_uint8, mask_uint8)   # mask: 1 = hasarlı

Tüm yöntemler birleştirilmiş çıktı döndürür: I_hat = M * Y_hat + (1 - M) * X.
"""
from __future__ import annotations

from .classical import NSInpainter, TeleaInpainter, composite

METHODS = ("telea", "ns", "pconv", "conv")


def get_inpainter(name: str, **kwargs):
    name = name.lower()
    if name == "telea":
        return TeleaInpainter(**kwargs)
    if name == "ns":
        return NSInpainter(**kwargs)
    if name in ("pconv", "conv"):
        from .wrapper import TorchInpainter
        return TorchInpainter(model_name=name, **kwargs)
    raise ValueError(f"Bilinmeyen yöntem: {name!r}. Geçerli: {METHODS}")


__all__ = ["get_inpainter", "TeleaInpainter", "NSInpainter", "composite", "METHODS"]
