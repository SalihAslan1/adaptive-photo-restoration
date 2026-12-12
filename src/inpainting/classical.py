"""Klasik inpainting yöntemleri: OpenCV Telea [Telea 2004] ve Navier-Stokes [Bertalmío 2001].

Girdi/çıktı sözleşmesi (src/README.md):
    image: np.uint8, H x W x 3, RGB
    mask : np.uint8, H x W, 1 = hasarlı
    dönüş: np.uint8, H x W x 3, RGB, birleştirilmiş: M * Y_hat + (1 - M) * X

Not: cv2.inpaint her renk kanalını aynı şekilde işler; kanal sırası (RGB/BGR) sonucu değiştirmez.
Bu yüzden burada renk dönüşümü yapılmaz, görüntü RGB olarak verilir ve RGB olarak döner.
"""
from __future__ import annotations

import cv2
import numpy as np


def composite(image: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """I_hat = M * pred + (1 - M) * image. Sağlam pikseller girdiyle birebir aynı kalır."""
    m = (mask > 0)[..., None]
    return np.where(m, pred, image).astype(np.uint8)


def _check_inputs(image: np.ndarray, mask: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image H x W x 3 uint8 olmalı, gelen: {image.shape} {image.dtype}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"mask şekli {mask.shape}, görüntü {image.shape[:2]} ile uyuşmuyor")


class _OpenCVInpainter:
    flag: int = cv2.INPAINT_TELEA
    name: str = "base"
    device: str = "cpu"

    def __init__(self, radius: int = 3, **_):
        self.radius = int(radius)

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        _check_inputs(image, mask)
        m = (mask > 0).astype(np.uint8)
        if not m.any():
            return image.copy()
        pred = cv2.inpaint(np.ascontiguousarray(image), m * 255, self.radius, self.flag)
        return composite(image, pred, m)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(radius={self.radius})"


class TeleaInpainter(_OpenCVInpainter):
    flag = cv2.INPAINT_TELEA
    name = "telea"


class NSInpainter(_OpenCVInpainter):
    flag = cv2.INPAINT_NS
    name = "ns"
