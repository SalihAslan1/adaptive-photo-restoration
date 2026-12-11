"""Görüntü ve maske okuma/yazma.

Sözleşme (src/README.md): görüntüler RGB uint8 H×W×3, maskeler uint8 H×W.
OpenCV BGR kullanır; BGR↔RGB dönüşümü projede YALNIZCA bu dosyada yapılır.
Okuma/yazma `np.fromfile` + `cv2.imdecode` ile yapılır, böylece Türkçe karakterli
(ASCII olmayan) Windows yollarında da çalışır.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """RGB uint8 H×W×3 döndürür. Gri ya da alfa kanallı görüntüler RGB'ye çevrilir."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_image(path: str | Path, img: np.ndarray) -> None:
    """RGB uint8 H×W×3 görüntüyü yazar (PNG kayıpsız). Klasörü gerekirse oluşturur."""
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"RGB uint8 H×W×3 bekleniyordu, gelen: {img.dtype} {img.shape}")
    _write(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def read_mask(path: str | Path) -> np.ndarray:
    """uint8 H×W maske döndürür (değerler dosyada nasılsa öyle: binary 0/1 ya da sınıf 0–4)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Maske okunamadı: {path}")
    if mask.ndim != 2:
        raise ValueError(f"Tek kanallı maske bekleniyordu: {path} {mask.shape}")
    return mask


def write_mask(path: str | Path, mask: np.ndarray) -> None:
    """uint8 H×W maskeyi kayıpsız PNG olarak yazar (değerler ölçeklenmez: 1 dosyada 1 olarak kalır)."""
    if mask.dtype != np.uint8 or mask.ndim != 2:
        raise ValueError(f"uint8 H×W maske bekleniyordu, gelen: {mask.dtype} {mask.shape}")
    _write(path, mask)


def _write(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", arr)
    if not ok:
        raise IOError(f"Kodlanamadı: {path}")
    buf.tofile(str(path))
