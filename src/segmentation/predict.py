"""Eğitilmiş segmentasyon modeliyle tahmin.

    model = load_model("checkpoints/segmentation/seed0/best.pt")
    binary_mask, class_mask = predict_mask(model, image_rgb_uint8)   # sözleşme: src/README.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.segmentation.unet import UNet


def load_model(checkpoint: str | Path, device: str | None = None) -> UNet:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    base = ckpt.get("config", {}).get("segmentation", {}).get("base_channels", 32)
    model = UNet(n_classes=5, base=base).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def predict_logits(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """images: B×3×H×W float 0–1 (model cihazında). H, W 16'nın katı değilse yansıtmalı dolgu yapılır."""
    h, w = images.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    if ph or pw:
        images = F.pad(images, (0, pw, 0, ph), mode="reflect")
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.device.type == "cuda"):
        logits = model(images)
    return logits[..., :h, :w].float()


def dilate_mask(mask: np.ndarray, px: int = 3) -> np.ndarray:
    """Binary maskeyi px piksel genişletir ("pred_dilated" maske kaynağı, configs → evaluation.dilate_px).

    Tahmin maskesinin kaçırdığı kenar piksellerini de deliğe katar; böylece hasar kalıntısı çıktıda kalmaz.
    """
    if px <= 0:
        return mask.copy()
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k)


@torch.no_grad()
def predict_mask(model: torch.nn.Module, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RGB uint8 H×W×3 → (binary maske uint8 0/1, sınıf maskesi uint8 0–4)."""
    device = next(model.parameters()).device
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float().div(255).to(device)
    class_mask = predict_logits(model, x).argmax(1)[0].to(torch.uint8).cpu().numpy()
    return (class_mask > 0).astype(np.uint8), class_mask
