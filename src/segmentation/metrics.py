"""Segmentasyon metrikleri: Dice ve IoU (sınıf başına ve binary).

    Dice = 2|P∩G| / (|P|+|G|),   IoU = |P∩G| / |P∪G|
Boş tahmin + boş GT → 1 (mükemmel; "hasar yok" doğru bilindi). Değerlendirme,
batch'ler boyunca biriktirilen karışıklık matrisi üzerinden yapılır (mikro ortalama):
böylece küçük maskeli örnekler oranı bozmaz. Örnek başına değer gerekirse `dice`/`iou`.
"""
from __future__ import annotations

import numpy as np
import torch

CLASS_NAMES = ["background", "scratch", "tear", "stain", "missing"]


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """İki binary maske arasında Dice. İkisi de boşsa 1."""
    p, g = pred.astype(bool), gt.astype(bool)
    denom = p.sum() + g.sum()
    return 1.0 if denom == 0 else float(2 * (p & g).sum() / denom)


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """İki binary maske arasında IoU. İkisi de boşsa 1."""
    p, g = pred.astype(bool), gt.astype(bool)
    union = (p | g).sum()
    return 1.0 if union == 0 else float((p & g).sum() / union)


class ConfusionMatrix:
    """GPU'da biriktirilen n×n karışıklık matrisi (satır = GT, sütun = tahmin)."""

    def __init__(self, n_classes: int = 5, device="cpu"):
        self.n = n_classes
        self.mat = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        k = target.flatten() * self.n + pred.flatten()
        self.mat += torch.bincount(k, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self) -> dict[str, float]:
        m = self.mat.double().cpu()
        tp = m.diag()
        fp = m.sum(0) - tp
        fn = m.sum(1) - tp
        out = {}
        for c in range(1, self.n):
            d_den, i_den = 2 * tp[c] + fp[c] + fn[c], tp[c] + fp[c] + fn[c]
            out[f"dice_{CLASS_NAMES[c]}"] = float(2 * tp[c] / d_den) if d_den > 0 else 1.0
            out[f"iou_{CLASS_NAMES[c]}"] = float(tp[c] / i_den) if i_den > 0 else 1.0
        out["dice_macro"] = float(np.mean([out[f"dice_{CLASS_NAMES[c]}"] for c in range(1, self.n)]))
        # Binary: tüm hasar sınıfları birleşik (hasar türü karışsa bile hasar bulunduysa doğru)
        tp_b = m[1:, 1:].sum()
        fp_b = m[0, 1:].sum()
        fn_b = m[1:, 0].sum()
        out["dice_binary"] = float(2 * tp_b / (2 * tp_b + fp_b + fn_b)) if (tp_b + fp_b + fn_b) > 0 else 1.0
        out["iou_binary"] = float(tp_b / (tp_b + fp_b + fn_b)) if (tp_b + fp_b + fn_b) > 0 else 1.0
        out["pixel_acc"] = float(tp.sum() / m.sum()) if m.sum() > 0 else 1.0
        return out
