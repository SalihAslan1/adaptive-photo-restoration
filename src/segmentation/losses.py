"""Segmentasyon kaybı: sınıf ağırlıklı çapraz entropi + yumuşak Dice.

    L = CE_w(z, y) + λ · (1 − Dice_soft)

Dice_soft, hasar sınıfları (1–4) üzerinde batch genelinde hesaplanıp ortalanır:
    Dice_c = (2 Σ p_c g_c + ε) / (Σ p_c + Σ g_c + ε)
Arka plan Dice'a katılmaz; zaten baskın olduğu için onu katmak kaybı anlamsızca düşürür.
Batch'te hiç bulunmayan ve tahmin de edilmeyen bir sınıfta ε sayesinde Dice ≈ 1 olur (ceza yok).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice(logits: torch.Tensor, target: torch.Tensor, classes=(1, 2, 3, 4), eps: float = 1.0) -> torch.Tensor:
    probs = logits.float().softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    idx = list(classes)
    p, g = probs[:, idx], onehot[:, idx]
    inter = (p * g).sum((0, 2, 3))
    denom = p.sum((0, 2, 3)) + g.sum((0, 2, 3))
    return ((2 * inter + eps) / (denom + eps)).mean()


class CEDiceLoss(nn.Module):
    def __init__(self, class_weights=None, dice_weight: float = 1.0):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        self.register_buffer("class_weights", w, persistent=False)
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        ce = F.cross_entropy(logits.float(), target, weight=self.class_weights)
        dice = soft_dice(logits, target)
        return {"loss": ce + self.dice_weight * (1 - dice), "ce": ce.detach(), "dice": dice.detach()}
