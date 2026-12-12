"""Liu ve ark. (2018) inpainting kaybı.

L = w_valid * L_valid + w_hole * L_hole + w_perc * L_perc
    + w_style * (L_style_out + L_style_comp) + w_tv * L_tv

Tüm tensörler 0–1 aralığında; valid maskesi 1 = geçerli piksel.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WEIGHTS = {"valid": 1.0, "hole": 6.0, "perceptual": 0.05, "style": 120.0, "tv": 0.1}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGG16Features(nn.Module):
    """VGG16'nın pool1, pool2, pool3 çıktıları (dondurulmuş)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.slices = nn.ModuleList([vgg[:5], vgg[5:10], vgg[10:17]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.eval()

    def train(self, mode: bool = True):          # her zaman eval modunda kalır
        return super().train(False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x - self.mean) / self.std
        out = []
        for s in self.slices:
            x = s(x)
            out.append(x)
        return out


def gram_matrix(f: torch.Tensor) -> torch.Tensor:
    b, c, h, w = f.shape
    f = f.reshape(b, c, h * w).float()
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def total_variation(comp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Deliğin 1 piksel genişletilmiş bölgesinde komşu pikseller arası L1 farkı."""
    region = F.max_pool2d(1.0 - valid, 3, stride=1, padding=1)
    dx = (comp[:, :, :, 1:] - comp[:, :, :, :-1]).abs() * region[:, :, :, 1:] * region[:, :, :, :-1]
    dy = (comp[:, :, 1:, :] - comp[:, :, :-1, :]).abs() * region[:, :, 1:, :] * region[:, :, :-1, :]
    return dx.mean() + dy.mean()


class InpaintingLoss(nn.Module):
    def __init__(self, weights: dict | None = None, pretrained_vgg: bool = True):
        super().__init__()
        self.w = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.vgg = VGG16Features(pretrained=pretrained_vgg)

    def forward(self, out: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, dict]:
        hole = 1.0 - valid
        comp = valid * gt + hole * out

        l_valid = (valid * (out - gt)).abs().mean()
        l_hole = (hole * (out - gt)).abs().mean()

        f_out, f_comp, f_gt = self.vgg(out), self.vgg(comp), self.vgg(gt)
        l_perc = sum(F.l1_loss(a, c) + F.l1_loss(b, c) for a, b, c in zip(f_out, f_comp, f_gt))
        l_style = sum(F.l1_loss(gram_matrix(a), gram_matrix(c)) + F.l1_loss(gram_matrix(b), gram_matrix(c))
                      for a, b, c in zip(f_out, f_comp, f_gt))
        l_tv = total_variation(comp, valid)

        w = self.w
        total = (w["valid"] * l_valid + w["hole"] * l_hole + w["perceptual"] * l_perc
                 + w["style"] * l_style + w["tv"] * l_tv)
        parts = {k: float(v.detach()) for k, v in
                 {"valid": l_valid, "hole": l_hole, "perceptual": l_perc, "style": l_style,
                  "tv": l_tv, "total": total}.items()}
        return total, parts
