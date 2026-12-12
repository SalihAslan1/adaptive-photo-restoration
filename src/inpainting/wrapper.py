"""PConv / Conv U-Net için numpy arayüzlü sarmalayıcı (benchmark ve demo bunu kullanır)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .classical import _check_inputs, composite
from .conv_unet import ConvUNet
from .pconv import PConvUNet, hole_to_valid

MULTIPLE = 2 ** 7  # 7 seviyeli U-Net → boyut 128'in katı olmalı


def build_model(model_name: str, base_channels: int = 32) -> torch.nn.Module:
    if model_name == "pconv":
        return PConvUNet(base_channels)
    if model_name == "conv":
        return ConvUNet(base_channels)
    raise ValueError(model_name)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    model = build_model(meta.get("model", "pconv"), meta.get("base_channels", 32))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


class TorchInpainter:
    def __init__(self, model_name: str = "pconv", checkpoint: str | Path | None = None,
                 model: torch.nn.Module | None = None, device: str | None = None,
                 base_channels: int = 32, **_):
        self.name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is not None:
            self.model = model.to(self.device).eval()
        elif checkpoint is not None:
            self.model, meta = load_checkpoint(checkpoint, self.device)
            if meta.get("model", model_name) != model_name:
                raise ValueError(f"Checkpoint {meta.get('model')} modeli içeriyor, {model_name} istendi")
        else:
            raise ValueError("checkpoint ya da model verilmeli")

    @torch.no_grad()
    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        _check_inputs(image, mask)
        m = (mask > 0).astype(np.uint8)
        if not m.any():
            return image.copy()
        h, w = m.shape
        img_t = torch.from_numpy(image).permute(2, 0, 1)[None].float().div(255).to(self.device)
        hole_t = torch.from_numpy(m)[None, None].float().to(self.device)
        ph, pw = (-h) % MULTIPLE, (-w) % MULTIPLE
        if ph or pw:  # yansıtmalı dolgu; maske de aynı şekilde yansıtılır ki yansıyan hasar delik sayılsın
            mode = "reflect" if min(h, w) > max(ph, pw) else "replicate"
            img_t = F.pad(img_t, (0, pw, 0, ph), mode=mode)
            hole_t = F.pad(hole_t, (0, pw, 0, ph), mode=mode)
        out = self.model(img_t, hole_to_valid(hole_t))[..., :h, :w]
        pred = out.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        return composite(image, pred, m)

    def sync(self) -> None:
        """Süre ölçümü için: GPU'daki işlerin bitmesini bekler."""
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
