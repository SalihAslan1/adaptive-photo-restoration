"""Restorasyon ve segmentasyon metrikleri.

compute_metrics(pred, gt, mask) → {psnr, ssim, lpips, psnr_hole, mae_hole, lpips_hole}
    pred, gt: np.uint8 H x W x 3 RGB · mask: np.uint8 H x W, 1 = hasarlı
    MAE_hole 0–255 ölçeğinde. Maske boşsa hasarlı bölge metrikleri NaN olur.
    Aynı görüntüde PSNR sonsuz olacağı için PSNR_CAP ile sınırlandırılır (ortalamalar sonlu kalsın).
"""
from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PSNR_CAP = 100.0

_LPIPS_CACHE: dict = {}


def get_lpips(device: str = "cpu", net: str = "alex", **kwargs):
    """LPIPS modelini bir kez yükler (spatial=True: piksel bazında harita verir)."""
    key = (device, net, tuple(sorted(kwargs.items())))
    if key not in _LPIPS_CACHE:
        import lpips
        model = lpips.LPIPS(net=net, spatial=True, verbose=False, **kwargs).to(device).eval()
        _LPIPS_CACHE[key] = model
    return _LPIPS_CACHE[key]


def _psnr_from_mse(mse: float) -> float:
    if mse <= 0:
        return PSNR_CAP
    return float(min(10.0 * np.log10(255.0 ** 2 / mse), PSNR_CAP))


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    if np.array_equal(pred, gt):
        return PSNR_CAP
    return float(min(peak_signal_noise_ratio(gt, pred, data_range=255), PSNR_CAP))


def ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(structural_similarity(gt, pred, data_range=255, channel_axis=-1))


def hole_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    m = mask > 0
    if not m.any():
        return {"mae_hole": float("nan"), "psnr_hole": float("nan")}
    diff = pred[m].astype(np.float64) - gt[m].astype(np.float64)   # (n_hole, 3)
    return {"mae_hole": float(np.abs(diff).mean()), "psnr_hole": _psnr_from_mse(float((diff ** 2).mean()))}


def lpips_scores(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, model=None,
                 device: str = "cpu") -> dict[str, float]:
    """Tek ileri geçişle hem tam görüntü hem hasarlı bölge LPIPS'i."""
    import torch
    model = model if model is not None else get_lpips(device)
    dev = next(model.parameters()).device

    def to_t(x):
        return torch.from_numpy(x).permute(2, 0, 1)[None].float().div(127.5).sub(1.0).to(dev)

    with torch.no_grad():
        smap = model(to_t(pred), to_t(gt))[0, 0].cpu().numpy()   # H x W
    m = mask > 0
    return {"lpips": float(smap.mean()), "lpips_hole": float(smap[m].mean()) if m.any() else float("nan")}


def compute_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray,
                    lpips_model=None, use_lpips: bool = True, device: str = "cpu") -> dict[str, float]:
    if pred.shape != gt.shape or pred.shape[:2] != mask.shape:
        raise ValueError(f"şekiller uyuşmuyor: pred {pred.shape}, gt {gt.shape}, mask {mask.shape}")
    out = {"psnr": psnr(pred, gt), "ssim": ssim(pred, gt)}
    out.update(hole_metrics(pred, gt, mask))
    if use_lpips:
        out.update(lpips_scores(pred, gt, mask, lpips_model, device))
    return out


# --- Segmentasyon --------------------------------------------------------------

def dice(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-8) -> float:
    """Binary Dice. İkisi de boşsa 1.0 (mükemmel tahmin)."""
    p, g = pred_mask > 0, gt_mask > 0
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / (denom + eps))


def iou(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-8) -> float:
    p, g = pred_mask > 0, gt_mask > 0
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, g).sum() / (union + eps))


def per_class_dice(pred_cls: np.ndarray, gt_cls: np.ndarray, n_classes: int = 5) -> dict[int, float]:
    """Sınıf başına Dice (arka plan hariç). Sınıf ikisinde de yoksa NaN (ortalamaya girmez)."""
    res = {}
    for c in range(1, n_classes):
        p, g = pred_cls == c, gt_cls == c
        res[c] = float("nan") if not (p.any() or g.any()) else dice(p, g)
    return res
