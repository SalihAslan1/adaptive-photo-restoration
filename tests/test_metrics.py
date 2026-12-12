import math

import numpy as np
import pytest

from src.evaluation.metrics import (PSNR_CAP, compute_metrics, dice, hole_metrics, iou,
                                    per_class_dice, psnr, ssim)


def _img(seed=0, shape=(64, 64, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_identical_images():
    img = _img()
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[10:20, 10:20] = 1
    m = compute_metrics(img, img, mask, use_lpips=False)
    assert m["mae_hole"] == 0
    assert m["ssim"] == pytest.approx(1.0)
    assert m["psnr"] == PSNR_CAP and m["psnr_hole"] == PSNR_CAP


def test_mae_hole_only_inside_mask():
    gt = np.full((32, 32, 3), 100, np.uint8)
    pred = gt.copy()
    mask = np.zeros((32, 32), np.uint8)
    mask[:8, :8] = 1
    pred[:8, :8] = 110          # maske içinde 10 fark
    pred[20:, 20:] = 0          # maske dışındaki büyük hata MAE_hole'u etkilememeli
    assert hole_metrics(pred, gt, mask)["mae_hole"] == pytest.approx(10.0)


def test_empty_mask_gives_nan():
    img = _img()
    m = hole_metrics(img, img, np.zeros(img.shape[:2], np.uint8))
    assert math.isnan(m["mae_hole"]) and math.isnan(m["psnr_hole"])


def test_psnr_known_value():
    gt = np.zeros((16, 16, 3), np.uint8)
    pred = np.full_like(gt, 10)   # MSE = 100
    assert psnr(pred, gt) == pytest.approx(10 * math.log10(255 ** 2 / 100), rel=1e-6)
    assert ssim(pred, gt) < 1.0


def test_lpips_hole_masking():
    torch = pytest.importorskip("torch")
    lpips = pytest.importorskip("lpips")
    torch.manual_seed(0)
    # Ağırlık indirmeden çalışsın diye rastgele ağ; burada yalnızca maskeleme mantığı test edilir
    model = lpips.LPIPS(net="alex", spatial=True, pretrained=False, pnet_rand=True, verbose=False)
    gt = _img(1)
    mask = np.zeros(gt.shape[:2], np.uint8)
    mask[:, :32] = 1
    m = compute_metrics(gt, gt, mask, lpips_model=model)
    assert m["lpips"] == pytest.approx(0.0, abs=1e-6) and m["lpips_hole"] == pytest.approx(0.0, abs=1e-6)
    pred = gt.copy()
    pred[:, :32] = 255 - pred[:, :32]
    m = compute_metrics(pred, gt, mask, lpips_model=model)
    assert m["lpips_hole"] > 0 and np.isfinite(m["lpips"])


def test_dice_iou():
    a = np.zeros((10, 10), np.uint8)
    assert dice(a, a) == 1.0 and iou(a, a) == 1.0
    b = a.copy(); b[:5] = 1
    assert dice(b, b) == pytest.approx(1.0) and iou(b, b) == pytest.approx(1.0)
    c = a.copy(); c[:, :5] = 1
    assert dice(b, c) == pytest.approx(0.5) and iou(b, c) == pytest.approx(25 / 75)
    pc = per_class_dice(b * 2, b * 2)
    assert pc[2] == pytest.approx(1.0) and math.isnan(pc[1])
