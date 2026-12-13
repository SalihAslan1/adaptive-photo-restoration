import cv2
import numpy as np
import pytest

from src.features.extract import FEATURE_GROUPS, FEATURE_NAMES, extract_features


def _img(size=128, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


@pytest.mark.parametrize("thickness", [1, 3, 5])
def test_line_width(thickness):
    m = np.zeros((128, 128), np.uint8)
    m[60:60 + thickness, 10:118] = 1
    f = extract_features(_img(), m)
    assert abs(f["width_mean"] - thickness) <= 1.0
    assert f["elongation"] > 50                      # ince uzun yapı
    assert f["n_components"] == 1 and f["largest_cc_ratio"] == 1.0


def test_square_solidity_and_compactness():
    m = np.zeros((128, 128), np.uint8)
    m[30:90, 30:90] = 1
    f = extract_features(_img(), m)
    assert f["solidity"] > 0.98
    assert abs(f["elongation"] - 1.0) < 0.05
    assert 1.1 < f["compactness"] < 1.4             # kare: 16/(4π) ≈ 1.27
    assert abs(f["area_ratio"] - 3600 / 128 ** 2) < 1e-9


def test_disk_more_compact_than_ring_shape():
    disk = np.zeros((128, 128), np.uint8)
    cv2.circle(disk, (64, 64), 30, 1, -1)
    u = np.zeros((128, 128), np.uint8)
    cv2.ellipse(u, (64, 64), (40, 40), 0, 0, 270, 1, 6)
    fd, fu = extract_features(_img(), disk), extract_features(_img(), u)
    assert fd["compactness"] < fu["compactness"]
    assert fd["solidity"] > fu["solidity"]


def test_empty_mask_no_nan():
    f = extract_features(_img(), np.zeros((128, 128), np.uint8))
    assert set(f) == set(FEATURE_NAMES)
    assert all(v == 0.0 for v in f.values())


def test_full_mask_defined():
    f = extract_features(_img(64), np.ones((64, 64), np.uint8), np.full((64, 64), 4, np.uint8))
    assert all(np.isfinite(v) for v in f.values())
    assert f["area_ratio"] == 1.0 and f["frac_missing"] == 1.0 and f["ring_var"] == 0.0


def test_type_fractions_and_components():
    m = np.zeros((64, 64), np.uint8)
    cls = np.zeros((64, 64), np.uint8)
    m[5:15, 5:15] = 1; cls[5:15, 5:15] = 3           # 100 px leke
    m[40:45, 10:50] = 1; cls[40:45, 10:50] = 1       # 200 px çizik
    f = extract_features(_img(64), m, cls)
    assert f["n_components"] == 2
    assert abs(f["frac_stain"] - 100 / 300) < 1e-9 and abs(f["frac_scratch"] - 200 / 300) < 1e-9
    assert f["frac_tear"] == 0.0
    assert abs(f["largest_cc_ratio"] - 200 / 300) < 1e-9


def test_context_textured_vs_flat():
    m = np.zeros((128, 128), np.uint8)
    m[50:70, 50:70] = 1
    flat = np.full((128, 128, 3), 120, np.uint8)
    f_flat, f_tex = extract_features(flat, m), extract_features(_img(), m)
    assert f_flat["ring_grad_mean"] == 0.0 and f_flat["ring_var"] == 0.0
    assert f_tex["ring_grad_mean"] > 50 and f_tex["ring_var"] > 1000


def test_feature_groups_cover_all_names():
    assert sum(len(v) for v in FEATURE_GROUPS.values()) == len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
