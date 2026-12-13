"""Hasar özelliklerinin çıkarımı: seçicinin karar verdiği sayısal vektör.

    extract_features(image, mask, class_mask=None) -> dict[str, float]
        image: RGB uint8 H×W×3 (hasarlı girdi X) · mask: uint8 H×W, 1 = hasarlı
        class_mask: uint8 H×W 0–4 (varsa tür oranları hesaplanır, yoksa 0)

Boş maskede (hasar yok) tüm özellikler tanımlıdır: 0 (NaN yok).

Özellikler (src/features/README.md):
    alan      area_ratio = |M|/HW · n_components · largest_cc_ratio = en büyük bileşen / |M|
    genişlik  w ≈ 2·DT − 1, DT = mesafe dönüşümü, iskelet pikselleri üzerinde (k px çizgide w ≈ k)
              width_mean, width_max
    geometri  elongation = λ1/λ2 (ikinci moment matrisinin özdeğer oranı, bileşen alanıyla ağırlıklı ort., [1, 1000])
              solidity = Σ kontur alanı / Σ dışbükey zarf alanı
              compactness = P²/(4πA) (kontur başına, alanla ağırlıklı ortalama, [1, 1000])
    bağlam    ring_grad_mean: maskenin 7 px genişletilmiş halkasında ortalama Sobel gradyan büyüklüğü
              ring_var: aynı halkada gri seviye varyansı
    tür       frac_scratch, frac_tear, frac_stain, frac_missing: hasarlı piksellerin sınıflara dağılımı

Karmaşıklık: bağlı bileşenler, mesafe dönüşümü, iskelet ve Sobel O(HW); toplam O(HW).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

FEATURE_GROUPS: dict[str, list[str]] = {
    "area": ["area_ratio", "n_components", "largest_cc_ratio"],
    "width": ["width_mean", "width_max"],
    "geometry": ["elongation", "solidity", "compactness"],
    "context": ["ring_grad_mean", "ring_var"],
    "type": ["frac_scratch", "frac_tear", "frac_stain", "frac_missing"],
}
FEATURE_NAMES: list[str] = [f for names in FEATURE_GROUPS.values() for f in names]
_TYPE_CLASSES = {"frac_scratch": 1, "frac_tear": 2, "frac_stain": 3, "frac_missing": 4}
RING_PX = 7
_CLIP = 1000.0


def _elongation(labels: np.ndarray, n: int) -> float:
    """Bileşen başına λ1/λ2 (koordinat kovaryansının özdeğerleri), alanla ağırlıklı ortalama. Vektörel."""
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    cnt = np.bincount(lab, minlength=n + 1)[1:].astype(np.float64)
    sx = np.bincount(lab, xs, n + 1)[1:]
    sy = np.bincount(lab, ys, n + 1)[1:]
    sxx = np.bincount(lab, xs.astype(np.float64) ** 2, n + 1)[1:]
    syy = np.bincount(lab, ys.astype(np.float64) ** 2, n + 1)[1:]
    sxy = np.bincount(lab, xs.astype(np.float64) * ys, n + 1)[1:]
    mx, my = sx / cnt, sy / cnt
    # Piksel karesinin kendi momenti (1/12) eklenir: tek piksel ya da tek satır bileşende λ2 > 0 olur
    cxx = sxx / cnt - mx ** 2 + 1 / 12
    cyy = syy / cnt - my ** 2 + 1 / 12
    cxy = sxy / cnt - mx * my
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-9)
    ratio = np.clip(l1 / l2, 1.0, _CLIP)
    return float((ratio * cnt).sum() / cnt.sum())


def _contour_shape(mask_u8: np.ndarray) -> tuple[float, float]:
    """(solidity, compactness): dış konturlar üzerinden."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_sum, hull_sum, comp_num, comp_den = 0.0, 0.0, 0.0, 0.0
    for c in contours:
        a = cv2.contourArea(c)
        hull = cv2.contourArea(cv2.convexHull(c))
        p = cv2.arcLength(c, True)
        w = max(a, 1.0)  # 1 px kalınlıktaki yapıların kontur alanı 0 olabilir
        area_sum += a
        hull_sum += hull
        comp_num += min(p ** 2 / (4 * np.pi * w), _CLIP) * w
        comp_den += w
    solidity = area_sum / hull_sum if hull_sum > 0 else 0.0
    compactness = comp_num / comp_den if comp_den > 0 else 0.0
    return float(solidity), float(max(compactness, 0.0))


def extract_features(image: np.ndarray, mask: np.ndarray, class_mask: np.ndarray | None = None) -> dict[str, float]:
    if image.ndim != 3 or image.shape[2] != 3 or mask.shape != image.shape[:2]:
        raise ValueError(f"image H×W×3 ve mask H×W bekleniyordu: {image.shape}, {mask.shape}")
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    area = int(m.sum())
    feats = dict.fromkeys(FEATURE_NAMES, 0.0)
    if area == 0:
        return feats

    # Alan
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    comp_areas = stats[1:, cv2.CC_STAT_AREA]
    feats["area_ratio"] = area / (h * w)
    feats["n_components"] = float(n_lab - 1)
    feats["largest_cc_ratio"] = float(comp_areas.max() / area)

    # Genişlik: iskelet üzerinde 2·DT − 1
    dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]  # kenarlar dışarıyı hasar saymasın diye dolgu
    skel = skeletonize(m.astype(bool))
    widths = np.maximum(2 * dt[skel] - 1, 1.0) if skel.any() else np.array([1.0])
    feats["width_mean"] = float(widths.mean())
    feats["width_max"] = float(widths.max())

    # Geometri
    feats["elongation"] = _elongation(labels, n_lab - 1)
    feats["solidity"], feats["compactness"] = _contour_shape(m)

    # Bağlam: maskenin dışındaki halka
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_PX + 1, 2 * RING_PX + 1))
    ring = (cv2.dilate(m, k) > 0) & (m == 0)
    if ring.any():
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        feats["ring_grad_mean"] = float(np.sqrt(gx ** 2 + gy ** 2)[ring].mean())
        feats["ring_var"] = float(gray[ring].var())

    # Tür oranları (hasarlı pikseller içinde)
    if class_mask is not None:
        cls = class_mask[m > 0]
        for name, c in _TYPE_CLASSES.items():
            feats[name] = float((cls == c).mean())
    return feats
