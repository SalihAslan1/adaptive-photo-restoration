"""Sentetik hasar üretimi: çizik, yırtık, leke, eksik bölge × 3 şiddet.

Ana fonksiyon (sözleşme, src/README.md):
    synthesize_damage(clean, rng, types=None, severity=None) -> (damaged, class_mask, meta)

Değişmezler (tests/test_damage.py bunları sınar):
- class_mask ∈ {0..4}; binary maske = class_mask > 0 (1 = hasarlı).
- Maskesiz pikseller temiz görüntüyle birebir aynıdır. Kenar yumuşatma (feather) yalnızca
  maskenin İÇİNDE yapılır, dışarı taşmaz. Böylece Î = M⊙Ŷ + (1−M)⊙X birleştirmesinde
  sağlam pikseller hatasız kalır ve "maske = hasarın tamamı" garantisi bozulmaz.
- Hasarlı alan oranı seçilen şiddetin aralığındadır (configs/default.yaml → damage.severity_area_ratio).
- Aynı rng durumu → aynı çıktı.

Üretim: önce hedef oran t ~ U(alt, üst) çekilir. Türlere Dirichlet ile pay dağıtılır,
ardından birleşik maske t'ye ulaşana kadar tek tek hasar öğesi eklenir. Üst sınırı aşacak bir
öğe reddedilip daha küçüğü denenir. Çakışan piksellerde son eklenen türün sınıfı yazılır.

"Eski fotoğraf" efekti (`age_image`) hasar DEĞİLDİR: `make_sample` içinde hasardan önce temiz
kırpıntıya uygulanır, yani hem girdide hem GT'de bulunur.
"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

DAMAGE_TYPES: tuple[str, ...] = ("scratch", "tear", "stain", "missing")
CLASS_IDS: dict[str, int] = {"background": 0, "scratch": 1, "tear": 2, "stain": 3, "missing": 4}
CLASS_NAMES: dict[int, str] = {v: k for k, v in CLASS_IDS.items()}
SEVERITIES: tuple[str, ...] = ("low", "medium", "high")

# configs/default.yaml ile aynı varsayılanlar (config verilmezse bunlar kullanılır)
DEFAULT_SEVERITY_RANGES: dict[str, tuple[float, float]] = {
    "low": (0.01, 0.05), "medium": (0.05, 0.15), "high": (0.15, 0.30),
}
DEFAULT_N_TYPES_PROBS: tuple[float, ...] = (0.5, 0.35, 0.15)
DEFAULT_SCRATCH_MAX_SHARE = 0.05
DEFAULT_AGING_PROB = 0.3

_MAX_ELEMENT_SHARE = 0.15   # tek bir öğe (leke, delik, yırtık) görüntünün en fazla bu kadarını kaplar
_MAX_STEPS = 400            # bir denemede eklenebilecek en fazla öğe sayısı (reddedilenler dahil)
_MAX_ATTEMPTS = 8           # hedef aralığa girilemezse baştan deneme sayısı


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _smooth_noise(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Düşük frekanslı gürültü (Perlin benzeri), [-1, 1] aralığına normalize."""
    n = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), max(sigma, 0.5))
    m = np.abs(n).max()
    return n / m if m > 0 else n


def _feather(elem: np.ndarray, sigma: float) -> np.ndarray:
    """Maske içinde kalan yumuşak kenarlı alfa: kenarda ~0.5–0.9, içeride 1, dışarıda 0."""
    blur = cv2.GaussianBlur(elem.astype(np.float32), (0, 0), sigma)
    return elem * np.clip(blur * 1.5, 0.0, 1.0)


def _blend(canvas: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> None:
    """canvas ← (1−α)·canvas + α·color (yerinde). alpha H×W, color H×W×3 ya da 3."""
    a = alpha[..., None]
    canvas *= 1.0 - a
    canvas += a * color


def _inner_rim(elem: np.ndarray, px: int) -> np.ndarray:
    """Maskenin içindeki, kenara px pikselden yakın şerit."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return elem & ~cv2.erode(elem.astype(np.uint8), k).astype(bool)


# ---------------------------------------------------------------------------
# Şekil üreticileri: (h, w, rng, hedef_piksel) -> bool maske
# ---------------------------------------------------------------------------
def _scratch_shape(h: int, w: int, rng: np.random.Generator, target_px: float) -> np.ndarray:
    """1–5 px kalınlıkta kübik Bezier eğrisi."""
    thick = int(rng.integers(1, 6))
    length = float(np.clip(target_px / thick, 20, 1.4 * max(h, w)))
    chord = length / 1.1
    p0 = rng.uniform([0, 0], [w, h])
    ang = rng.uniform(0, 2 * np.pi)
    d = np.array([np.cos(ang), np.sin(ang)])
    normal = np.array([-d[1], d[0]])
    p3 = p0 + chord * d
    p1 = p0 + chord / 3 * d + rng.normal(0, 0.25 * chord) * normal
    p2 = p0 + 2 * chord / 3 * d + rng.normal(0, 0.25 * chord) * normal
    t = np.linspace(0, 1, max(20, int(length / 3)))[:, None]
    pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
    mask = np.zeros((h, w), np.uint8)
    cv2.polylines(mask, [np.round(pts).astype(np.int32)], False, 1, thickness=thick, lineType=cv2.LINE_8)
    return mask.astype(bool)


def _tear_shape(h: int, w: int, rng: np.random.Generator, target_px: float) -> np.ndarray:
    """Görüntü kenarından içeri giren, kenarları tırtıklı (rastgele yürüyüş) geniş bant."""
    width = rng.uniform(10, 45)
    width = min(width, max(6.0, target_px / 30))
    length = float(np.clip(target_px / width, 30, 1.5 * max(h, w)))
    side = int(rng.integers(4))  # 0 üst, 1 sağ, 2 alt, 3 sol
    along = rng.uniform(0.1, 0.9)
    start, inward = {
        0: (np.array([along * w, -8.0]), np.pi / 2),
        1: (np.array([w + 8.0, along * h]), np.pi),
        2: (np.array([along * w, h + 8.0]), -np.pi / 2),
        3: (np.array([-8.0, along * h]), 0.0),
    }[side]
    step = 3.0
    n = max(4, int((length + 8) / step))
    angle = inward + rng.uniform(-0.9, 0.9) + np.cumsum(rng.normal(0, 0.12, n))
    dirs = np.stack([np.cos(angle), np.sin(angle)], 1)
    center = start + np.cumsum(dirs * step, 0)
    normals = np.stack([-dirs[:, 1], dirs[:, 0]], 1)
    # Kenar kalınlığı: yavaş değişen genişlik + yüksek frekanslı tırtık
    taper = np.clip(np.linspace(1.6, 0.0, n) ** 0.6, 0.15, 1.0)  # uca doğru incelir
    slow = 1.0 + 0.35 * np.cumsum(rng.normal(0, 0.08, n)).clip(-1, 1)
    left = width / 2 * taper * slow + rng.normal(0, 1.5, n)
    right = width / 2 * taper * slow[::-1] + rng.normal(0, 1.5, n)
    poly = np.concatenate([center + normals * left[:, None], (center - normals * right[:, None])[::-1]])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return mask.astype(bool)


def _place(local: np.ndarray, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Yerel şekli görüntüde rastgele bir merkeze yerleştirir (kenarda kırpılabilir)."""
    lh, lw = local.shape
    cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
    y0, x0 = cy - lh // 2, cx - lw // 2
    out = np.zeros((h, w), bool)
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(h, y0 + lh), min(w, x0 + lw)
    if ye > ys and xe > xs:
        out[ys:ye, xs:xe] = local[ys - y0:ye - y0, xs - x0:xe - x0]
    return out


def _stain_shape(h: int, w: int, rng: np.random.Generator, target_px: float) -> np.ndarray:
    """Düzgün olmayan leke: radyal düşüş + düşük frekanslı gürültü eşiklemesi."""
    r = max(4.0, np.sqrt(target_px / np.pi))
    size = int(2.8 * r) + 9
    yy, xx = np.mgrid[:size, :size].astype(np.float32) - size / 2
    elong = rng.uniform(0.7, 1.4)
    rot = rng.uniform(0, np.pi)
    xr = (xx * np.cos(rot) + yy * np.sin(rot)) * elong
    yr = (-xx * np.sin(rot) + yy * np.cos(rot)) / elong
    radial = np.sqrt(xr ** 2 + yr ** 2) / r
    field = 1.0 - radial + 0.5 * _smooth_noise((size, size), size / 7, rng)
    return _place(field > 0, h, w, rng)


def _missing_shape(h: int, w: int, rng: np.random.Generator, target_px: float) -> np.ndarray:
    """Eksik bölge: düzensiz poligon ya da kalın fırça darbeleri."""
    if rng.random() < 0.5:
        n = int(rng.integers(6, 15))
        rad = np.sqrt(target_px / (np.pi * 0.75))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rr = rad * rng.uniform(0.55, 1.25, n)
        size = int(2.6 * rad) + 9
        pts = np.stack([size / 2 + rr * np.cos(ang), size / 2 + rr * np.sin(ang)], 1)
        local = np.zeros((size, size), np.uint8)
        cv2.fillPoly(local, [np.round(pts).astype(np.int32)], 1)
        return _place(local.astype(bool), h, w, rng)
    # Fırça darbeleri (Liu ve ark. 2018 düzensiz maskelerine benzer)
    bw = int(rng.integers(8, 26))
    mask = np.zeros((h, w), np.uint8)
    p = rng.uniform([0, 0], [w, h])
    ang = rng.uniform(0, 2 * np.pi)
    for _ in range(40):
        ang += rng.normal(0, 0.8)
        seg = rng.uniform(10, 45)
        q = p + seg * np.array([np.cos(ang), np.sin(ang)])
        cv2.line(mask, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), 1, bw)
        cv2.circle(mask, tuple(np.round(q).astype(int)), bw // 2, 1, -1)
        p = np.clip(q, 0, [w - 1, h - 1])
        if mask.sum() >= target_px:
            break
    return mask.astype(bool)


# ---------------------------------------------------------------------------
# Boyayıcılar: canvas (float32 H×W×3, 0–255) üzerine yerinde, yalnızca elem içinde
# ---------------------------------------------------------------------------
def _paint_scratch(canvas: np.ndarray, elem: np.ndarray, rng: np.random.Generator) -> None:
    v = rng.uniform(200, 255)
    color = np.clip(v + rng.normal(0, 6, 3), 0, 255).astype(np.float32)
    color = color + rng.normal(0, 6, canvas.shape).astype(np.float32)
    _blend(canvas, color, rng.uniform(0.6, 1.0) * _feather(elem, 0.7))


def _paint_tear(canvas: np.ndarray, elem: np.ndarray, rng: np.random.Generator) -> None:
    r = rng.uniform(228, 252)
    g = r - rng.uniform(4, 18)
    b = g - rng.uniform(8, 30)
    h, w = elem.shape
    texture = 6 * _smooth_noise((h, w), 2.5, rng)[..., None] + rng.normal(0, 3, (h, w, 1))
    color = (np.array([r, g, b], np.float32) + texture).astype(np.float32)
    color[_inner_rim(elem, 2)] += 12  # yırtık kenarında beyazımsı kâğıt lifleri
    _blend(canvas, np.clip(color, 0, 255), _feather(elem, 0.8))


_STAIN_COLORS = np.array([[150, 100, 40], [170, 130, 60], [120, 80, 40], [190, 160, 80], [140, 110, 70]], np.float32)


def _paint_stain(canvas: np.ndarray, elem: np.ndarray, rng: np.random.Generator) -> None:
    h, w = elem.shape
    base = _STAIN_COLORS[rng.integers(len(_STAIN_COLORS))] + rng.normal(0, 12, 3)
    base = np.clip(base, 0, 255).astype(np.float32)
    # Yarı saydam (alfa 0.5–0.9): doku tamamen silinmez. Renk ağırlıklı karışım + biraz çarpma
    # (multiply) etkisi; koyu zeminde de görünür kalsın diye renk payı baskın.
    target = 0.7 * base + 0.3 * canvas * (base / 255.0)
    rim = _inner_rim(elem, 3)
    target[rim] *= 0.75  # kahve halkası: kenar daha koyu
    alpha = rng.uniform(0.5, 0.9) * (0.8 + 0.2 * _smooth_noise((h, w), 6, rng))
    alpha = np.where(rim, np.minimum(alpha * 1.15, 0.95), alpha)
    _blend(canvas, target + rng.normal(0, 3, canvas.shape).astype(np.float32), alpha * _feather(elem, 1.2))


def _paint_missing(canvas: np.ndarray, elem: np.ndarray, rng: np.random.Generator) -> None:
    kind = rng.integers(3)
    v = {0: rng.uniform(0, 25), 1: rng.uniform(230, 255), 2: rng.uniform(100, 160)}[int(kind)]
    color = np.clip(v + rng.normal(0, 3, 3), 0, 255).astype(np.float32)
    color = color + rng.normal(0, 3, canvas.shape).astype(np.float32)
    _blend(canvas, color, _feather(elem, 0.6))


_SHAPES: dict[str, Callable] = {
    "scratch": _scratch_shape, "tear": _tear_shape, "stain": _stain_shape, "missing": _missing_shape,
}
_PAINTERS: dict[str, Callable] = {
    "scratch": _paint_scratch, "tear": _paint_tear, "stain": _paint_stain, "missing": _paint_missing,
}
_MIN_ELEMENT_PX = {"scratch": 40, "tear": 150, "stain": 60, "missing": 80}


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------
def sample_types(rng: np.random.Generator, severity: str,
                 n_types_probs=DEFAULT_N_TYPES_PROBS) -> list[str]:
    """1–3 farklı tür seçer. Yalnızca-çizik + yüksek şiddet elenir (ince çiziklerle %15–30 alan gerçekçi değil)."""
    while True:
        k = int(rng.choice(np.arange(1, len(n_types_probs) + 1), p=np.asarray(n_types_probs) / np.sum(n_types_probs)))
        chosen = set(rng.choice(DAMAGE_TYPES, size=k, replace=False).tolist())
        types = [t for t in DAMAGE_TYPES if t in chosen]
        if not (severity == "high" and types == ["scratch"]):
            return types


def _allocate(types: list[str], target: float, rng: np.random.Generator, scratch_max_share: float) -> np.ndarray:
    """Hedef alan oranını türlere paylaştırır; karışık örneklerde çizik payını sınırlar."""
    shares = rng.dirichlet(np.ones(len(types))) * target
    if "scratch" in types and len(types) > 1:
        i = types.index("scratch")
        cap = min(scratch_max_share, target)
        if shares[i] > cap:
            excess = shares[i] - cap
            shares[i] = cap
            others = [j for j in range(len(types)) if j != i]
            shares[others] += excess * shares[others] / shares[others].sum()
    return shares


def _try_synthesize(clean, rng, types, lo, hi, target, scratch_max_share):
    h, w = clean.shape[:2]
    n_px = h * w
    canvas = clean.astype(np.float32)
    class_mask = np.zeros((h, w), np.uint8)
    union = np.zeros((h, w), bool)
    budget = _allocate(types, target, rng, scratch_max_share) * n_px
    placed = np.zeros(len(types))
    scale = np.ones(len(types))  # reddedilen öğeden sonra o türün öğe boyutu küçülür
    area = 0
    for _ in range(_MAX_STEPS):
        if area >= target * n_px:
            break
        need = target * n_px - area
        rem = budget - placed
        i = int(np.argmax(rem)) if rem.max() > 0 else int(rng.choice(len(types), p=budget / budget.sum()))
        t = types[i]
        elem_px = min(max(rem[i], 0.3 * need), _MAX_ELEMENT_SHARE * n_px) * rng.uniform(0.5, 1.0) * scale[i]
        elem_px = max(elem_px, _MIN_ELEMENT_PX[t])
        elem = _SHAPES[t](h, w, rng, elem_px)
        new_area = int((union | elem).sum())
        if new_area == area:  # tamamen dışarıda ya da önceki hasarın içinde
            continue
        if new_area > hi * n_px:
            scale[i] *= 0.6
            continue
        _PAINTERS[t](canvas, elem, rng)
        class_mask[elem] = CLASS_IDS[t]
        union |= elem
        placed[i] += new_area - area
        area = new_area
    ratio = area / n_px
    return canvas, class_mask, union, ratio


def synthesize_damage(
    clean: np.ndarray,
    rng: np.random.Generator,
    types: list[str] | None = None,
    severity: str | None = None,
    *,
    severity_ranges: dict | None = None,
    n_types_probs=DEFAULT_N_TYPES_PROBS,
    scratch_max_share: float = DEFAULT_SCRATCH_MAX_SHARE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Temiz RGB uint8 görüntüye sentetik hasar ekler.

    types: None → 1–3 tür rastgele seçilir. severity: None → üç seviyeden biri eşit olasılıkla.
    Döner: (hasarlı RGB uint8, sınıf maskesi uint8 0–4, meta sözlüğü).
    """
    if clean.dtype != np.uint8 or clean.ndim != 3 or clean.shape[2] != 3:
        raise ValueError(f"RGB uint8 H×W×3 bekleniyordu, gelen: {clean.dtype} {clean.shape}")
    ranges = {k: tuple(v) for k, v in (severity_ranges or DEFAULT_SEVERITY_RANGES).items()}
    if severity is None:
        severity = str(rng.choice(SEVERITIES))
    if severity not in ranges:
        raise ValueError(f"Bilinmeyen şiddet: {severity}")
    if types is None:
        types = sample_types(rng, severity, n_types_probs)
    else:
        unknown = set(types) - set(DAMAGE_TYPES)
        if unknown or not types:
            raise ValueError(f"Geçersiz hasar türleri: {types}")
        types = [t for t in DAMAGE_TYPES if t in set(types)]
    lo, hi = ranges[severity]

    for _ in range(_MAX_ATTEMPTS):
        target = float(rng.uniform(lo, hi))
        canvas, class_mask, union, ratio = _try_synthesize(clean, rng, types, lo, hi, target, scratch_max_share)
        if lo <= ratio <= hi:
            break
    else:
        raise RuntimeError(f"Hedef alan aralığına ulaşılamadı: {severity} {types} → {ratio:.4f}")

    damaged = np.where(union[..., None], np.clip(np.rint(canvas), 0, 255), clean).astype(np.uint8)
    present = [t for t in DAMAGE_TYPES if (class_mask == CLASS_IDS[t]).any()]
    meta = {
        "types": present,
        "requested_types": types,
        "severity": severity,
        "area_ratio": round(float(ratio), 5),
        "target_ratio": round(target, 5),
        "type_ratios": {t: round(float((class_mask == CLASS_IDS[t]).mean()), 5) for t in present},
    }
    return damaged, class_mask, meta


# ---------------------------------------------------------------------------
# "Eski fotoğraf" efekti ve örnek üretimi
# ---------------------------------------------------------------------------
_SEPIA = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], np.float32)


def age_image(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Sepya + kontrast düşürme + film greni + hafif vinyet. Hasar değildir, GT'ye de uygulanır."""
    x = img.astype(np.float32)
    s = rng.uniform(0.3, 0.8)
    x = (1 - s) * x + s * np.clip(x @ _SEPIA.T, 0, 255)
    c = rng.uniform(0.7, 0.95)
    x = (x - x.mean()) * c + x.mean() + rng.uniform(-10, 15)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r2 = ((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2
    v = rng.uniform(0.0, 0.3)
    x *= (1 - v * np.clip(r2 / 2, 0, 1))[..., None]
    g = rng.uniform(2, 6)
    x += rng.normal(0, g, (h, w, 1)).astype(np.float32)
    info = {"sepia": round(s, 3), "contrast": round(c, 3), "vignette": round(v, 3), "grain": round(g, 3)}
    return np.clip(np.rint(x), 0, 255).astype(np.uint8), info


def random_crop(img: np.ndarray, size: int, rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    """size×size rastgele kırpıntı ve sol üst köşe [x, y]."""
    h, w = img.shape[:2]
    if h < size or w < size:
        raise ValueError(f"Görüntü ({h}×{w}) {size} pikselden küçük")
    y = int(rng.integers(0, h - size + 1))
    x = int(rng.integers(0, w - size + 1))
    return img[y:y + size, x:x + size].copy(), [x, y]


def damage_kwargs_from_config(cfg: dict) -> dict:
    """configs/default.yaml → synthesize_damage anahtar kelime argümanları."""
    d = cfg["damage"]
    return {
        "severity_ranges": {k: tuple(v) for k, v in d["severity_area_ratio"].items()},
        "n_types_probs": tuple(d.get("n_types_probs", DEFAULT_N_TYPES_PROBS)),
        "scratch_max_share": float(d.get("scratch_max_share", DEFAULT_SCRATCH_MAX_SHARE)),
    }


def make_sample(
    source: np.ndarray,
    rng: np.random.Generator,
    patch_size: int = 256,
    aging_prob: float = DEFAULT_AGING_PROB,
    severity: str | None = None,
    types: list[str] | None = None,
    hflip: bool = False,
    **damage_kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Kaynak görüntüden bir eğitim/değerlendirme örneği: (clean, damaged, class_mask, meta).

    Sıra sabittir (tekrarlanabilirlik için): kırp → (çevir) → (eskit) → hasar ekle.
    `clean` döndürülen GT'dir; eskitme uygulandıysa eskitilmiş hâlidir.
    """
    clean, crop_xy = random_crop(source, patch_size, rng)
    flipped = bool(hflip and rng.random() < 0.5)
    if flipped:
        clean = np.ascontiguousarray(clean[:, ::-1])
    aged = bool(rng.random() < aging_prob)
    aging = None
    if aged:
        clean, aging = age_image(clean, rng)
    damaged, class_mask, meta = synthesize_damage(clean, rng, types=types, severity=severity, **damage_kwargs)
    meta.update({"crop_xy": crop_xy, "aged": aged, "aging": aging})
    if hflip:
        meta["hflip"] = flipped
    return clean, damaged, class_mask, meta
