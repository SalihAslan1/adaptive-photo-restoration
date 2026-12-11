import numpy as np
import pytest
import torch

from src.damage.dataset import OnTheFlyDamageDataset
from src.damage.synth import (
    CLASS_IDS, DAMAGE_TYPES, DEFAULT_SEVERITY_RANGES, SEVERITIES, age_image, make_sample, synthesize_damage,
)


def _clean(seed=0, size=256):
    """Doku içeren sentetik temiz görüntü (DIV2K gerektirmez)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    base = np.stack([xx, yy, (xx + yy) // 2], -1) * 255 / size
    return np.clip(base + rng.normal(0, 10, base.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("severity", SEVERITIES)
@pytest.mark.parametrize("seed", range(8))
def test_mask_values_and_area_ratio(severity, seed):
    damaged, class_mask, meta = synthesize_damage(_clean(seed), np.random.default_rng(seed), severity=severity)
    assert damaged.dtype == np.uint8 and damaged.shape == (256, 256, 3)
    assert class_mask.dtype == np.uint8 and class_mask.shape == (256, 256)
    assert set(np.unique(class_mask).tolist()) <= {0, 1, 2, 3, 4}
    lo, hi = DEFAULT_SEVERITY_RANGES[severity]
    ratio = (class_mask > 0).mean()
    assert lo <= ratio <= hi
    assert meta["severity"] == severity
    assert abs(meta["area_ratio"] - ratio) < 1e-4


@pytest.mark.parametrize("seed", range(6))
def test_unmasked_pixels_unchanged(seed):
    clean = _clean(seed)
    damaged, class_mask, _ = synthesize_damage(clean, np.random.default_rng(seed))
    keep = class_mask == 0
    assert np.array_equal(damaged[keep], clean[keep])
    # hasarlı bölge gerçekten değişmiş olmalı (maske boş etiket değil)
    hole = class_mask > 0
    assert np.abs(damaged[hole].astype(int) - clean[hole].astype(int)).mean() > 5


def test_same_seed_same_output():
    a = synthesize_damage(_clean(), np.random.default_rng(123))
    b = synthesize_damage(_clean(), np.random.default_rng(123))
    c = synthesize_damage(_clean(), np.random.default_rng(124))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    assert not np.array_equal(a[1], c[1])


@pytest.mark.parametrize("damage_type", DAMAGE_TYPES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_single_type_only_its_class(damage_type, severity):
    _, class_mask, meta = synthesize_damage(
        _clean(1), np.random.default_rng(5), types=[damage_type], severity=severity
    )
    assert set(np.unique(class_mask).tolist()) == {0, CLASS_IDS[damage_type]}
    assert meta["types"] == [damage_type]


def test_meta_types_match_mask():
    for seed in range(10):
        _, class_mask, meta = synthesize_damage(_clean(seed), np.random.default_rng(seed))
        present = {CLASS_IDS[t] for t in meta["types"]}
        assert present == set(np.unique(class_mask).tolist()) - {0}


def test_auto_types_never_scratch_only_at_high():
    for seed in range(40):
        _, _, meta = synthesize_damage(_clean(), np.random.default_rng(seed), severity="high")
        assert meta["requested_types"] != ["scratch"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        synthesize_damage(_clean(), np.random.default_rng(0), types=["fire"])
    with pytest.raises(ValueError):
        synthesize_damage(_clean(), np.random.default_rng(0), severity="extreme")
    with pytest.raises(ValueError):
        synthesize_damage(_clean().astype(np.float32), np.random.default_rng(0))


def test_aging_deterministic_and_valid():
    a, info_a = age_image(_clean(), np.random.default_rng(3))
    b, info_b = age_image(_clean(), np.random.default_rng(3))
    assert np.array_equal(a, b) and info_a == info_b
    assert a.dtype == np.uint8 and a.shape == (256, 256, 3)


def test_make_sample_crop_and_gt():
    source = _clean(size=600)
    clean, damaged, class_mask, meta = make_sample(source, np.random.default_rng(0), 256, aging_prob=0.0)
    x, y = meta["crop_xy"]
    assert np.array_equal(clean, source[y:y + 256, x:x + 256]), "eskitme yoksa GT kaynağın kırpıntısıdır"
    assert np.array_equal(damaged[class_mask == 0], clean[class_mask == 0])
    _, _, _, meta_aged = make_sample(source, np.random.default_rng(0), 256, aging_prob=1.0)
    assert meta_aged["aged"] is True


def test_on_the_fly_dataset(tmp_path):
    from src.utils.io import write_image
    write_image(tmp_path / "DIV2K_train_HR" / "0001.png", _clean(size=300))
    ds = OnTheFlyDamageDataset(tmp_path, ["0001"], patch_size=256, patches_per_source=3, seed=0)
    assert len(ds) == 3
    item = ds[0]
    assert item["damaged"].shape == (3, 256, 256) and item["damaged"].dtype == torch.float32
    assert item["mask"].shape == (1, 256, 256)
    assert item["class_mask"].dtype == torch.int64
    assert 0.0 <= item["damaged"].min() and item["damaged"].max() <= 1.0
    assert torch.equal(item["mask"][0] > 0, item["class_mask"] > 0)
