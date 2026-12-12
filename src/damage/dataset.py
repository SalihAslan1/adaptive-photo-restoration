"""PyTorch Dataset sınıfları.

Her örnek aynı sözlük biçimindedir (segmentasyon ve inpainting eğitimi aynı veriyi kullanır):
    damaged     float32 3×H×W, 0–1   hasarlı girdi X
    clean       float32 3×H×W, 0–1   GT Y
    mask        float32 1×H×W        1 = hasarlı (PConv kendi içinde tersine çevirir)
    class_mask  int64   H×W          0 arka plan, 1 çizik, 2 yırtık, 3 leke, 4 eksik
    severity    str
FixedDamageDataset ayrıca `sample_id` döndürür.

Windows notu: num_workers > 0 ile DataLoader kullanan script'ler `if __name__ == "__main__":`
koruması içinde çalışmalı.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from src.damage.split import source_path
from src.damage.synth import DEFAULT_AGING_PROB, make_sample
from src.utils.io import read_image, read_mask


def to_tensors(clean: np.ndarray, damaged: np.ndarray, class_mask: np.ndarray) -> dict:
    return {
        "damaged": torch.from_numpy(damaged).permute(2, 0, 1).float().div_(255.0),
        "clean": torch.from_numpy(clean).permute(2, 0, 1).float().div_(255.0),
        "mask": torch.from_numpy((class_mask > 0).astype(np.float32))[None],
        "class_mask": torch.from_numpy(class_mask.astype(np.int64)),
    }


class OnTheFlyDamageDataset(Dataset):
    """Train: her çağrıda rastgele 256 kırpıntı + yatay çevirme + (eskitme) + yeni hasar.

    Uzunluk = kaynak sayısı × patches_per_source; yani bir epoch her kaynaktan ortalama
    o kadar patch görür. Rastgelelik her işçide `torch.initial_seed()`'den türetilir:
    `set_seed(s)` + `DataLoader(generator=make_generator(s), worker_init_fn=worker_init_fn)`
    ile aynı tohum aynı örnek akışını verir.

    cache_dir: `scripts/prepare_data.py` kaynakları burada .npy olarak saklar. Varsa bellek
    eşlemeli (mmap) okunur; 2K PNG'yi her seferinde çözmekten (~40 ms) çok daha hızlıdır.
    """

    def __init__(self, raw_dir, source_ids, patch_size: int = 256, patches_per_source: int = 8,
                 damage_kwargs: dict | None = None, aging_prob: float = DEFAULT_AGING_PROB,
                 seed: int = 0, hflip: bool = True, cache_dir=None):
        self.raw_dir = Path(raw_dir)
        self.source_ids = list(source_ids)
        self.patch_size = patch_size
        self.pps = patches_per_source
        self.damage_kwargs = damage_kwargs or {}
        self.aging_prob = aging_prob
        self.seed = seed
        self.hflip = hflip
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._rng = None
        self._rng_key = None

    def __len__(self) -> int:
        return len(self.source_ids) * self.pps

    def _get_rng(self) -> np.random.Generator:
        info = get_worker_info()
        key = (os.getpid(), info.id if info else -1)
        if self._rng_key != key:  # her işçide (ve ana süreçte) ayrı akış
            self._rng = np.random.default_rng([self.seed, torch.initial_seed() % 2**32])
            self._rng_key = key
        return self._rng

    def load_source(self, source_id: str) -> np.ndarray:
        if self.cache_dir is not None:
            npy = self.cache_dir / f"{source_id}.npy"
            if npy.exists():
                return np.load(npy, mmap_mode="r")
        return read_image(source_path(self.raw_dir, source_id))

    def __getitem__(self, idx: int) -> dict:
        sid = self.source_ids[idx // self.pps]
        rng = self._get_rng()
        clean, damaged, class_mask, meta = make_sample(
            self.load_source(sid), rng, self.patch_size, self.aging_prob, hflip=self.hflip, **self.damage_kwargs
        )
        out = to_tensors(clean, damaged, class_mask)
        out["severity"] = meta["severity"]
        return out


def read_index(processed_dir, split: str) -> list[dict]:
    """data/processed/{split}/index.csv satırları (sözlük listesi)."""
    with open(Path(processed_dir) / split / "index.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_fixed_sample(processed_dir, split: str, sample_id: str, pred_seed: int | None = None) -> dict:
    """Diskteki bir val/test örneğini numpy olarak okur (benchmark ve notebook için).

    Döner: clean, damaged (RGB uint8), class_mask (uint8 0–4), mask (uint8 0/1), meta.
    pred_seed verilirse segmentasyon tahminleri de eklenir: pred_mask, pred_class.
    """
    d = Path(processed_dir) / split / sample_id
    class_mask = read_mask(d / "mask.png")
    out = {
        "sample_id": sample_id,
        "clean": read_image(d / "clean.png"),
        "damaged": read_image(d / "damaged.png"),
        "class_mask": class_mask,
        "mask": (class_mask > 0).astype(np.uint8),
        "meta": json.loads((d / "meta.json").read_text(encoding="utf-8")),
    }
    if pred_seed is not None:
        out["pred_mask"] = read_mask(d / f"pred_mask_seed{pred_seed}.png")
        out["pred_class"] = read_mask(d / f"pred_class_seed{pred_seed}.png")
    return out


class FixedDamageDataset(Dataset):
    """Val/test: `scripts/prepare_data.py`'nin diske yazdığı sabit örnekler."""

    def __init__(self, processed_dir, split: str, limit: int | None = None):
        self.processed_dir = Path(processed_dir)
        self.split = split
        self.rows = read_index(processed_dir, split)
        if limit is not None:
            self.rows = self.rows[:limit]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        d = self.processed_dir / self.split / row["sample_id"]
        out = to_tensors(read_image(d / "clean.png"), read_image(d / "damaged.png"), read_mask(d / "mask.png"))
        out["severity"] = row["severity"]
        out["sample_id"] = row["sample_id"]
        return out
