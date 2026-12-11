"""DIV2K → train / val / test ayrımı (kaynak görüntüye göre, sızıntı önleme).

- DIV2K_train_HR 0001–0800 → tohumlu karıştırma → ilk 700 train, kalan 100 val
- DIV2K_valid_HR 0801–0900 → test
Aynı fotoğraftan çıkan bütün patch'ler aynı kümede kalır. Liste `data/splits.json`
dosyasına yazılır ve git'e eklenir.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TRAIN_DIR = "DIV2K_train_HR"
TEST_DIR = "DIV2K_valid_HR"


def _ids(folder: Path) -> list[str]:
    ids = sorted(p.stem for p in folder.glob("*.png"))
    if not ids:
        raise FileNotFoundError(f"PNG bulunamadı: {folder} (DIV2K indirildi mi? data/README.md)")
    return ids


def make_splits(raw_dir: str | Path, n_train: int = 700, n_val: int = 100, seed: int = 1234) -> dict:
    raw_dir = Path(raw_dir)
    pool = _ids(raw_dir / TRAIN_DIR)
    if len(pool) != n_train + n_val:
        raise ValueError(f"{TRAIN_DIR}: {len(pool)} görüntü var, {n_train}+{n_val} bekleniyordu")
    perm = np.random.default_rng(seed).permutation(pool).tolist()
    splits = {
        "seed": seed,
        "train": sorted(perm[:n_train]),
        "val": sorted(perm[n_train:]),
        "test": _ids(raw_dir / TEST_DIR),
    }
    check_disjoint(splits)
    return splits


def check_disjoint(splits: dict) -> None:
    """Kaynak görüntü kümeleri kesişmemeli (veri sızıntısı yok)."""
    tr, va, te = set(splits["train"]), set(splits["val"]), set(splits["test"])
    overlap = (tr & va) | (tr & te) | (va & te)
    if overlap:
        raise AssertionError(f"Kümeler arasında ortak kaynak görüntü var: {sorted(overlap)[:10]}")


def save_splits(splits: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=1)
        f.write("\n")


def load_splits(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        splits = json.load(f)
    check_disjoint(splits)
    return splits


def source_path(raw_dir: str | Path, source_id: str) -> Path:
    """Kaynak kimliğinden PNG yolu: 0001–0800 train klasöründe, 0801–0900 valid klasöründe."""
    folder = TRAIN_DIR if int(source_id) <= 800 else TEST_DIR
    return Path(raw_dir) / folder / f"{source_id}.png"
