"""Val/test kümelerinde toplu özellik çıkarımı → results/features_{split}_{mask_source}.csv

Tohum sütunu benchmark CSV'siyle aynı anlamdadır (results/README.md), seçici (sample_id, seed) ile birleştirir:
    gt            → seed = -1 (maske tohumdan bağımsız)
    pred          → seed = N: segmentasyon tohumu N'nin maskesi ve sınıf maskesi
    pred_dilated  → seed = N: aynı maske dilate_mask(·, dilate_px) ile genişletilmiş; tür oranları
                    genişletilmemiş sınıf maskesinden (genişleyen pikseller arka plan etiketli olduğundan)
`gt_area_ratio`: gerçek hasar oranı (analiz için). Özellik olan `area_ratio` ise seçiciye verilen maskeden gelir.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.damage.dataset import read_index
from src.features.extract import extract_features
from src.segmentation.predict import dilate_mask
from src.utils.io import read_image, read_mask

META_COLS = ["sample_id", "source_id", "split", "seed", "mask_source", "severity", "types", "gt_area_ratio"]


def _masks_for(d: Path, mask_source: str, seeds: list[int], dilate_px: int):
    """(seed, binary mask, class mask) üçlüleri."""
    if mask_source == "gt":
        cls = read_mask(d / "mask.png")
        return [(-1, (cls > 0).astype(np.uint8), cls)]
    out = []
    for s in seeds:
        cls = read_mask(d / f"pred_class_seed{s}.png")
        m = (cls > 0).astype(np.uint8)
        if mask_source == "pred_dilated":
            dil = dilate_mask(m, dilate_px)
            cls = np.where(m > 0, cls, 0).astype(np.uint8)   # tür oranı: genişlemiş alanda değil, tahmin edilen hasarda
            m = dil
        out.append((s, m, cls))
    return out


def _work(job: tuple) -> list[dict]:
    processed, split, rows, mask_source, seeds, dilate_px = job
    out = []
    for r in rows:
        d = Path(processed) / split / r["sample_id"]
        image = read_image(d / "damaged.png")
        for seed, m, cls in _masks_for(d, mask_source, seeds, dilate_px):
            out.append({
                "sample_id": r["sample_id"], "source_id": r["source_id"], "split": split, "seed": seed,
                "mask_source": mask_source, "severity": r["severity"], "types": r["types"],
                "gt_area_ratio": float(r["area_ratio"]), **extract_features(image, m, cls),
            })
    return out


def extract_split(processed, split: str, mask_source: str, seeds: list[int], dilate_px: int = 3,
                  workers: int = 8, limit: int | None = None) -> pd.DataFrame:
    rows = read_index(processed, split)
    if limit:
        rows = rows[:limit]
    chunk = max(1, len(rows) // (workers * 4))
    jobs = [(str(processed), split, rows[i:i + chunk], mask_source, seeds, dilate_px)
            for i in range(0, len(rows), chunk)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_work, jobs))
    else:
        parts = [_work(j) for j in jobs]
    df = pd.DataFrame([r for p in parts for r in p])
    return df.sort_values(["sample_id", "seed"]).reset_index(drop=True)
