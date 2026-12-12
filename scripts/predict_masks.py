"""Val/test tahmin maskeleri + segmentasyon tabloları (Kişi A).

Her tohumun best.pt modeliyle val ve test kümelerindeki her örnek için yazar:
    data/processed/{split}/{sample_id}/pred_mask_seed{N}.png    binary 0/1 (B'nin benchmark'ı bunu kullanır)
    data/processed/{split}/{sample_id}/pred_class_seed{N}.png   sınıf 0–4 (özellik çıkarımı, frac_* için)
"pred_dilated" maske kaynağı ayrıca yazılmaz: src.segmentation.predict.dilate_mask(mask, dilate_px) ile üretilir.

Tablolar:
    results/tables/segmentation.csv                 uzun biçim: split, group, metric, mean, std, n_seeds
    results/seg_per_sample_{split}.csv              örnek başına Dice/IoU, kaçırma ve yanlış alarm oranı
    report/figures/seg_learning_curves.png          öğrenme eğrileri (3 tohum)

Kullanım:
    python scripts/predict_masks.py
    python scripts/predict_masks.py --debug        # her kümeden 32 örnek, dosya yazmaz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from src.segmentation.evaluate import metrics_long, predict_split, pretty_table, summarize  # noqa: E402
from src.segmentation.plots import learning_curves  # noqa: E402
from src.segmentation.predict import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--debug", action="store_true", help="her kümeden 32 örnek, dosya yazmaz, tablo kaydetmez")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    seeds = args.seeds or cfg["seeds"]
    processed = cfg["paths"]["processed"]
    ckpt_root = Path(cfg["paths"]["checkpoints"]) / "segmentation"
    results = Path(cfg["paths"]["results"])
    t0 = time.perf_counter()

    longs, per_sample = [], {s: [] for s in args.splits}
    for seed in seeds:
        ckpt = ckpt_root / f"seed{seed}" / "best.pt"
        model = load_model(ckpt)
        for split in args.splits:
            t = time.perf_counter()
            rows, metrics = predict_split(model, processed, split, seed, args.batch_size, args.workers,
                                          write=not args.debug, limit=32 if args.debug else None)
            longs.append(metrics_long(metrics, split, seed))
            per_sample[split].append(rows)
            m = metrics["all"]
            print(f"[seed {seed}] {split:<4} {len(rows):>5} örnek · Dice bin {m['dice_binary']:.4f} "
                  f"macro {m['dice_macro']:.4f} · {time.perf_counter() - t:.0f}s", flush=True)
        del model

    summary = summarize(pd.concat(longs, ignore_index=True))
    for split in args.splits:
        print(f"\n=== {split} (ortalama ± std, {len(seeds)} tohum) ===")
        print(pretty_table(summary, split))

    if args.debug:
        print(f"\n--debug: dosya yazılmadı. Süre {time.perf_counter() - t0:.0f}s")
        return

    (results / "tables").mkdir(parents=True, exist_ok=True)
    summary.round(6).to_csv(results / "tables" / "segmentation.csv", index=False)
    for split, frames in per_sample.items():
        pd.concat(frames, ignore_index=True).round(6).to_csv(results / f"seg_per_sample_{split}.csv", index=False)
    logs = [results / "logs" / f"seg_seed{s}.csv" for s in seeds]
    learning_curves(logs, ROOT / "report" / "figures" / "seg_learning_curves.png")
    print(f"\nYazıldı: results/tables/segmentation.csv, results/seg_per_sample_*.csv, "
          f"report/figures/seg_learning_curves.png · toplam {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
