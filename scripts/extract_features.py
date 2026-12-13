"""Özellik çıkarımı (Kişi A): seçicinin girdisi.

    python scripts/extract_features.py                                  # val+test × gt, pred, pred_dilated
    python scripts/extract_features.py --split val --mask-source pred
    python scripts/extract_features.py --debug                          # 20 örnek, dosya yazmaz

Çıktı: results/features_{split}_{mask_source}.csv (sütunlar ve tohum anlamı: src/features/batch.py)
pred/pred_dilated için önce scripts/predict_masks.py çalışmış olmalı.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.batch import extract_split  # noqa: E402
from src.features.extract import FEATURE_NAMES  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", nargs="+", default=["val", "test"])
    ap.add_argument("--mask-source", nargs="+", default=["gt", "pred", "pred_dilated"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    seeds, dilate_px = cfg["seeds"], cfg["evaluation"].get("dilate_px", 3)
    out_dir = Path(cfg["paths"]["results"])
    for split in args.split:
        for src in args.mask_source:
            t = time.perf_counter()
            df = extract_split(cfg["paths"]["processed"], split, src, seeds, dilate_px, args.workers,
                               limit=20 if args.debug else None)
            msg = f"[{split}/{src}] {len(df)} satır · {time.perf_counter() - t:.0f}s"
            if args.debug:
                print(msg)
                print(df[FEATURE_NAMES].describe().T[["mean", "min", "max"]].round(3).to_string())
                continue
            path = out_dir / f"features_{split}_{src}.csv"
            df.round(6).to_csv(path, index=False)
            print(f"{msg} → {path}", flush=True)


if __name__ == "__main__":
    main()
