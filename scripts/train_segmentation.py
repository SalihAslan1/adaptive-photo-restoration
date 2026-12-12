"""Segmentasyon U-Net'i eğitimi (Kişi A).

    python scripts/train_segmentation.py --seed 0
    python scripts/train_segmentation.py --seed 0 --debug        # 1 epoch, birkaç kaynak, ~1 dk
    python scripts/train_segmentation.py --seed 0 --resume       # last.pt'den devam

Çıktılar: checkpoints/segmentation/seed{N}/{best,last}.pt, results/logs/seg_seed{N}.csv
--debug çıktıları ayrı klasörlere yazılır (segmentation_debug, seg_debug_seed{N}.csv).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.segmentation.train import train_segmentation  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--debug", action="store_true", help="configs/debug.yaml ile hızlı uçtan uca deneme")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader işçi sayısı (varsayılan: config)")
    ap.add_argument("--epochs", type=int, default=None, help="config'teki epoch sayısını ez")
    ap.add_argument("--resume", action="store_true", help="last.pt varsa kaldığı yerden devam et")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config("configs/debug.yaml" if args.debug else args.config)
    result = train_segmentation(cfg, args.seed, debug=args.debug, num_workers=args.workers,
                                epochs=args.epochs, resume=args.resume)
    print(f"Bitti: en iyi {result['select_metric']} = {result['best']:.4f} → {result['checkpoint']}")


if __name__ == "__main__":
    main()
