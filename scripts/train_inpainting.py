"""Inpainting ağı eğitimi (Kişi B).

    python scripts/train_inpainting.py --model pconv --seed 0
    python scripts/train_inpainting.py --model conv  --seed 0        # ablasyon: normal Conv U-Net
    python scripts/train_inpainting.py --model pconv --seed 0 --debug   # 1 epoch, birkaç kaynak
    python scripts/train_inpainting.py --model pconv --seed 0 --resume  # last.pt'den devam

Çıktılar: checkpoints/inpainting/{model}/seed{N}/{best,last}.pt, results/logs/{model}_seed{N}.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inpainting.train import train_inpainting  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", choices=["pconv", "conv"], default="pconv")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--debug", action="store_true", help="configs/debug.yaml ile hızlı uçtan uca deneme")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="config'teki epoch sayısını ez")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config("configs/debug.yaml" if args.debug else args.config)
    res = train_inpainting(cfg, args.model, args.seed, debug=args.debug, num_workers=args.workers,
                           epochs=args.epochs, resume=args.resume)
    print(f"Bitti: en iyi val MAE_hole = {res['best']:.3f} → {res['checkpoint']}")


if __name__ == "__main__":
    main()
