"""Benchmark (Kişi B): yöntemleri val/test kümesinde çalıştırıp örnek başına metrikleri yazar.

    python scripts/run_benchmark.py --split val --mask-source gt
    python scripts/run_benchmark.py --split val --mask-source pred
    python scripts/run_benchmark.py --split test --mask-source all          # gt, pred, pred_dilated
    python scripts/run_benchmark.py --split val --mask-source gt --methods telea ns   # PConv beklemeden
    python scripts/run_benchmark.py --split val --mask-source gt --debug     # 10 örnek, ayrı CSV

Çıktı: results/raw/{split}_{mask_source}.csv (yarıda kalırsa aynı komut kaldığı yerden devam eder).
Checkpoint'i olmayan ağlar atlanır; eğitim bitince aynı komut yeniden çalıştırılınca yalnızca eksik satırlar eklenir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark import run_benchmark  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--mask-source", choices=["gt", "pred", "pred_dilated", "all"], required=True)
    ap.add_argument("--methods", nargs="+", default=["telea", "ns", "pconv", "conv"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="varsayılan: config seeds")
    ap.add_argument("--limit", type=int, default=None, help="yalnızca ilk N örnek")
    ap.add_argument("--device", default=None, help="ağlar için cuda/cpu (varsayılan: varsa cuda)")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--debug", action="store_true", help="10 örnek, results/raw/debug_*.csv")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    sources = ["gt", "pred", "pred_dilated"] if args.mask_source == "all" else [args.mask_source]
    for src in sources:
        out = None
        if args.debug:
            out = Path(cfg["paths"]["results"]) / "raw" / f"debug_{args.split}_{src}.csv"
        path = run_benchmark(cfg, args.split, src, methods=args.methods, seeds=args.seeds,
                             limit=10 if args.debug else args.limit, out_path=out,
                             use_lpips=not args.no_lpips, device=args.device)
        print(f"Bitti: {path}")


if __name__ == "__main__":
    main()
