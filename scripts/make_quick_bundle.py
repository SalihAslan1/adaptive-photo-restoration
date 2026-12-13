"""Notebook'un QUICK modu için küçük paket: ilk N test örneği + tohum 0 checkpoint'leri → zip.

    python scripts/make_quick_bundle.py                 # → quick_bundle.zip (proje kökü), N = 50

Zip proje köküne açılınca data/processed/test/ ve checkpoints/ yerine oturur. Drive'a yüklenip linki
notebook'un ilk hücresindeki QUICK_BUNDLE_URL'e yazılır. DIV2K türevi olduğu için yalnızca değerlendirmeyle paylaşılır.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "quick_bundle.zip"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    test = ROOT / "data" / "processed" / "test"
    with open(test / "index.csv", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)[:args.n]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    ckpts = [ROOT / "checkpoints" / "segmentation" / "seed0" / "best.pt",
             ROOT / "checkpoints" / "inpainting" / "pconv" / "seed0" / "best.pt",
             ROOT / "checkpoints" / "inpainting" / "conv" / "seed0" / "best.pt"]
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/processed/test/index.csv", buf.getvalue())
        for r in rows:
            for p in sorted((test / r["sample_id"]).iterdir()):
                z.write(p, p.relative_to(ROOT).as_posix())
        for c in ckpts:
            z.write(c, c.relative_to(ROOT).as_posix())
    print(f"{args.out}: {len(rows)} örnek + {len(ckpts)} checkpoint, {Path(args.out).stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
