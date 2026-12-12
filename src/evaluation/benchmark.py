"""Benchmark koşucusu: her örnek × her yöntem × her tohum için metrik ve süre ölçer.

Çıktı: results/raw/{split}_{mask_source}.csv, örnek başına bir satır (şema: results/README.md).
CSV satır satır yazılır; yarıda kalırsa aynı komut kaldığı yerden devam eder (yapılmış satırlar atlanır).

Tohum anlamı (önemli, seçici bu sütuna göre eşleştirir):
    mask_source = gt          → Telea/NS seed = -1 (tohumdan bağımsız); PConv/Conv seed = ağ tohumu
    mask_source = pred(_dil.) → seed N = "sistem tohumu N": segmentasyon tohumu N'nin maskesi +
                                PConv/Conv tohumu N. Maske tohuma göre değiştiği için Telea/NS de
                                her tohum için ayrı satır alır.

Süre: yalnızca inpainter çağrısı ölçülür (metrikler hariç). GPU'da her yöntem için önce
`timing_warmup` ısınma turu atılır; Timer başta ve sonda cuda.synchronize çağırır.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from src.damage.dataset import load_fixed_sample, read_index
from src.evaluation.metrics import compute_metrics, get_lpips
from src.inpainting import get_inpainter
from src.segmentation.predict import dilate_mask
from src.utils.timer import Timer

FIELDS = ["sample_id", "source_id", "split", "method", "seed", "mask_source", "severity", "types", "area_ratio",
          "mask_ratio", "psnr", "ssim", "lpips", "psnr_hole", "mae_hole", "lpips_hole", "time_ms", "device"]
CLASSICAL = ("telea", "ns")
NEURAL = ("pconv", "conv")


def checkpoint_path(cfg: dict, method: str, seed: int) -> Path:
    return Path(cfg["paths"]["checkpoints"]) / "inpainting" / method / f"seed{seed}" / "best.pt"


def get_mask(sample: dict, mask_source: str, dilate_px: int) -> np.ndarray:
    if mask_source == "gt":
        return sample["mask"]
    if mask_source == "pred":
        return (sample["pred_mask"] > 0).astype(np.uint8)
    if mask_source == "pred_dilated":
        return dilate_mask((sample["pred_mask"] > 0).astype(np.uint8), dilate_px)
    raise ValueError(f"Bilinmeyen maske kaynağı: {mask_source}")


def plan_runs(cfg: dict, methods: list[str], seeds: list[int], mask_source: str,
              device: str | None) -> list[tuple[str, int, int | None, object]]:
    """(yöntem, csv_seed, pred_seed, inpainter) listesi. Checkpoint'i olmayan ağlar uyarıyla atlanır."""
    runs = []
    radius = cfg["inpainting"].get("classical_radius", 3)
    for method in methods:
        if method in CLASSICAL:
            inp = get_inpainter(method, radius=radius)
            if mask_source == "gt":
                runs.append((method, -1, None, inp))
            else:
                runs += [(method, s, s, inp) for s in seeds]
        elif method in NEURAL:
            for s in seeds:
                ck = checkpoint_path(cfg, method, s)
                if not ck.exists():
                    print(f"  ! {method} seed {s}: checkpoint yok ({ck}), atlanıyor")
                    continue
                inp = get_inpainter(method, checkpoint=ck, device=device)
                runs.append((method, s, None if mask_source == "gt" else s, inp))
        else:
            raise ValueError(f"Bilinmeyen yöntem: {method}")
    return runs


def _done_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["sample_id"], r["method"], int(r["seed"])) for r in csv.DictReader(f)}


def _warmup(inp, sample_img: np.ndarray, sample_mask: np.ndarray, n: int) -> None:
    if getattr(inp, "device", "cpu") == "cpu" or n <= 0:
        return
    for _ in range(n):
        inp(sample_img, sample_mask)
    inp.sync()


def run_benchmark(cfg: dict, split: str, mask_source: str, *, methods: list[str] | None = None,
                  seeds: list[int] | None = None, limit: int | None = None, out_path: str | Path | None = None,
                  use_lpips: bool = True, device: str | None = None, lpips_device: str | None = None) -> Path:
    import torch

    methods = methods or ["telea", "ns", "pconv", "conv"]
    seeds = cfg["seeds"] if seeds is None else seeds
    ecfg = cfg["evaluation"]
    dilate_px = ecfg.get("dilate_px", 3)
    processed = cfg["paths"]["processed"]
    out_path = Path(out_path or Path(cfg["paths"]["results"]) / "raw" / f"{split}_{mask_source}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = read_index(processed, split)
    if limit:
        rows = rows[:limit]
    lpips_device = lpips_device or ("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = get_lpips(lpips_device) if use_lpips else None

    runs = plan_runs(cfg, methods, seeds, mask_source, device)
    pred_seeds = sorted({p for _, _, p, _ in runs if p is not None})
    done = _done_keys(out_path)
    total = len(rows) * len(runs)
    print(f"[benchmark] {split}/{mask_source}: {len(rows)} örnek × {len(runs)} koşu = {total} satır "
          f"({len(done)} zaten var) → {out_path}", flush=True)
    if not runs:
        return out_path

    # Isınma (GPU): ilk örnekle
    first = load_fixed_sample(processed, split, rows[0]["sample_id"], pred_seed=pred_seeds[0] if pred_seeds else None)
    warm_mask = get_mask(first, "gt", dilate_px)
    for _, _, _, inp in runs:
        _warmup(inp, first["damaged"], warm_mask, ecfg.get("timing_warmup", 5))

    new_file = not out_path.exists()
    t_start, n_written = time.perf_counter(), 0
    with open(out_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, row in enumerate(rows, 1):
            sid = row["sample_id"]
            todo = [r for r in runs if (sid, r[0], r[1]) not in done]
            if not todo:
                continue
            base = load_fixed_sample(processed, split, sid)
            masks: dict[int | None, np.ndarray] = {}
            for p in {p for _, _, p, _ in todo}:
                if p is None:
                    masks[p] = get_mask(base, "gt", dilate_px)
                else:
                    s = load_fixed_sample(processed, split, sid, pred_seed=p)
                    masks[p] = get_mask(s, mask_source, dilate_px)
            for method, seed, p, inp in todo:
                mask = masks[p]
                cuda = str(getattr(inp, "device", "cpu")).startswith("cuda")
                with Timer(cuda_sync=cuda) as t:
                    out = inp(base["damaged"], mask)
                # Metrikler her zaman GT hasar maskesinde: tahmin maskesinin kaçırdığı pikseller de cezalandırılır
                m = compute_metrics(out, base["clean"], base["mask"], lpips_model=lpips_model, use_lpips=use_lpips)
                writer.writerow({
                    "sample_id": sid, "source_id": row["source_id"], "split": split, "method": method, "seed": seed,
                    "mask_source": mask_source, "severity": row["severity"], "types": row["types"],
                    "area_ratio": float(row["area_ratio"]), "mask_ratio": round(float(mask.mean()), 5),
                    **{k: round(v, 6) for k, v in m.items()}, "time_ms": round(t.ms, 3),
                    "device": "cuda" if cuda else "cpu",
                })
                n_written += 1
            f.flush()
            if i % 50 == 0 or i == len(rows):
                el = time.perf_counter() - t_start
                rate = n_written / max(el, 1e-9)
                left = total - len(done) - n_written
                print(f"  {i}/{len(rows)} örnek · {n_written} satır · {el / 60:.1f} dk · "
                      f"kalan ~{left / max(rate, 1e-9) / 60:.1f} dk", flush=True)
    return out_path
