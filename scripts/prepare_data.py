"""Veri hazırlığı (Kişi A):

1. data/splits.json: kaynak görüntüye göre train/val/test ayrımı (varsa aynı olduğu doğrulanır)
2. data/processed/{val,test}/: sabit tohumla (data_seed) üretilen hasarlı örnekler + index.csv
3. data/cache/train_npy/: train kaynaklarının .npy kopyası (eğitimde hızlı okuma; --no-cache ile atlanır)
4. report/figures/damage_examples.png: 4 tür × 3 şiddet örnek ızgarası

Her örnek kendi tohumuyla üretilir: default_rng([data_seed, kaynak_no, varyant]). Böylece sonuç
işçi sayısından ve sıradan bağımsızdır; iki kişi ayrı makinelerde aynı kümeyi üretir.
Şiddet dengeli dağıtılır: SEVERITIES[(varyant + kaynak_no) % 3].

Kullanım:
    python scripts/prepare_data.py                 # tam küme
    python scripts/prepare_data.py --debug         # configs/debug.yaml, birkaç kaynak, data/processed_debug
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.damage.split import load_splits, make_splits, save_splits, source_path  # noqa: E402
from src.damage.synth import (  # noqa: E402
    DAMAGE_TYPES, SEVERITIES, damage_kwargs_from_config, make_sample, random_crop, synthesize_damage,
)
from src.utils.config import load_config  # noqa: E402
from src.utils.io import read_image, write_image, write_mask  # noqa: E402

INDEX_FIELDS = ["sample_id", "source_id", "variant", "severity", "types", "area_ratio", "aged"]


def sample_rng(data_seed: int, source_id: str, variant: int) -> np.random.Generator:
    return np.random.default_rng([data_seed, int(source_id), variant])


def _make_source(job: dict) -> list[dict]:
    """Bir kaynak görüntünün tüm varyantlarını üretip diske yazar (işçi süreçte çalışır)."""
    src = read_image(source_path(job["raw_dir"], job["source_id"]))
    rows = []
    for v in range(job["n_variants"]):
        sid = job["source_id"]
        sample_id = f"{sid}_v{v:02d}"
        severity = SEVERITIES[(v + int(sid)) % len(SEVERITIES)]
        rng = sample_rng(job["data_seed"], sid, v)
        clean, damaged, class_mask, meta = make_sample(
            src, rng, job["patch_size"], job["aging_prob"], severity=severity, **job["damage_kwargs"]
        )
        meta = {"source_id": sid, "split": job["split"], "variant": v, **meta, "seed": job["data_seed"]}
        d = Path(job["out_dir"]) / sample_id
        write_image(d / "clean.png", clean)
        write_image(d / "damaged.png", damaged)
        write_mask(d / "mask.png", class_mask)
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        rows.append({
            "sample_id": sample_id, "source_id": sid, "variant": v, "severity": meta["severity"],
            "types": "+".join(meta["types"]), "area_ratio": meta["area_ratio"], "aged": int(meta["aged"]),
        })
    return rows


def _cache_source(job: tuple[str, str, str]) -> None:
    raw_dir, sid, cache_dir = job
    out = Path(cache_dir) / f"{sid}.npy"
    if not out.exists():
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, read_image(source_path(raw_dir, sid)))
        tmp.replace(out)


def build_split(split: str, ids: list[str], n_variants: int, cfg: dict, workers: int, overwrite: bool) -> list[dict]:
    out_dir = Path(cfg["paths"]["processed"]) / split
    if out_dir.exists():
        if not overwrite:
            raise SystemExit(f"{out_dir} zaten var. Yeniden üretmek için --overwrite kullanın.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    job = {
        "raw_dir": cfg["paths"]["raw"], "split": split, "out_dir": str(out_dir), "n_variants": n_variants,
        "patch_size": cfg["data"]["patch_size"], "data_seed": cfg["data"]["data_seed"],
        "aging_prob": cfg["damage"].get("aging_prob", 0.3), "damage_kwargs": damage_kwargs_from_config(cfg),
    }
    jobs = [{**job, "source_id": sid} for sid in ids]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(_make_source, jobs) for r in rs]
    rows.sort(key=lambda r: r["sample_id"])
    with open(out_dir / "index.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(split: str, rows: list[dict]) -> None:
    sev = Counter(r["severity"] for r in rows)
    types = Counter(t for r in rows for t in r["types"].split("+"))
    n_types = Counter(len(r["types"].split("+")) for r in rows)
    print(f"\n[{split}] {len(rows)} örnek, {len({r['source_id'] for r in rows})} kaynak")
    for s in SEVERITIES:
        ar = [r["area_ratio"] for r in rows if r["severity"] == s]
        print(f"  {s:<6} n={sev[s]:<5} alan oranı min/ort/maks = {min(ar):.3f} / {np.mean(ar):.3f} / {max(ar):.3f}")
    print("  tür sıklığı:", {t: types[t] for t in DAMAGE_TYPES})
    print("  tür sayısı :", dict(sorted(n_types.items())), "| eskitilmiş:", sum(r["aged"] for r in rows))


def example_grid(cfg: dict, splits: dict, path: Path) -> None:
    """Rapor şekli: satırlar = 4 hasar türü, sütunlar = 3 şiddet (hasarlı görüntü + sınıf maskesi)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils.viz import colorize_mask, show_grid

    rng = np.random.default_rng(cfg["data"]["data_seed"])
    kw = damage_kwargs_from_config(cfg)
    names = {"scratch": "Çizik", "tear": "Yırtık", "stain": "Leke", "missing": "Eksik bölge"}
    sev_names = {"low": "düşük", "medium": "orta", "high": "yüksek"}
    images, titles = [], []
    for i, t in enumerate(DAMAGE_TYPES):
        src = read_image(source_path(cfg["paths"]["raw"], splits["val"][i * 7 % len(splits["val"])]))
        for s in SEVERITIES:
            clean, _ = random_crop(src, cfg["data"]["patch_size"], rng)
            damaged, class_mask, meta = synthesize_damage(clean, rng, types=[t], severity=s, **kw)
            images += [damaged, colorize_mask(class_mask)]
            titles += [f"{names[t]}, {sev_names[s]} ({100 * meta['area_ratio']:.1f}%)", "maske"]
    fig = show_grid(images, titles, ncols=6, save_path=path, show=False)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--debug", action="store_true", help="configs/debug.yaml ile küçük küme")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="var olan val/test klasörlerini silip yeniden üret")
    ap.add_argument("--no-cache", action="store_true", help="train .npy önbelleğini oluşturma")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Türkçe karakterler log dosyasına yönlendirmede bozulmasın

    cfg = load_config("configs/debug.yaml" if args.debug else args.config)
    raw = cfg["paths"]["raw"]
    dcfg = cfg["data"]
    t0 = time.perf_counter()

    # 1. Ayrım
    splits = make_splits(raw, dcfg["n_train_sources"], dcfg["n_val_sources"], dcfg["data_seed"])
    splits_path = ROOT / "data" / "splits.json"
    if splits_path.exists():
        if load_splits(splits_path) != splits:
            raise SystemExit(f"{splits_path} yeni üretilen ayrımla aynı değil. Config değişti mi? Dosyayı kontrol edin.")
        print(f"splits.json mevcut ve aynı: {splits_path}")
    else:
        save_splits(splits, splits_path)
        print(f"splits.json yazıldı: {splits_path}")
    print(f"train {len(splits['train'])} · val {len(splits['val'])} · test {len(splits['test'])} kaynak")

    # 2. Sabit val/test kümeleri
    for split, key in (("val", "variants_per_source_val"), ("test", "variants_per_source_test")):
        ids = splits[split]
        if args.debug:
            ids = ids[: dcfg["n_debug_sources"]]
        rows = build_split(split, ids, dcfg[key], cfg, args.workers, args.overwrite)
        summarize(split, rows)

    # 3. Train önbelleği
    if not args.no_cache and not args.debug:
        cache_dir = ROOT / "data" / "cache" / "train_npy"
        cache_dir.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(_cache_source, [(raw, sid, str(cache_dir)) for sid in splits["train"]]))
        print(f"\ntrain önbelleği: {cache_dir} ({len(splits['train'])} .npy)")

    # 4. Örnek ızgarası
    fig_path = ROOT / "report" / "figures" / ("damage_examples_debug.png" if args.debug else "damage_examples.png")
    example_grid(cfg, splits, fig_path)
    print(f"örnek ızgarası: {fig_path}")
    print(f"\nToplam süre: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
