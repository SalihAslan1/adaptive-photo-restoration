"""Benchmark CSV'lerinden rapor tabloları: yöntem × şiddet, Wilcoxon, maske ve kısmi evrişim ablasyonları.

Ortalama ± std her zaman TOHUMLAR üzerindendir: önce her tohumun ortalaması, sonra tohumlar arası ortalama ve std.
Klasik yöntemler gt maskesinde tek satırdır (seed = -1) → std = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SEVERITIES = ["low", "medium", "high"]
METHOD_ORDER = ["telea", "ns", "pconv", "conv"]


def by_seed(bench: pd.DataFrame, metrics: list[str], groups: list[str]) -> pd.DataFrame:
    return bench.groupby(groups + ["seed"])[metrics].mean().reset_index()


def mean_std(bench: pd.DataFrame, metrics: list[str], groups: list[str]) -> pd.DataFrame:
    s = by_seed(bench, metrics, groups)
    g = s.groupby(groups)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std"))
    out["n_seeds"] = s.groupby(groups)["seed"].nunique()
    return out


def method_by_severity(bench: pd.DataFrame, metrics=("lpips_hole", "mae_hole", "psnr_hole", "ssim", "time_ms")):
    """Uzun tablo: (yöntem, şiddet ∪ 'all') × metrik ortalama ± std."""
    metrics = list(metrics)
    allsev = mean_std(bench, metrics, ["method"]).assign(severity="all").set_index("severity", append=True)
    sev = mean_std(bench, metrics, ["method", "severity"])
    out = pd.concat([sev, allsev]).reset_index()
    out["method"] = pd.Categorical(out["method"], [m for m in METHOD_ORDER if m in set(out["method"])])
    out["severity"] = pd.Categorical(out["severity"], SEVERITIES + ["all"])
    return out.sort_values(["method", "severity"]).reset_index(drop=True)


def pretty(long: pd.DataFrame, metric: str, digits: int = 4) -> pd.DataFrame:
    """Geniş tablo: satır yöntem, sütun şiddet, hücre 'ortalama ± std'."""
    t = long.assign(cell=[f"{m:.{digits}f} ± {s:.{digits}f}" for m, s in zip(long[f"{metric}_mean"],
                                                                         long[f"{metric}_std"])])
    return t.pivot(index="method", columns="severity", values="cell")


def paired(bench: pd.DataFrame, a: str, b: str, metric: str) -> pd.DataFrame:
    """a ve b yöntemlerinin aynı (örnek, tohum) üzerindeki eşli değerleri. Klasik gt satırları (seed -1),
    ağın her tohumuyla eşlenir."""
    da, db = bench[bench["method"] == a], bench[bench["method"] == b]
    if (da["seed"] == -1).all() and not (db["seed"] == -1).all():
        da = db[["sample_id", "seed"]].merge(da.drop(columns="seed"), on="sample_id")
    if (db["seed"] == -1).all() and not (da["seed"] == -1).all():
        db = da[["sample_id", "seed"]].merge(db.drop(columns="seed"), on="sample_id")
    m = da.merge(db, on=["sample_id", "seed"], suffixes=("_a", "_b"))
    return m[["sample_id", "seed", "severity_a", f"{metric}_a", f"{metric}_b"]].rename(
        columns={"severity_a": "severity", f"{metric}_a": "a", f"{metric}_b": "b"})


def wilcoxon_table(bench: pd.DataFrame, pairs=(("telea", "pconv"), ("ns", "pconv"), ("pconv", "conv")),
                   metrics=("lpips_hole", "mae_hole")) -> pd.DataFrame:
    """Her şiddette eşli Wilcoxon. Tohumlar üzerinden: önce örnek başına tohum ortalaması (bağımsızlık için
    her örnek bir kez sayılır), sonra test."""
    rows = []
    methods = set(bench["method"])
    for a, b in pairs:
        if a not in methods or b not in methods:
            continue
        for metric in metrics:
            p = paired(bench, a, b, metric)
            p = p.groupby(["sample_id", "severity"])[["a", "b"]].mean().reset_index()
            for sev in SEVERITIES + ["all"]:
                q = p if sev == "all" else p[p["severity"] == sev]
                if len(q) < 10:
                    continue
                d = q["a"] - q["b"]
                stat = wilcoxon(q["a"], q["b"])
                rows.append({"a": a, "b": b, "metric": metric, "severity": sev, "n": len(q),
                             "mean_a": q["a"].mean(), "mean_b": q["b"].mean(), "median_diff": d.median(),
                             "b_better_share": float((d > 0).mean()) if metric != "psnr_hole" else float((d < 0).mean()),
                             "p": stat.pvalue})
    return pd.DataFrame(rows)


def mask_ablation(benches: dict[str, pd.DataFrame], metrics=("lpips_hole", "mae_hole")) -> pd.DataFrame:
    """Yöntem × maske kaynağı (gt / pred / pred_dilated)."""
    parts = [mean_std(b, list(metrics), ["method"]).assign(mask_source=src) for src, b in benches.items()]
    out = pd.concat(parts).reset_index()
    out["method"] = pd.Categorical(out["method"], [m for m in METHOD_ORDER if m in set(out["method"])])
    out["mask_source"] = pd.Categorical(out["mask_source"], list(benches))
    return out.sort_values(["method", "mask_source"]).reset_index(drop=True)


def pconv_vs_conv(bench: pd.DataFrame, seed: int = 0, metrics=("lpips_hole", "mae_hole", "psnr_hole", "time_ms")):
    """Aynı tohumda (adil karşılaştırma) PConv ve Conv, şiddete göre."""
    b = bench[bench["method"].isin(["pconv", "conv"]) & (bench["seed"] == seed)]
    t = b.groupby(["method", "severity"])[list(metrics)].mean()
    a = b.groupby("method")[list(metrics)].mean().assign(severity="all").set_index("severity", append=True)
    return pd.concat([t, a]).reset_index()
