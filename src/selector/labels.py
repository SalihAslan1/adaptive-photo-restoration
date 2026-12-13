"""Benchmark CSV'sinden seçici etiketleri: "yeterli kalitedeki en hızlı yöntem".

    S = { m : q_m <= (1 + eps) · min_k q_k },   y = argmin_{m in S} t_m

Satır anahtarı (sample_id, seed): pred/pred_dilated benchmark'ında seed N = sistem tohumu N
(segmentasyon maskesi N + ağ tohumu N), özellik CSV'sindeki seed ile aynı anlamda.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["sample_id", "seed"]


def pivot(bench: pd.DataFrame, col: str, methods: list[str]) -> pd.DataFrame:
    """(sample_id, seed) × yöntem tablosu. Eksik yöntemi olan satırlar atılır."""
    p = bench[bench["method"].isin(methods)].pivot_table(index=KEY, columns="method", values=col, aggfunc="first")
    return p.reindex(columns=methods).dropna()


def make_labels(bench: pd.DataFrame, eps: float = 0.05, methods: list[str] | None = None,
                quality: str = "lpips_hole") -> pd.DataFrame:
    """Her (sample_id, seed) için etiket. Sütunlar: label, best_quality, n_sufficient."""
    methods = methods or ["telea", "ns", "pconv"]
    q = pivot(bench, quality, methods)
    t = pivot(bench, "time_ms", methods).reindex(q.index)
    ok = t.notna().all(axis=1)
    q, t = q[ok], t[ok]
    best = q.min(axis=1)
    # LPIPS_hole 0 olabilir (boş GT maskesi yok ama yine de): mutlak küçük tolerans ekle
    sufficient = q.le(best.values[:, None] * (1 + eps) + 1e-9, axis=0)
    t_masked = t.where(sufficient, np.inf)
    label = t_masked.idxmin(axis=1)
    return pd.DataFrame({"label": label, "best_quality": best, "n_sufficient": sufficient.sum(axis=1)})


def label_distribution(bench: pd.DataFrame, eps_list=(0.0, 0.02, 0.05, 0.10), methods=None,
                       quality: str = "lpips_hole") -> pd.DataFrame:
    """ε duyarlılığı: her ε için etiket oranları (%)."""
    methods = methods or ["telea", "ns", "pconv"]
    rows = []
    for e in eps_list:
        lab = make_labels(bench, e, methods, quality)["label"]
        share = lab.value_counts(normalize=True).reindex(methods, fill_value=0) * 100
        rows.append({"epsilon": e, **{m: round(v, 1) for m, v in share.items()}, "n": len(lab)})
    return pd.DataFrame(rows)
