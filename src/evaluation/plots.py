"""Rapor şekilleri: kalite–süre, şiddete göre çizgi grafiği, nitel ızgara, başarısızlık ızgarası."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"telea": "#718096", "ns": "#2b6cb0", "pconv": "#c05621", "conv": "#2f855a"}
MARKERS = {"low": "o", "medium": "s", "high": "^"}
SEV_TR = {"low": "düşük", "medium": "orta", "high": "yüksek"}


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def quality_time(long: pd.DataFrame, save_path=None) -> plt.Figure:
    """x = süre (log), y = LPIPS_hole, renk = yöntem, şekil = şiddet (method_by_severity çıktısı)."""
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    d = long[long["severity"] != "all"]
    for _, r in d.iterrows():
        ax.errorbar(r["time_ms_mean"], r["lpips_hole_mean"], yerr=r["lpips_hole_std"], fmt=MARKERS[r["severity"]],
                    color=COLORS[r["method"]], ms=6, capsize=2)
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    ax.set_xticks([2, 3, 5, 10, 20, 30]); ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("süre / örnek (ms, CPU, log ölçek)"); ax.set_ylabel("LPIPS (hasarlı bölge) ↓")
    hm = [plt.Line2D([], [], color=c, marker="o", ls="", label=m) for m, c in COLORS.items() if m in set(d["method"])]
    hs = [plt.Line2D([], [], color="k", marker=mk, ls="", label=SEV_TR[s]) for s, mk in MARKERS.items()]
    ax.legend(handles=hm + hs, frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, save_path)


def severity_lines(long: pd.DataFrame, save_path=None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    d = long[long["severity"] != "all"]
    x = np.arange(3)
    for ax, (metric, label) in zip(axes, [("lpips_hole", "LPIPS_hole ↓"), ("mae_hole", "MAE_hole ↓")]):
        for m in d["method"].cat.categories if hasattr(d["method"], "cat") else sorted(set(d["method"])):
            r = d[d["method"] == m].set_index("severity").reindex(list(MARKERS))
            if r[f"{metric}_mean"].isna().all():
                continue
            ax.errorbar(x, r[f"{metric}_mean"], yerr=r[f"{metric}_std"], marker="o", color=COLORS[m], label=m,
                        capsize=2)
        ax.set_xticks(x, [SEV_TR[s] for s in MARKERS]); ax.set_xlabel("hasar şiddeti"); ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save(fig, save_path)


def image_grid(rows: list[list[np.ndarray]], col_titles: list[str], row_labels: list[str],
               save_path=None, cell: float = 1.9) -> plt.Figure:
    nr, nc = len(rows), len(col_titles)
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc, cell * nr + 0.3), squeeze=False)
    for i, row in enumerate(rows):
        for j, img in enumerate(row):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255 if img.ndim == 3 else 1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(col_titles[j], fontsize=8)
            if j == 0:
                ax.set_ylabel(row_labels[i], fontsize=7)
    fig.tight_layout(pad=0.3)
    return _save(fig, save_path)
