"""Seçici şekilleri (rapor ve notebook)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ADAPTIVE = ("Kural tabanlı", "RF")


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def importances(rfs: dict, save_path=None) -> plt.Figure:
    imp = pd.DataFrame({s: rf.importances() for s, rf in rfs.items()})
    mean, std = imp.mean(axis=1).sort_values(), imp.std(axis=1, ddof=0)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.barh(mean.index, mean.values, xerr=std.reindex(mean.index).values, color="#2b6cb0", alpha=0.85,
            error_kw={"lw": 1, "capsize": 2})
    ax.set_xlabel(f"Gini önemi (ortalama ± std, {imp.shape[1]} tohum)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, save_path)


def confusion(cm: pd.DataFrame, title: str = "RF", save_path=None) -> plt.Figure:
    norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm.iat[i, j]}\n{norm.iat[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm.iat[i, j] > 0.6 else "black")
    ax.set_xticks(range(cm.shape[1]), cm.columns); ax.set_yticks(range(cm.shape[0]), cm.index)
    ax.set_xlabel("seçim"); ax.set_ylabel("etiket"); ax.set_title(title)
    fig.tight_layout()
    return _save(fig, save_path)


def tradeoff(summary: pd.DataFrame, save_path=None) -> plt.Figure:
    """Sistemlerin kalite–süre düzlemi (sol-alt iyi)."""
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for name, r in summary.iterrows():
        adaptive = name in ADAPTIVE
        ax.errorbar(r["total_ms_mean"], r["lpips_hole_mean"], xerr=r["total_ms_std"], yerr=r["lpips_hole_std"],
                    fmt="o" if adaptive else "s", ms=7 if adaptive else 5,
                    color="#c05621" if adaptive else ("#718096" if name != "Oracle" else "#2f855a"), capsize=2)
        ax.annotate(name, (r["total_ms_mean"], r["lpips_hole_mean"]), textcoords="offset points", xytext=(6, 4),
                    fontsize=8)
    ax.set_xlabel("ortalama süre / örnek (ms, CPU, seçim dahil)")
    ax.set_ylabel("ortalama LPIPS (hasarlı bölge) ↓")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, save_path)
