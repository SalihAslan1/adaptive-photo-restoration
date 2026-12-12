"""Segmentasyon şekilleri (rapor ve notebook)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def learning_curves(log_paths: list[str | Path], save_path: str | Path | None = None) -> plt.Figure:
    """Tohum loglarından öğrenme eğrisi: sol kayıp (train/val), sağ val Dice (binary/makro).

    Çizgi tohum ortalaması, gölge tohumların min–max aralığı (log ölçekte ±std negatife taşabildiği için).
    """
    logs = [pd.read_csv(p) for p in log_paths]
    n = min(len(d) for d in logs)
    epochs = logs[0]["epoch"].values[:n]

    def band(ax, col, label, color):
        v = np.stack([d[col].values[:n] for d in logs])
        ax.plot(epochs, v.mean(0), label=label, color=color, lw=1.8)
        ax.fill_between(epochs, v.min(0), v.max(0), color=color, alpha=0.2, lw=0)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    band(a1, "train_loss", "train kaybı", "#2b6cb0")
    band(a1, "val_loss", "val kaybı", "#c05621")
    a1.set_yscale("log")
    a1.set_xlabel("epoch"); a1.set_ylabel("CE + λ(1 − Dice)"); a1.legend(frameon=False)
    band(a2, "val_dice_binary", "val Dice (binary)", "#2f855a")
    band(a2, "val_dice_macro", "val Dice (makro, 4 sınıf)", "#6b46c1")
    a2.set_ylim(0.5, 1.0)
    a2.set_xlabel("epoch"); a2.set_ylabel("Dice"); a2.legend(frameon=False, loc="lower right")
    for a in (a1, a2):
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Segmentasyon U-Net öğrenme eğrileri ({len(logs)} tohum: ortalama, gölge min–maks)", fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
