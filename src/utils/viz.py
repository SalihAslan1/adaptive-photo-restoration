"""Notebook ve rapor için görselleştirme."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

import matplotlib.pyplot as plt
import numpy as np

# Sınıf maskesi renkleri: 0 arka plan, 1 çizik, 2 yırtık, 3 leke, 4 eksik
CLASS_COLORS = np.array(
    [[0, 0, 0], [255, 230, 0], [230, 60, 60], [150, 90, 30], [60, 140, 255]], dtype=np.uint8
)


def colorize_mask(class_mask: np.ndarray) -> np.ndarray:
    """Sınıf maskesini (0–4) RGB renk görüntüsüne çevirir."""
    return CLASS_COLORS[np.clip(class_mask, 0, len(CLASS_COLORS) - 1)]


def show_grid(
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None = None,
    ncols: int | None = None,
    cell_size: float = 2.6,
    save_path: str | Path | None = None,
    suptitle: str | None = None,
    show: bool | None = None,
) -> plt.Figure:
    """Görüntüleri ızgarada gösterir. 2B diziler gri, 3B diziler RGB çizilir.

    save_path verilirse 150 dpi PNG olarak kaydedilir. Notebook dışında (Agg arka ucu)
    pencere açılmaz.
    """
    n = len(images)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell_size * ncols, cell_size * nrows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        img = images[i]
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=max(1, int(img.max())))
        else:
            ax.imshow(img)
        if titles is not None and i < len(titles):
            ax.set_title(titles[i], fontsize=9)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show is None:
        show = matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps")
    if show:
        plt.show()
    return fig
