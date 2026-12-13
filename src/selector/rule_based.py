"""Eşik tabanlı seçici (yorumlanabilir taban çizgisi).

    if width_max <= w_t and area_ratio <= a_t:
        return "ns" if elongation >= e_t else "telea"     # küçük/ince hasar → klasik
    else:
        return "pconv"

Eşikler val kümesinde ızgara aramasıyla, etiket doğruluğu en yüksek olacak şekilde seçilir
(etiket kalite–süre ödünleşimini zaten içerir). Eşit doğrulukta ilk bulunan (küçük eşik) kalır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class RuleSelector:
    name = "Kural tabanlı"

    def __init__(self, n_grid: int = 12):
        self.n_grid = n_grid
        self.params_: dict | None = None

    @staticmethod
    def _apply(w, a, e, wt, at, et) -> np.ndarray:
        small = (w <= wt) & (a <= at)
        return np.where(small, np.where(e >= et, "ns", "telea"), "pconv").astype(object)

    def fit(self, X: pd.DataFrame, y, groups=None):
        y = np.asarray(y, dtype=object)
        w, a, e = (X[c].to_numpy() for c in ("width_max", "area_ratio", "elongation"))
        qs = np.linspace(0, 1, self.n_grid)
        grid_w = np.unique(np.r_[np.quantile(w, qs), -1.0])      # -1: kural hiç klasik seçmez
        grid_a = np.unique(np.quantile(a, qs))
        grid_e = np.unique(np.r_[np.quantile(e, qs), np.inf])    # inf: hiç NS seçmez
        best = (-1.0, None)
        for wt in grid_w:
            for at in grid_a:
                small = (w <= wt) & (a <= at)
                for et in grid_e:
                    pred = np.where(small, np.where(e >= et, "ns", "telea"), "pconv")
                    acc = float((pred == y).mean())
                    if acc > best[0]:
                        best = (acc, (float(wt), float(at), float(et)))
        self.train_acc_ = best[0]
        self.params_ = dict(zip(("width_max", "area_ratio", "elongation"), best[1]))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = self.params_
        return self._apply(X["width_max"].to_numpy(), X["area_ratio"].to_numpy(), X["elongation"].to_numpy(),
                           p["width_max"], p["area_ratio"], p["elongation"])
