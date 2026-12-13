"""Karşılaştırma seçicileri: sabit yöntem, rastgele, Oracle (etiketi bilen)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class FixedSelector:
    def __init__(self, method: str):
        self.method = method
        self.name = f"Hep {method}"

    def fit(self, X, y=None, groups=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.method, dtype=object)


class RandomSelector:
    def __init__(self, methods: list[str], seed: int = 0):
        self.methods, self.seed, self.name = list(methods), seed, "Rastgele"

    def fit(self, X, y=None, groups=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.random.default_rng(self.seed).choice(np.array(self.methods, dtype=object), size=len(X))


class OracleSelector:
    """Test etiketini doğrudan döndürür: seçici başarımının üst sınırı."""

    name = "Oracle"

    def __init__(self, labels: pd.Series):
        self.labels = labels

    def fit(self, X, y=None, groups=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.labels.reindex(X.index).to_numpy(dtype=object)
