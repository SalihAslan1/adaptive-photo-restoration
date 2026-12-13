"""Random Forest seçici. Hiperparametreler GroupKFold ile seçilir (grup = kaynak görüntü):
aynı fotoğrafın varyantları hem eğitim hem doğrulama katlamasına düşmez."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

PARAM_GRID = [{"max_depth": d, "min_samples_leaf": l} for d in (8, 16, None) for l in (1, 5, 20)]


class RFSelector:
    name = "RF"

    def __init__(self, features: list[str], seed: int = 0, n_estimators: int = 300,
                 class_weight: str | None = "balanced", cv_folds: int = 5, n_jobs: int = -1):
        self.features, self.seed = list(features), seed
        self.n_estimators, self.class_weight, self.cv_folds, self.n_jobs = n_estimators, class_weight, cv_folds, n_jobs
        self.model_: RandomForestClassifier | None = None

    def _make(self, **params) -> RandomForestClassifier:
        return RandomForestClassifier(n_estimators=self.n_estimators, class_weight=self.class_weight,
                                      random_state=self.seed, n_jobs=self.n_jobs, **params)

    def fit(self, X: pd.DataFrame, y, groups):
        Xf, y, groups = X[self.features].to_numpy(), np.asarray(y, dtype=object), np.asarray(groups)
        folds = min(self.cv_folds, len(np.unique(groups)))
        self.cv_results_ = []
        if folds >= 2 and len(np.unique(y)) > 1:
            splits = list(GroupKFold(n_splits=folds).split(Xf, y, groups))
            for params in PARAM_GRID:
                accs = []
                for tr, va in splits:
                    m = self._make(**params).fit(Xf[tr], y[tr])
                    accs.append(float((m.predict(Xf[va]) == y[va]).mean()))
                self.cv_results_.append({**params, "cv_acc": float(np.mean(accs)), "cv_std": float(np.std(accs))})
            best = max(self.cv_results_, key=lambda r: r["cv_acc"])
            self.params_ = {k: best[k] for k in ("max_depth", "min_samples_leaf")}
            self.cv_acc_ = best["cv_acc"]
        else:                                    # tek sınıf ya da tek grup: CV yapılamaz
            self.params_, self.cv_acc_ = {"max_depth": None, "min_samples_leaf": 1}, float("nan")
        self.model_ = self._make(**self.params_).fit(Xf, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.features].to_numpy()).astype(object)

    def importances(self) -> pd.Series:
        return pd.Series(self.model_.feature_importances_, index=self.features).sort_values(ascending=False)
