"""Seçicilerin val'de eğitilip testte sistem olarak değerlendirilmesi.

Her sistem tohumu N için: val (seed N maskeleri) → eğitim, test (seed N maskeleri) → değerlendirme.
Seçilen yöntemin çıktısı benchmark'tan okunur (yeniden inpainting yok); süreye seçim maliyeti eklenir:
özellik çıkarımı + sınıflandırıcı (tek örnek, tek çekirdek). Segmentasyon süresi bütün sistemlerde ortak
olduğu için eklenmez.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.extract import FEATURE_GROUPS, FEATURE_NAMES, extract_features
from src.selector.baselines import FixedSelector, OracleSelector, RandomSelector
from src.selector.labels import KEY, make_labels, pivot
from src.selector.rf import RFSelector
from src.selector.rule_based import RuleSelector

METRICS = ["lpips_hole", "mae_hole", "psnr_hole", "psnr", "ssim", "lpips", "time_ms"]
SEVERITIES = ["low", "medium", "high"]


def build_dataset(features: pd.DataFrame, bench: pd.DataFrame, eps: float, methods: list[str],
                  quality: str = "lpips_hole") -> pd.DataFrame:
    """Özellik + etiket tablosu, index (sample_id, seed)."""
    lab = make_labels(bench, eps, methods, quality)
    f = features.set_index(KEY)
    return f.join(lab, how="inner")


def choose_metrics(bench: pd.DataFrame, choice: pd.Series, methods: list[str]) -> pd.DataFrame:
    """choice: index (sample_id, seed) → yöntem. Seçilen yöntemin metrik satırları."""
    out = {}
    for col in METRICS:
        p = pivot(bench, col, methods).reindex(choice.index)
        idx = p.columns.get_indexer(choice.to_numpy())
        out[col] = p.to_numpy()[np.arange(len(p)), idx]
    return pd.DataFrame(out, index=choice.index)


def measure_overhead(processed, split: str, sample_ids: list[str], seed: int, rf: RFSelector | None,
                     n: int = 100) -> dict:
    """Seçim maliyeti (ms/örnek): özellik çıkarımı ve tek örnek RF tahmini."""
    from src.damage.dataset import load_fixed_sample

    feat_ms, rows = [], []
    for sid in sample_ids[:n]:
        s = load_fixed_sample(processed, split, sid, pred_seed=seed)
        cls = s["pred_class"]
        m = (cls > 0).astype(np.uint8)
        t = time.perf_counter()
        feats = extract_features(s["damaged"], m, cls)
        feat_ms.append((time.perf_counter() - t) * 1000)
        rows.append(feats)
    out = {"features_ms": float(np.median(feat_ms)), "rule_ms": 0.0, "rf_ms": float("nan")}
    if rf is not None:
        X = pd.DataFrame(rows)
        rf.model_.set_params(n_jobs=1)
        rf.predict(X.iloc[:1])                               # ısınma
        ts = []
        for i in range(min(len(X), 50)):
            t = time.perf_counter()
            rf.predict(X.iloc[i:i + 1])
            ts.append((time.perf_counter() - t) * 1000)
        out["rf_ms"] = float(np.median(ts))
        rf.model_.set_params(n_jobs=-1)
    return out


def evaluate_systems(val_feat: pd.DataFrame, val_bench: pd.DataFrame, test_feat: pd.DataFrame,
                     test_bench: pd.DataFrame, seeds: list[int], cfg_sel: dict, processed=None,
                     measure: bool = True) -> dict:
    """Bütün sistemleri her tohumda değerlendirir.

    Dönüş: per_seed (sistem × tohum × şiddet metrikleri), rf (tohum → RFSelector), rule (tohum → RuleSelector),
    choices (tohum → {sistem: Series}), test_labels (tohum → Series), overhead (tohum → dict).
    """
    methods, eps = cfg_sel["methods"], cfg_sel["epsilon"]
    quality = cfg_sel.get("quality_metric", "lpips_hole")
    rf_cfg = cfg_sel.get("rf", {})
    val = build_dataset(val_feat, val_bench, eps, methods, quality)
    test = build_dataset(test_feat, test_bench, eps, methods, quality)
    rows, res = [], {"rf": {}, "rule": {}, "choices": {}, "test_labels": {}, "overhead": {}}
    for s in seeds:
        v = val.xs(s, level="seed", drop_level=False)
        t = test.xs(s, level="seed", drop_level=False)
        if len(v) == 0 or len(t) == 0:
            print(f"  ! seed {s}: val {len(v)} / test {len(t)} satır, atlanıyor")
            continue
        rf = RFSelector(FEATURE_NAMES, seed=s, n_estimators=rf_cfg.get("n_estimators", 300),
                        class_weight=rf_cfg.get("class_weight", "balanced"), cv_folds=rf_cfg.get("cv_folds", 5))
        rf.fit(v, v["label"], v["source_id"])
        rule = RuleSelector().fit(v, v["label"])
        systems = [FixedSelector(m) for m in methods] + [RandomSelector(methods, seed=s), rule, rf,
                                                         OracleSelector(t["label"])]
        ov = {"features_ms": 0.0, "rule_ms": 0.0, "rf_ms": 0.0}
        if measure and processed is not None:
            ov = measure_overhead(processed, "test", t.index.get_level_values("sample_id").tolist(), s, rf)
        res["overhead"][s] = ov
        res["rf"][s], res["rule"][s], res["test_labels"][s] = rf, rule, t["label"]
        res["choices"][s] = {}
        for sys_ in systems:
            choice = pd.Series(sys_.predict(t), index=t.index)
            res["choices"][s][sys_.name] = choice
            m = choose_metrics(test_bench, choice, methods)
            extra = {"Kural tabanlı": ov["features_ms"] + ov["rule_ms"], "RF": ov["features_ms"] + ov["rf_ms"]}
            m["select_ms"] = extra.get(sys_.name, 0.0)
            m["total_ms"] = m["time_ms"] + m["select_ms"]
            m["correct"] = (choice == t["label"]).astype(float)
            for c in methods:
                m[f"share_{c}"] = (choice == c).astype(float)
            m["severity"] = t["severity"].to_numpy()
            for sev in ["all"] + SEVERITIES:
                mm = m if sev == "all" else m[m["severity"] == sev]
                agg = mm.drop(columns="severity").mean().to_dict()
                rows.append({"system": sys_.name, "seed": s, "severity": sev, "n": len(mm), **agg})
    res["per_seed"] = pd.DataFrame(rows)
    res["val_label_counts"] = val["label"].value_counts().to_dict()
    return res


def summarize(per_seed: pd.DataFrame, severity: str = "all") -> pd.DataFrame:
    """Sistem başına tohumlar üzerinde ortalama ± std (sıra: tabloda verilen sistem sırası)."""
    d = per_seed[per_seed["severity"] == severity]
    order = list(dict.fromkeys(d["system"]))
    cols = ["lpips_hole", "mae_hole", "psnr_hole", "ssim", "time_ms", "select_ms", "total_ms", "correct"]
    cols += [c for c in d.columns if c.startswith("share_")]
    g = d.groupby("system")[cols]
    mean, std = g.mean().reindex(order), g.std(ddof=0).reindex(order)
    out = mean.add_suffix("_mean").join(std.add_suffix("_std"))
    out.insert(0, "n_seeds", d.groupby("system")["seed"].nunique().reindex(order))
    return out


def ablation(val_feat, val_bench, test_feat, test_bench, seeds, cfg_sel, rf_params: dict) -> pd.DataFrame:
    """RF'yi birikimli özellik gruplarıyla eğitir (hiperparametre: tam modelin tohum başına seçtiği)."""
    methods, eps = cfg_sel["methods"], cfg_sel["epsilon"]
    quality = cfg_sel.get("quality_metric", "lpips_hole")
    val = build_dataset(val_feat, val_bench, eps, methods, quality)
    test = build_dataset(test_feat, test_bench, eps, methods, quality)
    steps, feats, rows = [], [], []
    for g in ["area", "width", "geometry", "context", "type"]:
        feats = feats + FEATURE_GROUPS[g]
        steps.append(("+".join(list(FEATURE_GROUPS)[:len(steps) + 1]), list(feats)))
    for name, fs in steps:
        for s in seeds:
            v = val.xs(s, level="seed", drop_level=False)
            t = test.xs(s, level="seed", drop_level=False)
            if len(v) == 0 or len(t) == 0:
                continue
            rf = RFSelector(fs, seed=s, n_estimators=cfg_sel.get("rf", {}).get("n_estimators", 300),
                            class_weight=cfg_sel.get("rf", {}).get("class_weight", "balanced"))
            rf.model_ = rf._make(**rf_params[s]).fit(v[fs].to_numpy(), v["label"].to_numpy(dtype=object))
            choice = pd.Series(rf.predict(t), index=t.index)
            m = choose_metrics(test_bench, choice, methods)
            rows.append({"features": name, "n_features": len(fs), "seed": s,
                         "acc": float((choice == t["label"]).mean()), "lpips_hole": m["lpips_hole"].mean(),
                         "mae_hole": m["mae_hole"].mean(), "time_ms": m["time_ms"].mean()})
    d = pd.DataFrame(rows)
    g = d.groupby(["features", "n_features"], sort=False)[["acc", "lpips_hole", "mae_hole", "time_ms"]]
    return g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reset_index()


def confusion(labels: dict, choices: dict, system: str, methods: list[str]) -> pd.DataFrame:
    """Tohumlar üzerinden toplanmış karışıklık matrisi (satır: etiket, sütun: seçim)."""
    y = pd.concat([labels[s] for s in labels])
    p = pd.concat([choices[s][system] for s in labels])
    return pd.crosstab(pd.Categorical(y, methods), pd.Categorical(p, methods),
                       rownames=["etiket"], colnames=["seçim"], dropna=False)
