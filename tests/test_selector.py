import numpy as np
import pandas as pd
import pytest

from src.features.extract import FEATURE_NAMES
from src.selector import evaluate as ev
from src.selector.baselines import FixedSelector, OracleSelector, RandomSelector
from src.selector.labels import label_distribution, make_labels
from src.selector.rf import RFSelector
from src.selector.rule_based import RuleSelector

METHODS = ["telea", "ns", "pconv"]


def _bench_row(sid, seed, method, lp, t, sev="low"):
    return {"sample_id": sid, "source_id": sid[:4], "seed": seed, "method": method, "severity": sev,
            "lpips_hole": lp, "mae_hole": lp * 100, "psnr_hole": 20.0, "psnr": 30.0, "ssim": 0.9, "lpips": lp / 10,
            "time_ms": t}


def test_make_labels_fastest_sufficient():
    rows = [
        # pconv en iyi ama telea %5 içinde → telea (en hızlı)
        _bench_row("0001_v00", 0, "telea", 0.102, 5), _bench_row("0001_v00", 0, "ns", 0.200, 6),
        _bench_row("0001_v00", 0, "pconv", 0.100, 25),
        # klasikler çok kötü → pconv
        _bench_row("0002_v00", 0, "telea", 0.30, 5), _bench_row("0002_v00", 0, "ns", 0.31, 6),
        _bench_row("0002_v00", 0, "pconv", 0.10, 25),
        # ns en iyi, telea yetersiz → ns
        _bench_row("0003_v00", 0, "telea", 0.20, 5), _bench_row("0003_v00", 0, "ns", 0.10, 6),
        _bench_row("0003_v00", 0, "pconv", 0.12, 25),
    ]
    lab = make_labels(pd.DataFrame(rows), 0.05, METHODS)["label"]
    assert lab.loc[("0001_v00", 0)] == "telea"
    assert lab.loc[("0002_v00", 0)] == "pconv"
    assert lab.loc[("0003_v00", 0)] == "ns"
    # ε = 0 → yalnızca kalitece en iyi
    lab0 = make_labels(pd.DataFrame(rows), 0.0, METHODS)["label"]
    assert lab0.loc[("0001_v00", 0)] == "pconv"
    d = label_distribution(pd.DataFrame(rows), eps_list=(0.0, 0.05), methods=METHODS)
    assert np.allclose(d[METHODS].sum(axis=1), 100, atol=0.2)


def _synthetic(n_src=30, per=6, seeds=(0, 1), rng_seed=0):
    """Küçük hasar → telea yeterli, ince-uzun → ns, büyük → pconv: seçici öğrenebilmeli."""
    rng = np.random.default_rng(rng_seed)
    feats, bench = [], []
    for s in seeds:
        for i in range(n_src):
            for v in range(per):
                sid = f"{i:04d}_v{v:02d}"
                kind = rng.integers(3)
                area = [0.02, 0.03, 0.2][kind] + rng.normal(0, 0.003)
                width = [4, 3, 30][kind] + rng.normal(0, 0.5)
                elong = [2, 20, 3][kind] + rng.normal(0, 0.5)
                f = {k: rng.random() for k in FEATURE_NAMES}
                f.update(sample_id=sid, source_id=f"{i:04d}", seed=s, severity=["low", "medium", "high"][kind],
                         area_ratio=area, width_max=width, elongation=elong)
                feats.append(f)
                q = {0: (0.10, 0.12, 0.10), 1: (0.15, 0.10, 0.10), 2: (0.30, 0.30, 0.10)}[int(kind)]
                for m, lp, t in zip(METHODS, q, (5, 6, 25)):
                    bench.append(_bench_row(sid, s, m, lp, t, f["severity"]))
    return pd.DataFrame(feats), pd.DataFrame(bench)


def test_rule_and_rf_learn_synthetic():
    feat, bench = _synthetic()
    data = ev.build_dataset(feat, bench, 0.05, METHODS)
    rule = RuleSelector().fit(data, data["label"])
    assert rule.train_acc_ > 0.95
    assert set(rule.predict(data)) <= set(METHODS)
    rf = RFSelector(FEATURE_NAMES, seed=0, n_estimators=30, cv_folds=3, n_jobs=1)
    rf.fit(data, data["label"], data["source_id"])
    assert rf.cv_acc_ > 0.9
    assert set(rf.importances().index[:3]) & {"area_ratio", "width_max", "elongation"}


def test_selectors_handle_single_class():
    feat, bench = _synthetic(n_src=6, per=2, seeds=(0,))
    data = ev.build_dataset(feat, bench, 0.05, METHODS)
    y = np.full(len(data), "pconv", dtype=object)
    rf = RFSelector(FEATURE_NAMES, seed=0, n_estimators=10, n_jobs=1).fit(data, y, data["source_id"])
    assert set(rf.predict(data)) == {"pconv"}
    assert set(RuleSelector().fit(data, y).predict(data)) == {"pconv"}


def test_baselines():
    X = pd.DataFrame({"a": range(5)}, index=pd.Index(list("abcde")))
    assert list(FixedSelector("ns").predict(X)) == ["ns"] * 5
    r = RandomSelector(METHODS, seed=1).predict(X)
    assert list(r) == list(RandomSelector(METHODS, seed=1).predict(X)) and set(r) <= set(METHODS)
    lab = pd.Series(["telea", "ns", "pconv", "ns", "telea"], index=X.index)
    assert list(OracleSelector(lab).predict(X)) == list(lab)


def test_evaluate_systems_end_to_end():
    feat, bench = _synthetic(n_src=20, per=4, seeds=(0, 1))
    sel = {"methods": METHODS, "epsilon": 0.05, "quality_metric": "lpips_hole",
           "rf": {"n_estimators": 20, "class_weight": "balanced", "cv_folds": 3}}
    res = ev.evaluate_systems(feat, bench, feat, bench, [0, 1], sel, measure=False)
    s = ev.summarize(res["per_seed"])
    assert s.loc["Oracle", "correct_mean"] == pytest.approx(1.0)
    # Oracle kalite-süre açısından sabit yöntemlerden kötü olamaz: hep pconv kadar iyi kalite, ondan hızlı
    assert s.loc["Oracle", "lpips_hole_mean"] <= s.loc["Hep pconv", "lpips_hole_mean"] * 1.05
    assert s.loc["Oracle", "time_ms_mean"] < s.loc["Hep pconv", "time_ms_mean"]
    assert s.loc["RF", "correct_mean"] > 0.9
    cm = ev.confusion(res["test_labels"], res["choices"], "RF", METHODS)
    assert cm.values.sum() == len(feat)
    abl = ev.ablation(feat, bench, feat, bench, [0, 1], sel, {s_: rf.params_ for s_, rf in res["rf"].items()})
    assert len(abl) == 5 and abl["n_features"].is_monotonic_increasing
