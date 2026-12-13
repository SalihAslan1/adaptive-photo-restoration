"""Seçicileri val'de eğitip testte sistem olarak karşılaştırır (Kişi A).

    python scripts/evaluate_selectors.py                    # val_pred → test_pred
    python scripts/evaluate_selectors.py --no-measure       # seçim süresini ölçme (hızlı deneme)
    python scripts/evaluate_selectors.py --val-only         # yalnız val: etiket dağılımı + RF CV (test beklemeden)

Girdiler: results/raw/{val,test}_{mask}.csv (scripts/run_benchmark.py), results/features_{val,test}_{mask}.csv
Çıktılar (results/tables/): selector_labels.csv, selectors.csv, selectors_by_severity.csv, selectors_per_seed.csv,
selector_params.csv, selector_confusion_rf.csv, ablation_features.csv
Şekiller (report/figures/): selector_importance.png, selector_confusion.png, selector_tradeoff.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from src.features.extract import FEATURE_NAMES  # noqa: E402
from src.selector import evaluate as ev  # noqa: E402
from src.selector import plots  # noqa: E402
from src.selector.labels import label_distribution  # noqa: E402
from src.selector.rf import RFSelector  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def fmt(summary: pd.DataFrame) -> pd.DataFrame:
    """Rapora hazır tablo: ortalama ± std."""
    out = pd.DataFrame(index=summary.index)
    spec = [("lpips_hole", "LPIPS_hole", 4), ("mae_hole", "MAE_hole", 2), ("psnr_hole", "PSNR_hole", 2),
            ("ssim", "SSIM", 4), ("total_ms", "Süre (ms)", 1), ("correct", "Etiket doğruluğu", 3)]
    for c, name, d in spec:
        out[name] = [f"{m:.{d}f} ± {s:.{d}f}" for m, s in zip(summary[f"{c}_mean"], summary[f"{c}_std"])]
    shares = [c[:-5] for c in summary.columns if c.startswith("share_") and c.endswith("_mean")]
    out["Seçim dağılımı (%)"] = [" / ".join(f"{summary.at[i, c + '_mean'] * 100:.0f}" for c in shares)
                                 for i in summary.index]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mask-source", default="pred")
    ap.add_argument("--no-measure", action="store_true")
    ap.add_argument("--val-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)

    cfg = load_config(args.config)
    sel, seeds = cfg["selector"], cfg["seeds"]
    res_dir = Path(cfg["paths"]["results"])
    tab, fig_dir = res_dir / "tables", ROOT / "report" / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    ms = args.mask_source
    val_bench = pd.read_csv(res_dir / "raw" / f"val_{ms}.csv", dtype={"sample_id": str, "source_id": str})
    val_feat = pd.read_csv(res_dir / f"features_val_{ms}.csv", dtype={"sample_id": str, "source_id": str})

    # 1) Etiket dağılımı ve ε duyarlılığı
    dist = label_distribution(val_bench, methods=sel["methods"], quality=sel["quality_metric"]).assign(split="val")
    if args.val_only:
        print("Val etiket dağılımı (%):\n", dist.to_string(index=False))
        val = ev.build_dataset(val_feat, val_bench, sel["epsilon"], sel["methods"], sel["quality_metric"])
        for s in seeds:
            v = val.xs(s, level="seed", drop_level=False)
            rf = RFSelector(FEATURE_NAMES, seed=s, **{k: sel["rf"][k] for k in ("n_estimators", "class_weight",
                                                                               "cv_folds")})
            rf.fit(v, v["label"], v["source_id"])
            print(f"seed {s}: RF CV doğruluğu {rf.cv_acc_:.3f} {rf.params_} · en önemli: "
                  f"{', '.join(rf.importances().index[:4])}")
        return

    test_bench = pd.read_csv(res_dir / "raw" / f"test_{ms}.csv", dtype={"sample_id": str, "source_id": str})
    test_feat = pd.read_csv(res_dir / f"features_test_{ms}.csv", dtype={"sample_id": str, "source_id": str})
    dist = pd.concat([dist, label_distribution(test_bench, methods=sel["methods"],
                                               quality=sel["quality_metric"]).assign(split="test")])
    dist.to_csv(tab / "selector_labels.csv", index=False)
    print("Etiket dağılımı (%):\n", dist.to_string(index=False), "\n")

    # 2) Sistem karşılaştırması
    res = ev.evaluate_systems(val_feat, val_bench, test_feat, test_bench, seeds, sel,
                              processed=cfg["paths"]["processed"], measure=not args.no_measure)
    per_seed = res["per_seed"]
    per_seed.round(6).to_csv(tab / "selectors_per_seed.csv", index=False)
    summary = ev.summarize(per_seed)
    summary.round(6).to_csv(tab / "selectors.csv")
    pd.concat({sev: ev.summarize(per_seed, sev) for sev in ev.SEVERITIES}).round(6).to_csv(
        tab / "selectors_by_severity.csv")
    print(f"Test sistemleri ({ms} maskesi, {summary['n_seeds'].max()} tohum):")
    print(fmt(summary).to_string(), "\n")
    for sev in ev.SEVERITIES:
        s = ev.summarize(per_seed, sev)
        print(f"  {sev:>6}: " + " · ".join(f"{n} {r['lpips_hole_mean']:.4f}/{r['total_ms_mean']:.0f}ms"
                                           for n, r in s.iterrows()))

    params = [{"seed": s, **{f"rule_{k}": v for k, v in res["rule"][s].params_.items()},
               "rule_val_acc": res["rule"][s].train_acc_, **{f"rf_{k}": v for k, v in res["rf"][s].params_.items()},
               "rf_cv_acc": res["rf"][s].cv_acc_, **res["overhead"][s]} for s in res["rf"]]
    pd.DataFrame(params).round(6).to_csv(tab / "selector_params.csv", index=False)
    print("\nSeçici parametreleri:\n", pd.DataFrame(params).round(3).to_string(index=False))

    cm = ev.confusion(res["test_labels"], res["choices"], "RF", sel["methods"])
    cm.to_csv(tab / "selector_confusion_rf.csv")
    print("\nRF karışıklık matrisi (test, tohumlar toplamı):\n", cm.to_string())

    # 3) Özellik ablasyonu
    abl = ev.ablation(val_feat, val_bench, test_feat, test_bench, list(res["rf"]), sel,
                      {s: rf.params_ for s, rf in res["rf"].items()})
    abl.round(6).to_csv(tab / "ablation_features.csv", index=False)
    print("\nÖzellik ablasyonu:\n", abl.round(4).to_string(index=False))

    # 4) Şekiller
    plots.importances(res["rf"], fig_dir / "selector_importance.png")
    plots.confusion(cm, "RF (test)", fig_dir / "selector_confusion.png")
    plots.tradeoff(summary, fig_dir / "selector_tradeoff.png")
    print(f"\nTablolar → {tab}\nŞekiller → {fig_dir}")


if __name__ == "__main__":
    main()
