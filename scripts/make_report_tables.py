"""Rapor tabloları ve şekilleri (benchmark CSV'lerinden). Seçici tabloları: scripts/evaluate_selectors.py

    python scripts/make_report_tables.py              # tablolar + şekiller + nitel ızgara + başarısızlık analizi
    python scripts/make_report_tables.py --no-images  # yalnız CSV tablolar ve grafikler (checkpoint gerekmez)

Tablolar (results/tables/): methods_by_severity_{gt,pred}.csv, wilcoxon_{gt,pred}.csv, mask_ablation.csv,
pconv_vs_conv.csv, failures.csv
Şekiller (report/figures/): quality_time.png, severity_lines.png, qualitative.png, failures.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation import analysis as an  # noqa: E402
from src.evaluation import plots  # noqa: E402
from src.utils.config import load_config  # noqa: E402

DT = {"dtype": {"sample_id": str, "source_id": str}}


def rf_choices(cfg, res_dir: Path, seed: int) -> tuple[pd.Series, pd.Series]:
    """Test kümesinde tohum `seed` için RF seçimi ve etiket (evaluate_selectors ile aynı kurulum)."""
    from src.selector import evaluate as ev
    vb, tb = pd.read_csv(res_dir / "raw/val_pred.csv", **DT), pd.read_csv(res_dir / "raw/test_pred.csv", **DT)
    vf, tf = pd.read_csv(res_dir / "features_val_pred.csv", **DT), pd.read_csv(res_dir / "features_test_pred.csv", **DT)
    res = ev.evaluate_systems(vf, vb, tf, tb, [seed], cfg["selector"], measure=False)
    return res["choices"][seed]["RF"], res["test_labels"][seed]


def images(cfg, res_dir: Path, fig_dir: Path, tab_dir: Path, seed: int = 0, n_fail: int = 8) -> None:
    from src.damage.dataset import load_fixed_sample
    from src.evaluation.benchmark import checkpoint_path
    from src.inpainting import get_inpainter
    from src.utils.viz import colorize_mask

    processed = cfg["paths"]["processed"]
    inp = {m: get_inpainter(m) for m in ("telea", "ns")}
    for m in ("pconv", "conv"):
        ck = checkpoint_path(cfg, m, seed)
        if ck.exists():
            inp[m] = get_inpainter(m, checkpoint=ck)
    choice, label = rf_choices(cfg, res_dir, seed)
    tb = pd.read_csv(res_dir / "raw/test_pred.csv", **DT)
    tb = tb[tb["seed"] == seed]

    # Nitel ızgara: her şiddetten, RF'nin farklı yöntemler seçtiği örnekler (temsilî: medyan alan oranına yakın)
    rows, labels = [], []
    pc = tb[tb["method"] == "pconv"].set_index("sample_id")
    for sev in an.SEVERITIES:
        cand = pc[pc["severity"] == sev]
        cand = cand.iloc[(cand["area_ratio"] - cand["area_ratio"].median()).abs().argsort()[:40]]
        picks = []
        for want in ("pconv", "ns", "telea"):
            ids = [s for s in cand.index if choice.get((s, seed)) == want and s not in picks]
            if ids:
                picks.append(ids[0])
            if len(picks) == 2:
                break
        for sid in picks:
            s = load_fixed_sample(processed, "test", sid, pred_seed=seed)
            m = (s["pred_mask"] > 0).astype(np.uint8)
            outs = [inp[k](s["damaged"], m) for k in ("telea", "ns", "pconv")]
            ch = choice[(sid, seed)]
            rows.append([s["damaged"], colorize_mask(s["pred_class"]), *outs, s["clean"]])
            labels.append(f"{sid} · {an_sev(sev)}\nRF → {ch}")
    plots.image_grid(rows, ["hasarlı", "tahmin maskesi", "Telea", "NS", "PConv", "GT"], labels,
                     fig_dir / "qualitative.png")

    # Başarısızlık analizi: adaptif sistemin (RF) en kötü örnekleri
    lp = tb.pivot_table(index="sample_id", columns="method", values="lpips_hole")
    sel = pd.Series({sid: lp.at[sid, choice[(sid, seed)]] for sid in lp.index})
    best = lp[["telea", "ns", "pconv"]].min(axis=1)
    seg = pd.read_csv(res_dir / "seg_per_sample_test.csv", **DT)
    seg = seg[seg["seed"] == seed].set_index("sample_id")
    worst = sel.sort_values(ascending=False).index[:n_fail]
    frows, flabels, recs = [], [], []
    for sid in worst:
        s = load_fixed_sample(processed, "test", sid, pred_seed=seed)
        m = (s["pred_mask"] > 0).astype(np.uint8)
        ch = choice[(sid, seed)]
        out = inp[ch](s["damaged"], m)
        dice = float(seg.at[sid, "dice_binary"])
        missed = float(seg.at[sid, "missed_ratio"])
        regret = float(sel[sid] - best[sid])
        if dice < 0.9 or missed > 0.1:
            reason = "maske"
        elif ch != label[(sid, seed)] and regret > 0.02:
            reason = "seçici"
        else:
            reason = "hasar büyük"
        recs.append({"sample_id": sid, "severity": seg.at[sid, "severity"], "types": seg.at[sid, "types"],
                     "area_ratio": float(seg.at[sid, "area_ratio"]), "dice": dice, "missed_ratio": missed,
                     "rf_choice": ch, "label": label[(sid, seed)], "lpips_hole": float(sel[sid]),
                     "best_lpips_hole": float(best[sid]), "reason": reason})
        frows.append([s["damaged"], colorize_mask(s["class_mask"]), colorize_mask(s["pred_class"]), out, s["clean"]])
        flabels.append(f"{sid} · {an_sev(recs[-1]['severity'])}\n{ch} · LPIPS {sel[sid]:.2f} · {reason}")
    pd.DataFrame(recs).round(4).to_csv(tab_dir / "failures.csv", index=False)
    plots.image_grid(frows, ["hasarlı", "GT maske", "tahmin maskesi", "çıktı (RF)", "GT"], flabels,
                     fig_dir / "failures.png")
    print(pd.DataFrame(recs).round(3).to_string(index=False))


def an_sev(s: str) -> str:
    return plots.SEV_TR.get(s, s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results"])
    tab, fig_dir = res_dir / "tables", ROOT / "report" / "figures"
    B = {s: pd.read_csv(res_dir / "raw" / f"test_{s}.csv", **DT) for s in ["gt", "pred", "pred_dilated"]}

    for src in ["gt", "pred"]:
        long = an.method_by_severity(B[src])
        long.round(6).to_csv(tab / f"methods_by_severity_{src}.csv", index=False)
        print(f"== Test, {src} maskesi · LPIPS_hole (ortalama ± std, tohumlar)\n{an.pretty(long, 'lpips_hole').to_string()}")
        print(f"MAE_hole\n{an.pretty(long, 'mae_hole', 2).to_string()}\n")
        w = an.wilcoxon_table(B[src])
        w.round(6).to_csv(tab / f"wilcoxon_{src}.csv", index=False)
        if src == "gt":
            plots.quality_time(long, fig_dir / "quality_time.png")
            plots.severity_lines(long, fig_dir / "severity_lines.png")
    print("Wilcoxon (gt):\n", pd.read_csv(tab / "wilcoxon_gt.csv").round(4).to_string(index=False), "\n")
    ma = an.mask_ablation(B)
    ma.round(6).to_csv(tab / "mask_ablation.csv", index=False)
    print("Maske ablasyonu:\n", ma.round(4).to_string(index=False), "\n")
    pv = an.pconv_vs_conv(B["gt"])
    pv.round(6).to_csv(tab / "pconv_vs_conv.csv", index=False)
    print("PConv vs Conv (gt, tohum 0):\n", pv.round(4).to_string(index=False), "\n")
    if not args.no_images:
        images(cfg, res_dir, fig_dir, tab)
    print(f"Tablolar → {tab}\nŞekiller → {fig_dir}")


if __name__ == "__main__":
    main()
