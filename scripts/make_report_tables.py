"""Rapor tabloları ve şekilleri (benchmark CSV'lerinden). Seçici tabloları: scripts/evaluate_selectors.py

    python scripts/make_report_tables.py              # tablolar + şekiller + nitel ızgara + başarısızlık analizi
    python scripts/make_report_tables.py --no-images  # yalnız CSV tablolar ve grafikler (checkpoint gerekmez)

Tablolar (results/tables/): methods_by_severity_{gt,pred}.csv, wilcoxon_{gt,pred}.csv, mask_ablation.csv,
pconv_vs_conv.csv, failures.csv, ablation_delta.csv, complexity.csv
Şekiller (report/figures/): quality_time.png, severity_lines.png, qualitative.png, failures.png,
pconv_learning_curves.png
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


def images(cfg, res_dir: Path, fig_dir: Path, tab_dir: Path, seed: int = 0, n_fail: int = 5) -> None:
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


def complexity(cfg, res_dir: Path) -> pd.DataFrame:
    """Parametre, GFLOP (256×256, torch FlopCounterMode; MAC = FLOP/2) ve çıkarım süresi (CPU/GPU, medyan)."""
    import time
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from src.inpainting.wrapper import build_model
    from src.segmentation.unet import UNet

    x = torch.rand(1, 3, 256, 256)
    valid = (torch.rand(1, 1, 256, 256) > 0.1).float()
    models = {"U-Net segmentasyon": (UNet(n_classes=5, base=cfg["segmentation"].get("base_channels", 32)), (x,)),
              "PConv U-Net": (build_model("pconv", 32), (x, valid)),
              "Conv U-Net (ablasyon)": (build_model("conv", 32), (x, valid))}

    def timeit(m, args, device, n):
        m = m.to(device).eval(); a = [t.to(device) for t in args]
        with torch.no_grad():
            for _ in range(3):
                m(*a)
            ts = []
            for _ in range(n):
                if device == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter(); m(*a)
                if device == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1000)
        return float(np.median(ts))

    rows = []
    for name, (m, args) in models.items():
        m.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(*args)
        flops = fc.get_total_flops()
        rows.append({"model": name, "params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                     "GFLOPs": flops / 1e9, "GMACs": flops / 2e9, "cpu_ms": timeit(m, args, "cpu", 20),
                     "gpu_ms": timeit(m, args, "cuda", 50) if torch.cuda.is_available() else float("nan")})
    b = pd.read_csv(res_dir / "raw/test_gt.csv", **DT)
    for meth, name in [("telea", "Telea (OpenCV)"), ("ns", "Navier–Stokes (OpenCV)")]:
        rows.append({"model": name, "params_M": 0.0, "GFLOPs": float("nan"), "GMACs": float("nan"),
                     "cpu_ms": float(b.loc[b.method == meth, "time_ms"].median()), "gpu_ms": float("nan")})
    return pd.DataFrame(rows)


def pconv_curves(res_dir: Path, save_path) -> None:
    """PConv (3 tohum ortalaması, min–max bandı) ve Conv: train kaybı ve val MAE_hole."""
    import matplotlib.pyplot as plt
    logs = [pd.read_csv(res_dir / f"logs/pconv_seed{s}.csv") for s in (0, 1, 2)]
    conv = pd.read_csv(res_dir / "logs/conv_seed0.csv")
    n = min(len(d) for d in logs)
    ep = logs[0]["epoch"].values[:n]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, lab in [(axes[0], "train_loss", "train kaybı (Liu 2018 bileşik)"), (axes[1], "val_mae_hole", "val MAE_hole ↓")]:
        v = np.stack([d[col].values[:n] for d in logs])
        ax.plot(ep, v.mean(0), color="#c05621", lw=1.8, label="PConv (3 tohum)")
        ax.fill_between(ep, v.min(0), v.max(0), color="#c05621", alpha=0.2, lw=0)
        ax.plot(conv["epoch"], conv[col], color="#2f855a", lw=1.4, label="Conv (tohum 0)")
        ft = logs[0].loc[logs[0]["phase"] == "finetune", "epoch"]
        if len(ft):
            ax.axvspan(ft.min() - 0.5, ep.max() + 0.5, color="#a0aec0", alpha=0.15, lw=0, label="ince ayar (BN dondurma)")
        ax.set_xlabel("epoch"); ax.set_ylabel(lab); ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(17, 30); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")


def ablation_delta(tab: Path, B: dict) -> pd.DataFrame:
    """Rapor Tablo 3: ablasyonlar ve tam sisteme göre Δ (LPIPS_hole; pozitif Δ = kötüleşme)."""
    rows = []
    f = pd.read_csv(tab / "ablation_features.csv")
    full = f.iloc[-1]
    for _, r in f.iloc[::-1].iterrows():
        rows.append({"grup": "Seçici özellikleri (RF, test, pred)", "varyant": r["features"],
                     "lpips_hole": r["lpips_hole_mean"], "lpips_std": r["lpips_hole_std"], "acc": r["acc_mean"],
                     "delta_lpips": r["lpips_hole_mean"] - full["lpips_hole_mean"], "delta_acc": r["acc_mean"] - full["acc_mean"]})
    pv = an.pconv_vs_conv(B["gt"]).query("severity == 'all'").set_index("method")
    for m, name in [("pconv", "PConv (kısmi evrişim)"), ("conv", "Conv (sıradan evrişim + maske kanalı)")]:
        rows.append({"grup": "Kısmi evrişim (tohum 0, gt)", "varyant": name, "lpips_hole": pv.at[m, "lpips_hole"],
                     "lpips_std": 0.0, "mae_hole": pv.at[m, "mae_hole"],
                     "delta_lpips": pv.at[m, "lpips_hole"] - pv.at["pconv", "lpips_hole"],
                     "delta_mae": pv.at[m, "mae_hole"] - pv.at["pconv", "mae_hole"]})
    ma = an.mask_ablation(B).query("method == 'pconv'").set_index("mask_source")
    for src, name in [("gt", "GT maske (üst sınır)"), ("pred", "Tahmin maskesi (sistem)"), ("pred_dilated", "Tahmin + 3 px genişletme")]:
        rows.append({"grup": "Maske kaynağı (PConv, 3 tohum)", "varyant": name, "lpips_hole": ma.at[src, "lpips_hole_mean"],
                     "lpips_std": ma.at[src, "lpips_hole_std"], "mae_hole": ma.at[src, "mae_hole_mean"],
                     "delta_lpips": ma.at[src, "lpips_hole_mean"] - ma.at["pred", "lpips_hole_mean"],
                     "delta_mae": ma.at[src, "mae_hole_mean"] - ma.at["pred", "mae_hole_mean"]})
    return pd.DataFrame(rows)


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
    ad = ablation_delta(tab, B)
    ad.round(6).to_csv(tab / "ablation_delta.csv", index=False)
    print("Ablasyon (Δ):\n", ad.round(4).to_string(index=False), "\n")
    pconv_curves(res_dir, fig_dir / "pconv_learning_curves.png")
    cx = complexity(cfg, res_dir)
    cx.round(4).to_csv(tab / "complexity.csv", index=False)
    print("Karmaşıklık (256×256):\n", cx.round(3).to_string(index=False), "\n")
    if not args.no_images:
        images(cfg, res_dir, fig_dir, tab)
    print(f"Tablolar → {tab}\nŞekiller → {fig_dir}")


if __name__ == "__main__":
    main()
