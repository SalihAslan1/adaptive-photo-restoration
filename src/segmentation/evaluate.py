"""Sabit val/test kümelerinde toplu tahmin ve segmentasyon değerlendirmesi.

`predict_split` bir modelle bir kümenin tamamını tahmin eder:
- her örneğin klasörüne `pred_mask_seed{N}.png` (binary 0/1) ve `pred_class_seed{N}.png` (0–4) yazar
- örnek başına Dice/IoU satırları döndürür (başarısızlık analizi için)
- küme geneli ve şiddet bazında karışıklık matrislerini biriktirir (mikro ortalama)

`summarize` tohum başına metrikleri ortalama ± std tablosuna çevirir.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.damage.dataset import FixedDamageDataset
from src.damage.synth import SEVERITIES
from src.segmentation.metrics import ConfusionMatrix, dice, iou
from src.segmentation.predict import predict_logits
from src.utils.io import write_mask

GROUPS = ("all",) + SEVERITIES


@torch.no_grad()
def predict_split(model, processed_dir, split: str, seed: int, batch_size: int = 64,
                  num_workers: int = 8, write: bool = True, limit: int | None = None):
    device = next(model.parameters()).device
    ds = FixedDamageDataset(processed_dir, split, limit=limit)
    meta = {r["sample_id"]: r for r in ds.rows}
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    cms = {g: ConfusionMatrix(5, device) for g in GROUPS}
    rows = []
    out_dir = Path(processed_dir) / split
    with ThreadPoolExecutor(8) as pool:
        futures = []
        for batch in dl:
            x = batch["damaged"].to(device, non_blocking=True)
            y = batch["class_mask"].to(device, non_blocking=True)
            pred = predict_logits(model, x).argmax(1)
            cms["all"].update(pred, y)
            sev = np.array(batch["severity"])
            for s in SEVERITIES:
                sel = torch.from_numpy(sev == s).to(device)
                if sel.any():
                    cms[s].update(pred[sel], y[sel])
            pred_np = pred.to(torch.uint8).cpu().numpy()
            gt_np = y.cpu().numpy()
            for sid, p, g in zip(batch["sample_id"], pred_np, gt_np):
                pb, gb = p > 0, g > 0
                r = meta[sid]
                rows.append({
                    "sample_id": sid, "source_id": r["source_id"], "split": split, "seed": seed,
                    "severity": r["severity"], "types": r["types"], "area_ratio": float(r["area_ratio"]),
                    "pred_area_ratio": float(pb.mean()), "dice_binary": dice(pb, gb), "iou_binary": iou(pb, gb),
                    "missed_ratio": float((gb & ~pb).sum() / max(gb.sum(), 1)),      # kaçırılan hasar oranı
                    "false_alarm_ratio": float((pb & ~gb).sum() / max(pb.sum(), 1)),  # yanlış alarm oranı
                })
                if write:
                    d = out_dir / sid
                    futures.append(pool.submit(write_mask, d / f"pred_mask_seed{seed}.png", pb.astype(np.uint8)))
                    futures.append(pool.submit(write_mask, d / f"pred_class_seed{seed}.png", p))
        for f in futures:
            f.result()  # yazma hatası varsa burada yükselsin
    metrics = {g: cms[g].compute() for g in GROUPS}
    return pd.DataFrame(rows), metrics


def metrics_long(metrics: dict, split: str, seed: int) -> pd.DataFrame:
    """{grup: {metrik: değer}} → uzun tablo (split, seed, group, metric, value)."""
    return pd.DataFrame([{"split": split, "seed": seed, "group": g, "metric": m, "value": v}
                         for g, ms in metrics.items() for m, v in ms.items()])


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    """Tohumlar üzerinden ortalama ± std (ddof=1)."""
    agg = long.groupby(["split", "group", "metric"], sort=False)["value"].agg(["mean", "std", "count"]).reset_index()
    return agg.rename(columns={"count": "n_seeds"})


def pretty_table(summary: pd.DataFrame, split: str) -> str:
    """Rapor için okunur tablo: satırlar grup, sütunlar metrik, hücre 'ort ± std'."""
    cols = ["dice_binary", "iou_binary", "dice_scratch", "dice_tear", "dice_stain", "dice_missing", "dice_macro"]
    s = summary[(summary.split == split) & summary.metric.isin(cols)].copy()
    s["cell"] = s.apply(lambda r: f"{r['mean']:.4f} ± {0 if np.isnan(r['std']) else r['std']:.4f}", axis=1)
    t = s.pivot(index="group", columns="metric", values="cell").reindex(list(GROUPS))[cols]
    return t.to_string()
