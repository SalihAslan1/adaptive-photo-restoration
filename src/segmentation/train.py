"""Segmentasyon U-Net'i eğitimi.

- Train: OnTheFlyDamageDataset (her epoch yeni hasar), val: diskteki sabit val kümesi (2000 örnek)
- AdamW + 1 epoch doğrusal ısınma + kosinüs LR, bf16 AMP (RTX 40 serisi; GradScaler gerekmez)
- Her epoch sonunda val kaybı ve Dice/IoU; `select_metric`'e göre en iyi checkpoint → best.pt
- Her epoch last.pt yazılır; `resume=True` ile kaldığı yerden devam eder (veri akışı birebir aynı olmaz)
- Epoch logu: results/logs/seg_seed{N}.csv (öğrenme eğrisi)

Not: cuDNN deterministik modda; bilineer büyütmenin CUDA geri yayılımı atomik toplama
kullandığı için iki koşu bit düzeyinde değil, yalnızca çok yakın sonuç verir.
"""
from __future__ import annotations

import csv
import math
import subprocess
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.damage.dataset import FixedDamageDataset, OnTheFlyDamageDataset
from src.damage.split import load_splits
from src.damage.synth import damage_kwargs_from_config
from src.segmentation.losses import CEDiceLoss
from src.segmentation.metrics import ConfusionMatrix
from src.segmentation.unet import UNet, count_parameters
from src.utils.config import PROJECT_ROOT
from src.utils.seed import make_generator, set_seed, worker_init_fn

LOG_FIELDS = [
    "epoch", "lr", "train_loss", "train_ce", "train_dice", "val_loss", "val_dice_binary", "val_iou_binary",
    "val_dice_macro", "val_dice_scratch", "val_dice_tear", "val_dice_stain", "val_dice_missing",
    "val_pixel_acc", "epoch_time_s",
]


def git_commit() -> str:
    try:
        # Commit edilmemiş değişiklik varsa "-dirty" eklenir: checkpoint hangi kodla eğitildi, dürüstçe kayıtlı kalsın
        return subprocess.check_output(["git", "describe", "--always", "--dirty", "--abbrev=7"],
                                       cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_dirs(cfg: dict, seed: int, debug: bool) -> tuple[Path, Path]:
    tag = "segmentation_debug" if debug else "segmentation"
    ckpt_dir = Path(cfg["paths"]["checkpoints"]) / tag / f"seed{seed}"
    log_path = Path(cfg["paths"]["results"]) / "logs" / (f"seg_debug_seed{seed}.csv" if debug else f"seg_seed{seed}.csv")
    return ckpt_dir, log_path


def build_loaders(cfg: dict, seed: int, debug: bool, num_workers: int):
    splits = load_splits(PROJECT_ROOT / "data" / "splits.json")
    train_ids = splits["train"][: cfg["data"]["n_debug_sources"]] if debug else splits["train"]
    train_ds = OnTheFlyDamageDataset(
        cfg["paths"]["raw"], train_ids, cfg["data"]["patch_size"], cfg["data"]["patches_per_source_train"],
        damage_kwargs_from_config(cfg), cfg["damage"].get("aging_prob", 0.3), seed=seed,
        cache_dir=PROJECT_ROOT / "data" / "cache" / "train_npy",
    )
    val_ds = FixedDamageDataset(cfg["paths"]["processed"], "val")
    bs = cfg["segmentation"]["batch_size"]
    persistent = num_workers > 0
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=not debug, num_workers=num_workers,
                          pin_memory=True, worker_init_fn=worker_init_fn, generator=make_generator(seed),
                          persistent_workers=persistent)
    val_dl = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=min(num_workers, 6),
                        pin_memory=True, persistent_workers=persistent)
    return train_dl, val_dl


def cosine_with_warmup(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> dict[str, float]:
    model.eval()
    cm = ConfusionMatrix(5, device)
    total, n = 0.0, 0
    for batch in loader:
        x = batch["damaged"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = batch["class_mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        total += loss_fn(logits, y)["loss"].item() * len(x)
        n += len(x)
        cm.update(logits.argmax(1), y)
    return {"val_loss": total / max(n, 1), **{f"val_{k}": v for k, v in cm.compute().items()}}


def train_segmentation(cfg: dict, seed: int, *, debug: bool = False, num_workers: int | None = None,
                       epochs: int | None = None, resume: bool = False) -> dict:
    scfg = cfg["segmentation"]
    epochs = epochs or scfg["epochs"]
    num_workers = scfg.get("num_workers", 8) if num_workers is None else num_workers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    ckpt_dir, log_path = run_dirs(cfg, seed, debug)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl = build_loaders(cfg, seed, debug, num_workers)
    model = UNet(n_classes=5, base=scfg.get("base_channels", 32)).to(device).to(memory_format=torch.channels_last)
    loss_fn = CEDiceLoss(scfg.get("class_weights"), scfg.get("dice_weight", 1.0)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=scfg["lr"], weight_decay=scfg.get("weight_decay", 1e-4))
    steps_per_epoch = len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_with_warmup(epochs * steps_per_epoch, steps_per_epoch))
    select = scfg.get("select_metric", "val_dice_binary")

    start_epoch, best = 1, -1.0
    last_path = ckpt_dir / "last.pt"
    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch, best = state["epoch"] + 1, state["best"]
        print(f"[seed {seed}] last.pt'den devam: epoch {start_epoch}, en iyi {select}={best:.4f}")
    elif log_path.exists():
        log_path.unlink()  # sıfırdan başlıyorsa eski logu sil

    commit = git_commit()
    print(f"[seed {seed}] {count_parameters(model) / 1e6:.2f}M parametre · {len(train_dl.dataset)} train örneği/epoch "
          f"· {len(val_dl.dataset)} val · {epochs} epoch · {device} · {num_workers} işçi · commit {commit}", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        sums = {"loss": 0.0, "ce": 0.0, "dice": 0.0}
        for batch in train_dl:
            x = batch["damaged"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = batch["class_mask"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
            out = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            sched.step()
            for k in sums:
                sums[k] += out[k].item()
        train = {f"train_{k}": v / steps_per_epoch for k, v in sums.items()}
        val = evaluate(model, val_dl, loss_fn, device)
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], **train, **val,
               "epoch_time_s": time.perf_counter() - t0}

        is_best = val[select] > best
        if is_best:
            best = val[select]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_metric": best, "select_metric": select,
                        "val": val, "config": cfg, "seed": seed, "git_commit": commit}, ckpt_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": epoch, "best": best, "config": cfg, "seed": seed, "git_commit": commit}, last_path)

        new = not log_path.exists()
        with open(log_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        print(f"[seed {seed}] epoch {epoch:>3}/{epochs} · loss {train['train_loss']:.4f} · val_loss {val['val_loss']:.4f} "
              f"· Dice bin {val['val_dice_binary']:.4f} macro {val['val_dice_macro']:.4f} "
              f"(çizik {val['val_dice_scratch']:.3f} yırtık {val['val_dice_tear']:.3f} leke {val['val_dice_stain']:.3f} "
              f"eksik {val['val_dice_missing']:.3f}) · {row['epoch_time_s']:.0f}s{' *' if is_best else ''}", flush=True)

    return {"best": best, "select_metric": select, "checkpoint": str(ckpt_dir / "best.pt"), "log": str(log_path)}
