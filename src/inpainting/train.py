"""PConv U-Net (ve ablasyon için Conv U-Net) eğitimi.

- Train: A'nın OnTheFlyDamageDataset'i (her epoch yeni hasar), maske = GT maske
- Val: diskteki sabit val kümesinin ilk `val_limit` örneği (hız için); seçim metriği val MAE_hole (düşük iyi)
- Adam (Liu ve ark.), bf16 AMP. Son `finetune_epochs` epoch'ta encoder BN dondurulur ve LR düşürülür
  (makaledeki ince ayar adımı)
- Her epoch last.pt, en iyi val MAE_hole → best.pt; `resume=True` ile kaldığı yerden devam
- Epoch logu: results/logs/{model}_seed{N}.csv (öğrenme eğrisi)

Segmentasyon eğitimiyle (src/segmentation/train.py) aynı düzen ve aynı yardımcılar kullanılır.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.damage.dataset import FixedDamageDataset, OnTheFlyDamageDataset
from src.damage.split import load_splits
from src.damage.synth import damage_kwargs_from_config
from src.inpainting.losses import InpaintingLoss
from src.inpainting.pconv import hole_to_valid
from src.inpainting.wrapper import build_model
from src.segmentation.train import git_commit
from src.utils.config import PROJECT_ROOT
from src.utils.seed import make_generator, set_seed, worker_init_fn

LOG_FIELDS = [
    "epoch", "lr", "phase", "train_loss", "train_valid", "train_hole", "train_perceptual", "train_style", "train_tv",
    "val_mae_hole", "val_psnr_hole", "val_l1_hole", "epoch_time_s",
]


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def run_dirs(cfg: dict, model_name: str, seed: int, debug: bool) -> tuple[Path, Path]:
    tag = f"{model_name}_debug" if debug else model_name
    ckpt_dir = Path(cfg["paths"]["checkpoints"]) / "inpainting" / tag / f"seed{seed}"
    log_path = Path(cfg["paths"]["results"]) / "logs" / f"{tag}_seed{seed}.csv"
    return ckpt_dir, log_path


def build_loaders(cfg: dict, seed: int, debug: bool, num_workers: int, batch_size: int, val_limit: int | None):
    splits = load_splits(PROJECT_ROOT / "data" / "splits.json")
    train_ids = splits["train"][: cfg["data"]["n_debug_sources"]] if debug else splits["train"]
    train_ds = OnTheFlyDamageDataset(
        cfg["paths"]["raw"], train_ids, cfg["data"]["patch_size"], cfg["data"]["patches_per_source_train"],
        damage_kwargs_from_config(cfg), cfg["damage"].get("aging_prob", 0.3), seed=seed,
        cache_dir=PROJECT_ROOT / "data" / "cache" / "train_npy",
    )
    val_ds = FixedDamageDataset(cfg["paths"]["processed"], "val")
    if val_limit and len(val_ds) > val_limit:
        # Kaynaklara yayılsın diye eşit aralıklı alt küme (ilk N örnek yalnızca birkaç kaynaktan gelirdi)
        step = len(val_ds) / val_limit
        val_ds = Subset(val_ds, [int(i * step) for i in range(val_limit)])
    persistent = num_workers > 0
    pin = torch.cuda.is_available()
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=not debug,
                          num_workers=num_workers, pin_memory=pin, worker_init_fn=worker_init_fn,
                          generator=make_generator(seed), persistent_workers=persistent)
    val_dl = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=min(num_workers, 6),
                        pin_memory=pin, persistent_workers=persistent)
    return train_dl, val_dl


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    """Birleştirilmiş çıktıda hasarlı bölge metrikleri (0–255 ölçeğinde MAE, PSNR)."""
    model.eval()
    abs_sum, sq_sum, n_px, l1_sum, n_img = 0.0, 0.0, 0.0, 0.0, 0
    for batch in loader:
        x = batch["damaged"].to(device, non_blocking=True)
        y = batch["clean"].to(device, non_blocking=True)
        hole = batch["mask"].to(device, non_blocking=True)
        valid = hole_to_valid(hole)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, valid)
        out = out.float().clamp(0, 1)
        comp = valid * x + hole * out
        diff = (comp - y) * hole
        abs_sum += diff.abs().sum().item() * 255.0
        sq_sum += (diff * 255.0).pow(2).sum().item()
        n_px += hole.sum().item() * 3
        l1_sum += (hole * (out - y)).abs().mean(dim=(1, 2, 3)).sum().item()
        n_img += len(x)
    mse = sq_sum / max(n_px, 1)
    psnr = 10 * torch.log10(torch.tensor(255.0 ** 2 / max(mse, 1e-10))).item()
    return {"val_mae_hole": abs_sum / max(n_px, 1), "val_psnr_hole": psnr, "val_l1_hole": l1_sum / max(n_img, 1)}


def train_inpainting(cfg: dict, model_name: str, seed: int, *, debug: bool = False,
                     num_workers: int | None = None, epochs: int | None = None, resume: bool = False) -> dict:
    icfg = cfg["inpainting"]
    pcfg = icfg["pconv"]          # Conv ablasyonu da aynı hiperparametrelerle eğitilir (adil karşılaştırma)
    epochs = epochs or pcfg["epochs"]
    finetune_epochs = min(pcfg.get("finetune_epochs", 0), max(epochs - 1, 0))
    num_workers = pcfg.get("num_workers", 8) if num_workers is None else num_workers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    ckpt_dir, log_path = run_dirs(cfg, model_name, seed, debug)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl = build_loaders(cfg, seed, debug, num_workers, pcfg["batch_size"],
                                     None if debug else pcfg.get("val_limit", 500))
    base = pcfg.get("base_channels", 32)
    model = build_model(model_name, base).to(device)
    loss_fn = InpaintingLoss(pcfg.get("loss_weights"), pretrained_vgg=pcfg.get("pretrained_vgg", True)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=pcfg["lr"])
    finetune_lr = pcfg.get("finetune_lr", pcfg["lr"] / 4)
    meta = {"model": model_name, "base_channels": base, "seed": seed}

    start_epoch, best = 1, float("inf")
    last_path = ckpt_dir / "last.pt"
    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch, best = state["epoch"] + 1, state["best"]
        print(f"[{model_name} seed {seed}] last.pt'den devam: epoch {start_epoch}, en iyi val_mae_hole={best:.3f}")
    elif log_path.exists():
        log_path.unlink()

    commit = git_commit()
    print(f"[{model_name} seed {seed}] {count_parameters(model) / 1e6:.2f}M parametre · {len(train_dl.dataset)} train "
          f"örneği/epoch · {len(val_dl.dataset)} val · {epochs} epoch (son {finetune_epochs} ince ayar) · {device} "
          f"· {num_workers} işçi · commit {commit}", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        finetune = epoch > epochs - finetune_epochs
        for g in opt.param_groups:
            g["lr"] = finetune_lr if finetune else pcfg["lr"]
        model.train()
        if finetune:
            model.freeze_encoder_bn()
        t0 = time.perf_counter()
        sums: dict[str, float] = {}
        for batch in train_dl:
            x = batch["damaged"].to(device, non_blocking=True)
            y = batch["clean"].to(device, non_blocking=True)
            valid = hole_to_valid(batch["mask"].to(device, non_blocking=True))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, valid)
                loss, parts = loss_fn(out.float(), y, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
        n_steps = max(len(train_dl), 1)
        train = {f"train_{'loss' if k == 'total' else k}": v / n_steps for k, v in sums.items()}
        val = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "phase": "finetune" if finetune else "main",
               **train, **val, "epoch_time_s": time.perf_counter() - t0}

        is_best = val["val_mae_hole"] < best
        if is_best:
            best = val["val_mae_hole"]
            torch.save({"model": model.state_dict(), "meta": meta, "epoch": epoch, "val": val, "config": cfg,
                        "git_commit": commit}, ckpt_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "meta": meta, "epoch": epoch,
                    "best": best, "config": cfg, "git_commit": commit}, last_path)

        new = not log_path.exists()
        with open(log_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        print(f"[{model_name} seed {seed}] epoch {epoch:>3}/{epochs}{' (ft)' if finetune else ''} · loss "
              f"{train['train_loss']:.4f} (hole {train['train_hole']:.4f}) · val MAE_hole {val['val_mae_hole']:.2f} "
              f"PSNR_hole {val['val_psnr_hole']:.2f} · {row['epoch_time_s']:.0f}s{' *' if is_best else ''}", flush=True)

    return {"best": best, "checkpoint": str(ckpt_dir / "best.pt"), "log": str(log_path)}
