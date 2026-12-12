"""Tohum sabitleme: aynı tohumla aynı sonuç."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """`random`, `numpy`, `torch` ve `torch.cuda` tohumlarını sabitler.

    deterministic=True: cuDNN deterministik algoritmaları kullanır, otomatik ayar (benchmark) kapanır.
    Biraz yavaşlatır ama aynı tohumla yapılan iki eğitim aynı sonucu verir.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def worker_init_fn(worker_id: int) -> None:
    """DataLoader işçileri için: her işçiye farklı ama tekrarlanabilir tohum verir.

    PyTorch her işçinin torch tohumunu (DataLoader'ın generator'ından türetilmiş) zaten ayarlar.
    `random` ve `numpy` ise ayarlanmaz; onları buradan türetiyoruz. Böylece `set_seed` + seeded
    `generator` ile kurulan bir DataLoader her koşuda aynı örnekleri üretir.
    """
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """DataLoader(shuffle=True, generator=...) için tohumlu üreteç."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
