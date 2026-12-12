"""Süre ölçümü (ms).

    with Timer() as t:
        out = inpainter(img, mask)
    t.ms  # milisaniye

CUDA varsa başta ve sonda `torch.cuda.synchronize()` çağrılır; yoksa GPU çekirdekleri
arka planda çalışmaya devam ederken süre erken okunur. Isınma turu bu sınıfta değil,
benchmark koşucusunda yapılır (src/utils/README.md).
"""
from __future__ import annotations

import time

import torch


class Timer:
    def __init__(self, cuda_sync: bool | None = None):
        self.cuda_sync = torch.cuda.is_available() if cuda_sync is None else cuda_sync
        self.ms: float = float("nan")

    def __enter__(self) -> "Timer":
        if self.cuda_sync:
            torch.cuda.synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if self.cuda_sync:
            torch.cuda.synchronize()
        self.ms = (time.perf_counter() - self._start) * 1000.0
