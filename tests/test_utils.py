import random

import cv2
import numpy as np
import torch

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.io import read_image, read_mask, write_image, write_mask
from src.utils.seed import set_seed
from src.utils.timer import Timer


def _draw():
    return random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist()


def test_set_seed_reproducible():
    set_seed(42)
    a = _draw()
    set_seed(42)
    b = _draw()
    set_seed(43)
    c = _draw()
    assert a == b
    assert a != c


def test_image_roundtrip_is_rgb(tmp_path):
    img = np.zeros((8, 10, 3), np.uint8)
    img[..., 0] = 255  # saf kırmızı (RGB)
    path = tmp_path / "red.png"
    write_image(path, img)
    bgr = cv2.imread(str(path))
    assert bgr[0, 0].tolist() == [0, 0, 255], "diske BGR olarak yazılmalı"
    back = read_image(path)
    assert back.dtype == np.uint8 and back.shape == (8, 10, 3)
    assert np.array_equal(back, img), "okuma RGB döndürmeli"


def test_mask_roundtrip_keeps_values(tmp_path):
    mask = np.arange(5, dtype=np.uint8).repeat(4).reshape(4, 5)
    path = tmp_path / "mask.png"
    write_mask(path, mask)
    assert np.array_equal(read_mask(path), mask)


def test_io_non_ascii_path(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    path = tmp_path / "çğışöü" / "görüntü.png"
    write_image(path, img)
    assert np.array_equal(read_image(path), img)


def test_load_config_paths_and_base():
    cfg = load_config("configs/default.yaml")
    assert cfg["seeds"] == [0, 1, 2]
    assert cfg["paths"]["raw"] == str((PROJECT_ROOT / "data" / "raw").resolve())
    dbg = load_config("configs/debug.yaml")
    assert dbg["segmentation"]["epochs"] == 1                       # ezildi
    assert dbg["segmentation"]["batch_size"] == cfg["segmentation"]["batch_size"]  # base'den geldi
    assert dbg["paths"]["processed"].endswith("processed_debug")


def test_timer_measures_ms():
    with Timer(cuda_sync=False) as t:
        sum(range(10000))
    assert t.ms > 0
