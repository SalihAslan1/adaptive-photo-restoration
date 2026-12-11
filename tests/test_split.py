from pathlib import Path

import pytest

from src.damage.split import check_disjoint, load_splits, make_splits, source_path

ROOT = Path(__file__).resolve().parents[1]


def _fake_div2k(tmp_path):
    for i in range(1, 801):
        p = tmp_path / "DIV2K_train_HR" / f"{i:04d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    for i in range(801, 901):
        p = tmp_path / "DIV2K_valid_HR" / f"{i:04d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    return tmp_path


def test_split_sizes_and_no_leakage(tmp_path):
    s = make_splits(_fake_div2k(tmp_path), 700, 100, seed=1234)
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (700, 100, 100)
    assert not set(s["train"]) & set(s["val"])
    assert not (set(s["train"]) | set(s["val"])) & set(s["test"])
    assert s["test"] == [f"{i:04d}" for i in range(801, 901)]


def test_split_deterministic(tmp_path):
    raw = _fake_div2k(tmp_path)
    assert make_splits(raw, seed=1234) == make_splits(raw, seed=1234)
    assert make_splits(raw, seed=1234)["val"] != make_splits(raw, seed=1)["val"]


def test_check_disjoint_detects_overlap():
    with pytest.raises(AssertionError):
        check_disjoint({"train": ["0001"], "val": ["0001"], "test": []})


def test_source_path():
    assert source_path("raw", "0800").parts[-2] == "DIV2K_train_HR"
    assert source_path("raw", "0801").parts[-2] == "DIV2K_valid_HR"


@pytest.mark.skipif(not (ROOT / "data" / "splits.json").exists(), reason="splits.json henüz üretilmedi")
def test_committed_splits_file_has_no_leakage():
    s = load_splits(ROOT / "data" / "splits.json")  # load_splits kesişimi de denetler
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (700, 100, 100)
