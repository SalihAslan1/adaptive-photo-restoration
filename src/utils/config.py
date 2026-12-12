"""YAML config okuma.

- `base: default.yaml` anahtarı olan bir config (ör. debug.yaml), önce o dosyayı okur
  ve yalnızca kendi yazdığı anahtarları ezer (iç içe sözlükler birleştirilir).
- `paths` altındaki göreli yollar proje köküne göre mutlak yola çevrilir. Böylece
  script'ler kökten, notebook `notebooks/` içinden çalışsa da aynı klasörleri görür.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base is not None:
        cfg = _deep_merge(_read(path.parent / base), cfg)
    return cfg


def load_config(path: str | Path = PROJECT_ROOT / "configs" / "default.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    cfg = _read(path)
    cfg["paths"] = {k: str((PROJECT_ROOT / v).resolve()) for k, v in cfg.get("paths", {}).items()}
    cfg["root"] = str(PROJECT_ROOT)
    cfg["config_path"] = str(path.resolve())
    return cfg
