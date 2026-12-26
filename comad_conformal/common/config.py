"""Config loading and seed derivation."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "default.yaml")


def load_config(path: str | None = None) -> dict[str, Any]:
    """Read the YAML config (default: configs/default.yaml) into a plain dict."""
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def with_overrides(cfg: dict[str, Any], **kv: Any) -> dict[str, Any]:
    """Return a deep copy of cfg with top-level keys replaced (None values are ignored)."""
    out = copy.deepcopy(cfg)
    for k, v in kv.items():
        if v is not None:
            out[k] = v
    return out


def derive_seed(base: int, train_seed: int, rotation: int) -> int:
    """Torch/numpy seed for one training run.

    seed = base + 1000 * train_seed + rotation. With train_seed = 0 and base = 0 this is the
    rotation index, which is what pilot v3 used (v2's rotation 0 accidentally used 30).
    The K=5 stage used base 100 (seed 100 + rotation) in the pilot.
    """
    return int(base + 1000 * train_seed + rotation)
