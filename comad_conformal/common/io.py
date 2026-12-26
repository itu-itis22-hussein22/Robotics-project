"""File naming and JSON helpers shared by all stages."""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np


def pred_path(out_dir: str, fold_seed: int, model: str, train_seed: int, rotation: int) -> str:
    """Prediction archive for one (model, training seed, fold seed, rotation)."""
    return os.path.join(out_dir, "preds", f"fs{fold_seed}", f"{model}_seed{train_seed}_rot{rotation}.npz")


def model_path(out_dir: str, fold_seed: int, model: str, train_seed: int, rotation: int | str) -> str:
    """Saved state_dict of one trained model."""
    return os.path.join(out_dir, "models", f"fs{fold_seed}", f"{model}_seed{train_seed}_rot{rotation}.pt")


def lpo_pred_path(out_dir: str, fold_seed: int, model: str, train_seed: int, task: str, user: str) -> str:
    """Prediction archive of a strict leave-participant-out model (user removed from training)."""
    return os.path.join(out_dir, "preds", f"fs{fold_seed}", f"lpo_{model}_seed{train_seed}_{task}_u{user}.npz")


def result_path(results_dir: str, fold_seed: int, model: str, setting: str, train_seed: int) -> str:
    """One result JSON per (model, setting, training seed, fold seed)."""
    return os.path.join(results_dir, f"fs{fold_seed}", f"{model}_{setting}_seed{train_seed}.json")


def to_jsonable(x: Any) -> Any:
    """Recursively convert numpy types to Python types. inf/nan stay floats (JSON Infinity/NaN)."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [to_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=1)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: str, arrays: dict[str, np.ndarray]) -> None:
    """Save arrays compressed; float64 is stored as float32 exactly as the pilots did."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, **{k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in arrays.items()})


def load_npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
