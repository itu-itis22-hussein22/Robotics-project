"""Adaptive (normalised) clearance bound: L = ^c - q * u(w), score s = (^c - c) / u(w).

u(w) predicts the size of the clearance error from quantities known at prediction time: ^c, the
current gripper speed and the fastest current arm-joint speed. It is a least-squares fit of
|^c - c| on the rotation's TRAINING windows, so it is independent of the calibration and test
episodes and the split-conformal guarantee is unchanged. Wide margins go where errors are
expected to be large, narrow ones elsewhere.
"""
from __future__ import annotations

import numpy as np

from common.constants import ARM_JOINTS, GRIPPER, HZ, T_IN


def motion_features(W: dict) -> np.ndarray:
    """(N,2): gripper speed and max arm-joint speed (m/s) over the last observed frame step."""
    r, a = W["R"], W["A"][:, :, list(ARM_JOINTS)]
    vg = np.linalg.norm(r[:, T_IN - 1, GRIPPER] - r[:, T_IN - 2, GRIPPER], axis=-1) * HZ
    va = np.linalg.norm(a[:, T_IN - 1] - a[:, T_IN - 2], axis=-1).max(1) * HZ
    return np.stack([vg, va], 1).astype(float)


def fit_scale(chat: np.ndarray, c: np.ndarray, feats: np.ndarray, train: np.ndarray) -> np.ndarray:
    """u for all windows. Fitted values are floored at their 10% training quantile and at 1 mm (u > 0)."""
    X = np.column_stack([np.ones(len(chat)), chat, feats])
    coef, *_ = np.linalg.lstsq(X[train], np.abs(chat - c)[train], rcond=None)
    u = X @ coef
    return np.maximum(u, max(float(np.quantile(u[train], 0.10)), 1e-3))
