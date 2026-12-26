"""Clearance, predicted clearance, zone scores and the two lower bounds.

Notation:
  g(t)      recorded gripper path, t = 1..15 (robot point 11)
  g~(t)     gripper path as known to the predictor (P: recorded, O: constant velocity, O2: task goal)
  y_j(t)    true future position of arm joint j in A = {L/R elbow, L/R wrist}
  ^y_j(t)   predicted position
  c  = min_{t, j in A} ||g(t)  - y_j(t)||       (true clearance, always with the recorded g)
  ^c = min_{t, j in A} ||g~(t) - ^y_j(t)||      (predicted clearance)
All distances in metres. Arrays: Y, Yhat (N,T,9,3); g (N,T,3).
"""
from __future__ import annotations

import numpy as np

from common.constants import ARM_JOINTS


def dist_over_joints(g: np.ndarray, Y: np.ndarray, arm=ARM_JOINTS) -> np.ndarray:
    """(N,T): per frame, min over arm joints of ||g(t) - y_j(t)||  (pilot: dmin)."""
    return np.linalg.norm(g[:, :, None] - Y[:, :, list(arm)], axis=-1).min(2)


def clearance(g: np.ndarray, Y: np.ndarray, arm=ARM_JOINTS) -> np.ndarray:
    """(N,): c (or ^c when called with g~ and Yhat) = min over t and arm joints."""
    return dist_over_joints(g, Y, arm).min(1)


def clearance_from_dist(d: np.ndarray) -> np.ndarray:
    """(N,T) per-frame distances -> (N,) clearance."""
    return d.min(1)


def current_distance(g_now: np.ndarray, x_now: np.ndarray, arm=ARM_JOINTS) -> np.ndarray:
    """c_now: gripper-to-arm distance at the last observed frame. g_now (N,3), x_now (N,9,3)."""
    return np.linalg.norm(g_now[:, None] - x_now[:, list(arm)], axis=-1).min(1)


def arm_error(Yhat: np.ndarray, Y: np.ndarray, arm=ARM_JOINTS) -> np.ndarray:
    """(N,T): e_t = max over arm joints of ||^y_j(t) - y_j(t)||  (zone score ingredient)."""
    return np.linalg.norm(Yhat[:, :, list(arm)] - Y[:, :, list(arm)], axis=-1).max(2)


def fde_mm(Yhat: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(N,): final-frame displacement error, mean over all 9 joints, in mm."""
    return np.linalg.norm(Yhat[:, -1] - Y[:, -1], axis=-1).mean(1) * 1000


def constant_velocity(last: np.ndarray, prev: np.ndarray, T: int) -> np.ndarray:
    """Extrapolate x(t0) + t * (x(t0) - x(t0-1)), t = 1..T. last/prev: (N, ...) -> (N, T, ...).

    np.arange (int64) times float32 promotes to float64, as in the pilot scripts.
    """
    steps = np.arange(1, T + 1).reshape((1, T) + (1,) * (last.ndim - 1))
    return last[:, None] + steps * (last - prev)[:, None]


# ------------------------------- conformal scores --------------------------------------

def score_clearance(chat: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Bound A score s = ^c - c (over-estimation of the clearance)."""
    return chat - c


def sigma_t(e: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """(T,): zone scale sigma_t = mean of e_t over ALL windows of the rotation's TRAINING episodes.

    For learned models these are in-sample windows (small sigma); q_B compensates.
    """
    return e[train_mask].mean(0)


def score_zone(e: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Bound B score s = max_t e_t / sigma_t."""
    return (e / sigma).max(1)


def bound_clearance(chat: np.ndarray, q: float) -> np.ndarray:
    """L_A = ^c - q  (q = +inf gives L = -inf, i.e. a vacuous bound)."""
    return chat - q


def bound_zone(d: np.ndarray, q: float, sigma: np.ndarray) -> np.ndarray:
    """L_B = min_t ( min_j ||g~(t) - ^y_j(t)|| - q * sigma_t ), by the triangle inequality.

    d is the (N,T) per-frame predicted distance (dist_over_joints(g~, Yhat)).
    """
    return (d - q * sigma[None]).min(1)
