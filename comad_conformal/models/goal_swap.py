"""Goal-swap diagnostic: does InteRACT's human prediction react to the robot goal it is given?

Every window keeps its human and robot HISTORY, but the robot goal (the final future position of
both robot points, the only part of the robot future the model reads) is replaced by the recorded
goal of a random window of the SAME task from a DIFFERENT episode. The clearance is still computed
with the recorded gripper path, so only the human prediction changes.

This is a sensitivity check, not a counterfactual evaluation: how the person would have reacted to
the swapped goal was never observed, so no safety claim follows from it.
"""
from __future__ import annotations

import numpy as np

from common.constants import GRIPPER, T_IN, TASKS
from conformal.scores import clearance, fde_mm


def draw_donors(ep: np.ndarray, task: np.ndarray, n_swaps: int, seed: int, tasks=TASKS) -> np.ndarray:
    """(N, n_swaps) window indices: uniform over the windows of the same task in other episodes.

    Depends only on the window layout and the seed, so every model gets the same swapped goals.
    """
    rng = np.random.default_rng(seed)
    out = np.full((len(ep), n_swaps), -1, dtype=np.int64)
    for t in tasks:
        pool = np.where(task == t)[0]
        for e in np.unique(ep[pool]):
            own = pool[ep[pool] == e]
            out[own] = rng.choice(pool[ep[pool] != e], size=(len(own), n_swaps))
    return out


def swap_goal(W: dict, donor: np.ndarray) -> dict:
    """Copy of the windows whose final robot frame (both points) comes from the donor window."""
    R = W["R"].copy()
    R[:, -1] = W["R"][donor, -1]
    return {**W, "R": R}


def predict_goal_swap(model, W: dict, donors: np.ndarray, device: str, batch: int = 1024) -> dict[str, np.ndarray]:
    """Arrays over all windows (second axis: swap repetition). Distances in m, errors in mm."""
    from models.predict import predict_human

    g, Y = W["R"][:, T_IN:, GRIPPER], W["A"][:, T_IN:]
    true = predict_human(model, W, "P", device, batch)
    res = {"ep": W["ep"], "start": W["start"], "chat_true": clearance(g, true), "fde_true": fde_mm(true, Y)}
    chat, fde, shift, moved = [], [], [], []
    for k in range(donors.shape[1]):
        Yh = predict_human(model, swap_goal(W, donors[:, k]), "P", device, batch)
        chat.append(clearance(g, Yh)); fde.append(fde_mm(Yh, Y)); shift.append(fde_mm(Yh, true))
        moved.append(np.linalg.norm(W["R"][donors[:, k], -1, GRIPPER] - W["R"][:, -1, GRIPPER], axis=-1))
    res.update(chat_swap=np.stack(chat, 1), fde_swap=np.stack(fde, 1), shift_mm=np.stack(shift, 1), goal_moved_m=np.stack(moved, 1))
    return res
