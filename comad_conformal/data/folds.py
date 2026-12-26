"""Stratified 5-fold split by episode and the train / calibration / evaluation rotations."""
from __future__ import annotations

import numpy as np

from common.constants import TASKS


def assign_folds(episode_tasks, seed: int, n_folds: int = 5, tasks=TASKS) -> np.ndarray:
    """Fold id per episode, stratified by task.

    For every task (in the fixed task order) the task's episode indices are permuted with
    one shared numpy Generator, and the k-th episode of the permutation goes to fold k % n_folds.
    seed=12345 reproduces the pilots' folds.
    """
    episode_tasks = np.asarray(episode_tasks)
    fold = np.full(len(episode_tasks), -1, dtype=int)
    rng = np.random.default_rng(seed)
    for task in tasks:
        idx = [i for i, t in enumerate(episode_tasks) if t == task]
        for k, i in enumerate(list(rng.permutation(idx))):
            fold[i] = k % n_folds
    return fold


def rotation_folds(r: int, n_folds: int = 5, n_train: int = 2, n_cal: int = 2) -> tuple[list[int], list[int], list[int]]:
    """Rotation r: train on folds {r, r+1}, calibrate on {r+2, r+3}, evaluate on {r+4} (mod n_folds)."""
    order = [(r + k) % n_folds for k in range(n_folds)]
    return order[:n_train], order[n_train:n_train + n_cal], order[n_train + n_cal:]


def rotation_masks(fold_of_item: np.ndarray, r: int, n_folds: int = 5, n_train: int = 2,
                   n_cal: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean train / cal / eval masks for items (episodes or windows) given their fold ids."""
    tr, ca, ev = rotation_folds(r, n_folds, n_train, n_cal)
    return np.isin(fold_of_item, tr), np.isin(fold_of_item, ca), np.isin(fold_of_item, ev)
