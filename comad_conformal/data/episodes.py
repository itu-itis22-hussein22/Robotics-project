"""Load CoMaD HR episodes and build 15-in / 15-out windows.

Logic follows interact/utils/comad_hr.py (and the pilots' prep.py):
  * the first three keys of data.json are the human (Person_1), the 2-point "bob"
    stream (Person_2) and the robot, in that order;
  * every 8th frame is kept (120 Hz -> 15 Hz);
  * axes are converted with the repo's convention (swap y/z, then negate x);
  * a window [s, s+30) is skipped if ANY frame of ANY stream has a joint with all
    three coordinates exactly 0 (the repo's missing-data rule);
  * start indices are range(T - 30): the very last possible window is not used (repo behaviour).
Episodes whose robot stream is empty (currently train/cabinet/60 and train/tabletop/14) are
dropped, and so are episodes without any valid window.

An episode is a plain dict (picklable):
  id ('train/cart/12'), split, task, epi, a (T,9,3) human, b (T,2,3) bob, r (T,2,3) robot
  points (10, 11), starts (int array), meta (metadata.json), keys (stream names).
"""
from __future__ import annotations

import json
import os
import pickle
from typing import Any

import numpy as np

from common.constants import (ALICE_JOINTS, BOB_JOINTS, DOWNSAMPLE, PARTICIPANT_KEY, ROBOT_POINTS_USED,
                              SPLITS, T_IN, T_OUT, TASKS)

Episode = dict[str, Any]


def fix_axes(x: np.ndarray) -> np.ndarray:
    """Repo axis convention: (x, y, z) -> (-x, z, y)."""
    x = x.copy()
    x[..., [0, 1, 2]] = x[..., [0, 2, 1]]
    x[..., 0] *= -1
    return x


def missing_frames(x: np.ndarray) -> np.ndarray:
    """(T,J,3) -> (T,) bool: frame has at least one joint whose 3 coordinates are all 0."""
    return np.all(x == 0, axis=-1).any(axis=-1)


def window_starts(a: np.ndarray, b: np.ndarray, r: np.ndarray, t_in: int = T_IN, t_out: int = T_OUT) -> np.ndarray:
    """Valid window start indices (stride 1) under the missing-data rule."""
    bad = [missing_frames(a), missing_frames(b), missing_frames(r)]
    starts = []
    for s in range(a.shape[0] - t_in - t_out):  # repo: range(T - IN - OUT)
        e = s + t_in + t_out
        # slicing a shorter stream just yields fewer frames, exactly like torch slicing in the repo
        if any(m[s:e].any() for m in bad):
            continue
        starts.append(s)
    return np.array(starts, dtype=int)


def _stream(js: dict, key: str, joints: tuple[int, ...]) -> np.ndarray:
    # float32 matches torch.tensor(list) in the original code, so numbers reproduce exactly
    x = np.asarray(js[key], dtype=np.float32)[::DOWNSAMPLE]
    if x.ndim != 3:
        raise ValueError(f"stream {key} has shape {x.shape}")  # empty robot stream ends up here
    return fix_axes(x[:, list(joints)])


def load_episode(ep_dir: str, split: str, task: str, epi: str) -> Episode | None:
    """Load one episode directory; returns None if it has to be dropped."""
    try:
        with open(os.path.join(ep_dir, "data.json")) as f:
            js = json.load(f)
    except Exception as e:  # unreadable file
        print("skip", split, task, epi, e)
        return None
    meta: dict = {}
    try:
        with open(os.path.join(ep_dir, "metadata.json")) as f:
            meta = json.load(f)
    except Exception:
        pass
    an, bn, rn = list(js.keys())[:3]
    a = _stream(js, an, ALICE_JOINTS)
    b = _stream(js, bn, BOB_JOINTS)
    try:
        r = _stream(js, rn, ROBOT_POINTS_USED)
    except (IndexError, ValueError) as e:  # empty robot stream -> drop episode
        print("no robot", split, task, epi, repr(e)[:80])
        return None
    return dict(id=f"{split}/{task}/{epi}", split=split, task=task, epi=epi, a=a, b=b, r=r,
                starts=window_starts(a, b, r), meta=meta, keys=[an, bn, rn])


def load_episodes(data_dir: str, tasks: tuple[str, ...] | list[str] = TASKS,
                  splits: tuple[str, ...] = SPLITS) -> list[Episode]:
    """All HR episodes of the given tasks from all splits, in a fixed order.

    Order: split (train, val, test) -> task -> episode directory name (string sort, as in the
    pilots). The fold assignment depends on this order.
    """
    eps: list[Episode] = []
    for split in splits:
        if not os.path.isdir(os.path.join(data_dir, split)):
            continue
        for task in tasks:
            d = os.path.join(data_dir, split, task, "HR")
            if not os.path.isdir(d):
                continue
            for epi in sorted(os.listdir(d)):
                e = load_episode(os.path.join(d, epi), split, task, epi)
                if e is not None:
                    eps.append(e)
    print("episodes loaded", len(eps), "with >=1 window", sum(len(e["starts"]) > 0 for e in eps))
    return [e for e in eps if len(e["starts"]) > 0]


def load_or_cache(data_dir: str, cache_path: str, tasks: tuple[str, ...] | list[str] = TASKS) -> list[Episode]:
    """Load episodes from a pickle cache if present, otherwise from JSON (and write the cache)."""
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    eps = load_episodes(data_dir, tasks)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(eps, f)
    return eps


def stack_windows(eps: list[Episode], idx) -> dict[str, np.ndarray]:
    """Stack all windows of episodes `idx` (in that order, starts ascending).

    Returns A (N,30,9,3), R (N,30,2,3), B (N,30,2,3), ep (N,) episode index, start (N,).
    """
    L = T_IN + T_OUT
    A, R, B, E, S = [], [], [], [], []
    for i in idx:
        e = eps[i]
        for s in e["starts"]:
            A.append(e["a"][s:s + L]); R.append(e["r"][s:s + L]); B.append(e["b"][s:s + L])
            E.append(i); S.append(s)
    return dict(A=np.array(A, dtype=np.float32), R=np.array(R, dtype=np.float32), B=np.array(B, dtype=np.float32),
                ep=np.array(E, dtype=np.int64), start=np.array(S, dtype=np.int64))


def episode_arrays(eps: list[Episode], participant_by_task: bool = False) -> dict[str, np.ndarray]:
    """Per-episode task and participant labels (participant = metadata Person_1, a dataset-wide user ID)."""
    task = np.array([e["task"] for e in eps])
    user = np.array([str(e["meta"].get(PARTICIPANT_KEY, "NA")) for e in eps])
    if participant_by_task:
        user = np.array([u + "_" + t for u, t in zip(user, task)])
    return dict(task=task, user=user)
