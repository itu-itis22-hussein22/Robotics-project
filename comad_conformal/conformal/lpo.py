"""Leave-participant-out (LPO) coverage diagnostics.

The guarantee assumes exchangeable EPISODES; participants recur across episodes, which the
assumption ignores. LPO asks: does the bound hold for a person never seen in calibration?

cheap  : out-of-fold predictions (each episode predicted by the rotation model that had it in
         its evaluation fold). For each task and user u: calibrate on the task's OTHER users,
         evaluate on u. The predictor may still have seen u's other episodes in training,
         so this is LPO for the calibration step only.
strict : a model retrained without user u (all tasks), calibrated on the task's other users
         in the non-training folds, evaluated on all of u's episodes of that task.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from conformal.calibrate import conformal_quantile, hcp_quantile
from conformal.metrics import EpisodeIndex


def _user_sort_key(u: str):
    return int(u) if u.isdigit() else 999


def _draws(ep: np.ndarray, cal: np.ndarray, n_draws: int, rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    cal_eps = np.unique(ep[cal])
    pos = {k: np.where(ep == k)[0] for k in cal_eps}
    return cal_eps, [np.array([rng.choice(pos[k]) for k in cal_eps]) for _ in range(n_draws)]


def _evaluate(chat: np.ndarray, c: np.ndarray, ep: np.ndarray, cal: np.ndarray, evm: np.ndarray,
              draws: list[np.ndarray], alpha: float, method: str, d: float, idx: EpisodeIndex) -> dict:
    s = chat - c
    qs = [conformal_quantile(s[dr], alpha) for dr in draws] if method == "sub1" else [hcp_quantile(s[cal], ep[cal], alpha)]
    rows = []
    for q in qs:
        L = chat - q
        clear = L > d
        rows.append([idx.per_episode((c >= L).astype(float), evm)[0].mean(),
                     idx.per_episode(clear.astype(float), evm)[0].mean(),
                     idx.per_episode((clear & (c < d)).astype(float), evm)[0].mean(),
                     int((clear & (c < d) & evm).sum()), int((clear & evm).sum())])
    rows = np.array(rows, float)
    fin = [q for q in qs if np.isfinite(q)]
    return dict(n_eval_eps=int(len(np.unique(ep[evm]))), cov=float(rows[:, 0].mean()), dc=float(rows[:, 1].mean()),
                fc=float(rows[:, 2].mean()), n_enc=float(rows[:, 3].mean()), n_dc=float(rows[:, 4].mean()),
                q_cm=(float(np.mean(fin)) * 100 if fin else None), q_inf_frac=float(np.mean(~np.isfinite(qs))))


def cheap_lpo(chat: np.ndarray, c: np.ndarray, ep: np.ndarray, ep_task: np.ndarray, ep_user: np.ndarray,
              tasks: Iterable[str], alphas: Iterable[float], methods: Iterable[str], n_draws: int, seed: int,
              d: float) -> dict:
    """Calibration-only LPO on out-of-fold arrays (pilot extra.py item 2).

    chat, c, ep are per window (out-of-fold); ep_task / ep_user are per episode index.
    One Generator (seed 2024 in the pilot) is consumed task by task, user by user; the draws do not
    depend on the predictor, so calling this per predictor reproduces the pilot's shared draws.
    Keys: 'task|user|alpha|method'.
    """
    rng = np.random.default_rng(seed)
    tk, us = ep_task[ep], ep_user[ep]
    idx = EpisodeIndex(ep)
    out = {}
    for t in tasks:
        for u in sorted(set(ep_user[ep_task == t]), key=_user_sort_key):
            calm = (tk == t) & (us != u)
            evm = (tk == t) & (us == u)
            cal_eps, draws = _draws(ep, calm, n_draws, rng)
            for a in alphas:
                for m in methods:
                    r = _evaluate(chat, c, ep, calm, evm, draws, a, m, d, idx)
                    r["n_cal_eps"] = int(len(cal_eps))
                    out[f"{t}|{u}|{a}|{m}"] = r
    return out


def lpo_average(per_user: dict, alpha: float, method: str) -> dict:
    """Unweighted mean over (task, user) pairs, plus the minimum coverage."""
    vs = [v for k, v in per_user.items() if k.split("|")[-2] == str(alpha) and k.split("|")[-1] == method]
    if not vs:
        return {}
    return dict(mean_cov=float(np.mean([v["cov"] for v in vs])), min_cov=float(min(v["cov"] for v in vs)),
                mean_dc=float(np.mean([v["dc"] for v in vs])), mean_fc=float(np.mean([v["fc"] for v in vs])),
                n_pairs=len(vs))


def strict_lpo(files: dict[str, dict[str, np.ndarray]], key_d: str, ep_task: np.ndarray, ep_user: np.ndarray,
               ep_fold: np.ndarray, task: str, train_folds: list[int], alphas: Iterable[float],
               methods: Iterable[str], n_draws: int, seed: int, d: float) -> dict:
    """Strict LPO for one task (pilot lpoan.py). files[user] = prediction arrays of the model trained without user.

    Calibration: task episodes of the other users in folds NOT in train_folds (disjoint from training).
    Evaluation: all task episodes of the user. One Generator (seed 77) consumed user by user (sorted).
    key_d selects the per-frame predicted distance array, e.g. 'd_P'.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for U in sorted(files, key=_user_sort_key):
        Z = files[U]
        ep = Z["ep"]
        c = Z["c"].astype(float)
        cal = (ep_task[ep] == task) & (ep_user[ep] != U) & ~np.isin(ep_fold[ep], train_folds)
        ev = (ep_task[ep] == task) & (ep_user[ep] == U)
        tr = np.isin(ep_fold[ep], train_folds) & (ep_user[ep] != U)
        assert not (tr & (cal | ev)).any(), "training windows leak into calibration / evaluation"
        idx = EpisodeIndex(ep[ev])
        cal_eps, draws = _draws(ep, cal, n_draws, rng)
        chat = Z[key_d].min(1).astype(float)
        for a in alphas:
            for m in methods:
                s = chat - c
                qs = [conformal_quantile(s[dr], a) for dr in draws] if m == "sub1" else [hcp_quantile(s[cal], ep[cal], a)]
                rows = []
                for q in qs:
                    L = chat[ev] - q
                    clear = L > d
                    rows.append([idx.epw((c[ev] >= L).astype(float)), idx.epw(clear.astype(float)),
                                 idx.epw((clear & (c[ev] < d)).astype(float)), int((clear & (c[ev] < d)).sum()), int(clear.sum())])
                rows = np.array(rows, float)
                fin = [q for q in qs if np.isfinite(q)]
                out[f"{U}|{a}|{m}"] = dict(n_cal=int(len(cal_eps)), n_eval=int(len(idx.uep)), cov=float(rows[:, 0].mean()),
                                           dc=float(rows[:, 1].mean()), fc=float(rows[:, 2].mean()),
                                           n_enc=float(rows[:, 3].mean()), n_dc=float(rows[:, 4].mean()),
                                           q_cm=(float(np.mean(fin)) * 100 if fin else None),
                                           q_inf=float(np.mean(~np.isfinite(qs))))
        fkey = "fde_" + key_d.split("_", 1)[1]
        if fkey in Z:  # FDE of the user-blind model on the user's episodes (episode-weighted)
            out[f"{U}|FDE"] = idx.epw(Z[fkey][ev].astype(float))
    return out
