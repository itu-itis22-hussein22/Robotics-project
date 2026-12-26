"""Early warning (RQ3): does a low predicted clearance flag close encounters that have not started yet?

Windows: evaluation windows whose CURRENT distance c_now exceeds d (20 cm), so the encounter is
still in the future. Event: c < d (true clearance over the next second). Warning score: -^c
(predicted clearance) or -c_now (current-distance baseline, no future robot information).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from common.constants import ARM_JOINTS, GRIPPER, T_IN, TASKS
from conformal.metrics import EpisodeIndex


def ranking_metrics(scores: dict[str, np.ndarray], c: np.ndarray, cnow: np.ndarray, ep: np.ndarray,
                    task: np.ndarray, d: float, tasks: Iterable[str] = TASKS) -> dict:
    """AUROC / AP of each score (higher = more alarming, i.e. pass -chat) on windows with c_now > d.

    Pooled-window values plus episode-weighted ones (sample_weight 1/N_k within the subset).
    Subsets with no positives (cabinet) only report counts.
    """
    idx = EpisodeIndex(ep)
    out = {}
    for name, m0 in [("all", np.ones(len(ep), bool))] + [(t, task == t) for t in tasks]:
        m = m0 & (cnow > d)
        y = (c[m] < d).astype(int)
        rr: dict = {"n": int(m.sum()), "pos": int(y.sum()), "n_eps": int(len(np.unique(ep[m])))}
        if 0 < y.sum() < len(y):
            w = idx.window_weights(m)
            for nm, sc in scores.items():
                rr[nm] = dict(auroc=float(roc_auc_score(y, sc[m])), ap=float(average_precision_score(y, sc[m])),
                              auroc_epw=float(roc_auc_score(y, sc[m], sample_weight=w)),
                              ap_epw=float(average_precision_score(y, sc[m], sample_weight=w)))
        out[name] = rr
    return out


def pr_curve_points(score: np.ndarray, c: np.ndarray, cnow: np.ndarray, d: float, n_points: int = 200) -> dict | None:
    """Precision interpolated on a fixed recall grid (for plotting), windows with c_now > d."""
    m = cnow > d
    y = (c[m] < d).astype(int)
    if not (0 < y.sum() < len(y)):
        return None
    p, r, _ = precision_recall_curve(y, score[m])
    grid = np.linspace(0, 1, n_points)
    o = np.argsort(r)  # recall is returned decreasing
    return dict(recall=grid.tolist(), precision=np.interp(grid, r[o], p[o]).tolist(), base_rate=float(y.mean()))


def threshold_at_fa(value: np.ndarray, negatives: np.ndarray, fa: float = 0.10) -> float:
    """tau such that a fraction fa of negative windows have value < tau (warning fires when value < tau)."""
    return float(np.quantile(value[negatives], fa))


def recall_at_fa(value: np.ndarray, c: np.ndarray, cnow: np.ndarray, task: np.ndarray, d: float,
                 fa: float = 0.10, report_tasks: Iterable[str] = ("cart", "tabletop")) -> dict:
    """(a) in-sample: tau = 10% quantile of the value (^c or c_now, in m) on the NEGATIVE evaluation windows.

    This is an ROC operating point (threshold chosen on the evaluated windows themselves).
    """
    m = cnow > d
    y = c < d
    neg = m & ~y
    tau = threshold_at_fa(value, neg, fa)
    warn = value < tau
    out = dict(tau_m=tau, tau_cm=tau * 100, fa=float(warn[neg].mean()), recall=float(warn[m & y].mean()),
               n_pos=int((m & y).sum()), n_neg=int(neg.sum()))
    for t in report_tasks:
        mt = task == t
        out["recall_" + t] = float(warn[m & y & mt].mean()) if (m & y & mt).any() else None
        out["fa_" + t] = float(warn[neg & mt].mean()) if (neg & mt).any() else None
    return out


def recall_heldout_threshold(per_rotation: list[dict], d: float, fa: float = 0.10) -> dict:
    """(a') held-out: per rotation, tau from the CALIBRATION-fold negatives (c_now > d), applied to its eval windows.

    per_rotation: list of dicts with value, c, cnow, cal (mask), ev (mask) over all windows.
    """
    W, F = [], []
    for z in per_rotation:
        mm = z["cnow"] > d
        yy = z["c"] < d
        tau = threshold_at_fa(z["value"], z["cal"] & mm & ~yy, fa)
        W.append(z["value"][z["ev"] & mm & yy] < tau)
        F.append(z["value"][z["ev"] & mm & ~yy] < tau)
    return dict(recall_heldout_thr=float(np.concatenate(W).mean()), fa_heldout_thr=float(np.concatenate(F).mean()))


def detect_onsets(episodes: list[dict], d: float, arm=ARM_JOINTS, gripper: int = GRIPPER) -> list[tuple[int, int]]:
    """Encounter onsets (episode index, frame f): true current distance < d at f and >= d at f-1.

    Uses all 15 Hz frames where both the human and robot streams are valid (the bob stream is not checked,
    as in the pilot), not just frames that end a valid window.
    """
    ons = []
    for i, e in enumerate(episodes):
        a, r = e["a"], e["r"]
        valid = ~(np.all(a == 0, -1).any(1) | np.all(r == 0, -1).any(1))
        dist = np.linalg.norm(r[:, gripper][:, None] - a[:, list(arm)], axis=-1).min(1)
        for f in range(1, len(a)):
            if valid[f] and valid[f - 1] and dist[f] < d and dist[f - 1] >= d:
                ons.append((i, f))
    return ons


def window_lookup(ep: np.ndarray, start: np.ndarray, t_in: int = T_IN) -> dict[tuple[int, int], int]:
    """(episode, current frame) -> window index; the current frame is the last observed one (start + 14)."""
    cur = start + t_in - 1
    return {(int(ep[i]), int(cur[i])): i for i in range(len(ep))}


def lead_times(onsets: list[tuple[int, int]], lookup: dict[tuple[int, int], int], warn: np.ndarray,
               max_frames: int = 15, hz: int = 15) -> np.ndarray:
    """Lead (s) per onset that has a window ending at f-1: number of consecutive warned frames ending at f-1.

    Looks back at most max_frames (lead capped at 1 s). A missing window breaks the run.
    """
    leads = []
    for i, f in onsets:
        if (i, f - 1) not in lookup:
            continue
        n = 0
        for g in range(f - 1, f - 1 - max_frames, -1):
            w = lookup.get((i, g))
            if w is not None and warn[w]:
                n += 1
            else:
                break
        leads.append(n / float(hz))
    return np.array(leads)


def lead_time_summary(onsets: list[tuple[int, int]], lookup: dict, warn: np.ndarray, ep_task: np.ndarray,
                      max_frames: int = 15, tasks: Iterable[str] = TASKS) -> dict:
    """Median / mean lead, share warned >= 0.5 s ahead, share warned at f-1, per task; plus raw leads."""
    ons_w = [(i, f) for i, f in onsets if (i, f - 1) in lookup]
    leads = lead_times(ons_w, lookup, warn, max_frames)
    tk = np.array([ep_task[i] for i, _ in ons_w])
    out: dict = dict(n_onsets_total=len(onsets), n_onsets_with_window=len(ons_w),
                     onsets_per_task={t: int((tk == t).sum()) for t in tasks})
    if len(leads) == 0:
        return out
    out.update(median_lead_s=float(np.median(leads)), mean_lead_s=float(leads.mean()),
               frac_ge_0p5s=float((leads >= 0.5).mean()), frac_warned_at_all=float((leads > 0).mean()),
               per_task={t: (dict(median=float(np.median(leads[tk == t])), frac_ge_0p5s=float((leads[tk == t] >= 0.5).mean()))
                             if (tk == t).any() else None) for t in tasks},
               leads_s=leads.tolist())
    return out
