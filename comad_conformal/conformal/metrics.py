"""Episode-weighted metrics, consistent with the guarantee.

The guarantee is for a NEW episode and a window drawn UNIFORMLY from it. So every probability
is estimated with the same weighting: per evaluation episode, the fraction of its windows with
the event; then the mean over episodes (overall, or over the episodes of one task). Pooling
windows would over-weight long episodes.
"""
from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np
from scipy.stats import wilcoxon

from common.constants import TASKS


class EpisodeIndex:
    """Maps windows to their (sorted, unique) evaluation episodes."""

    def __init__(self, ep: np.ndarray) -> None:
        self.ep = np.asarray(ep)
        self.uep = np.unique(self.ep)
        self.inv = np.searchsorted(self.uep, self.ep)

    def per_episode(self, x: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-episode mean of x over the masked windows. Returns (values, episode ids) for episodes with >=1 window."""
        m = np.ones(len(x), bool) if mask is None else mask
        n = len(self.uep)
        cnt = np.bincount(self.inv[m], minlength=n)
        sm = np.bincount(self.inv[m], weights=x[m], minlength=n)
        ok = cnt > 0
        return sm[ok] / cnt[ok], self.uep[ok]

    def epw(self, x: np.ndarray, mask: np.ndarray | None = None) -> float:
        """Episode-weighted mean (mean over episodes of the per-episode mean)."""
        vals, _ = self.per_episode(x, mask)
        return float(np.mean(vals))

    def weighted_median(self, x: np.ndarray, mask: np.ndarray) -> float:
        """Median with window weights 1/N_k (N_k = windows of the episode inside the mask)."""
        cnt = np.bincount(self.inv[mask], minlength=len(self.uep))
        w = 1.0 / np.maximum(cnt[self.inv], 1)
        xs, ws = x[mask], w[mask]
        o = np.argsort(xs)
        cw = np.cumsum(ws[o])
        return float(xs[o][np.searchsorted(cw, cw[-1] / 2)])

    def window_weights(self, mask: np.ndarray) -> np.ndarray:
        """sample_weight 1/N_k within the subset (for episode-weighted AUROC / AP)."""
        em = self.ep[mask]
        w = np.zeros(int(mask.sum()))
        for k in np.unique(em):
            w[em == k] = 1.0 / (em == k).sum()
        return w


def pooled_mean(x: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Window-pooled mean (NOT used for headline metrics; for comparison in tests/docs)."""
    m = np.ones(len(x), bool) if mask is None else mask
    return float(np.mean(x[m]))


def bound_metrics(L: np.ndarray, c: np.ndarray, idx: EpisodeIndex, task: np.ndarray, d: float,
                  tasks: Iterable[str] = TASKS) -> dict:
    """Metrics of one bound L on the evaluation windows (pilot calib.py `metrics`).

    cov   P(c >= L)                       coverage (guaranteed >= 1 - alpha)
    fc    P(L > d and c < d)              false-clear probability (guaranteed <= alpha, since it implies c < L)
    dc    P(L > d)                        fraction declared clear (usefulness)
    cond  fc / dc = P(c < d | L > d)      encounter rate among declared clear (NOT guaranteed; nan if dc = 0)
    n_dc, n_enc                           raw window counts behind cond
    med_slack_cm                          episode-weighted median of c - L (inf if q = inf dominates)
    """
    out = {}
    for name, m in [("all", np.ones(len(c), bool))] + [(t, task == t) for t in tasks]:
        if not m.any():
            continue
        clear = L > d
        cov = idx.epw((c >= L).astype(float), m)
        dc = idx.epw(clear.astype(float), m)
        fc = idx.epw((clear & (c < d)).astype(float), m)
        out[name] = dict(cov=cov, fc=fc, dc=dc, cond=(fc / dc if dc > 0 else np.nan),
                         n_dc=int((clear & m).sum()), n_enc=int((clear & (c < d) & m).sum()),
                         med_slack_cm=idx.weighted_median((c - L) * 100, m))
    return out


def average_over_draws(metric_list: list[dict]) -> dict:
    """nan-mean of every metric over sub1 draws (counts become means, as in the pilot)."""
    keys = metric_list[0].keys()
    with warnings.catch_warnings():  # cond is nan in every draw when nothing is declared clear
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: {kk: float(np.nanmean([m[k][kk] for m in metric_list])) for kk in metric_list[0][k]} for k in keys}


def base_rates(c: np.ndarray, cnow: np.ndarray, idx: EpisodeIndex, task: np.ndarray, d: float,
               tasks: Iterable[str] = TASKS) -> dict:
    """Episode-weighted P(c < d), overall / per task, and among windows with c_now > d."""
    out = {}
    for name, m in [("all", np.ones(len(c), bool))] + [(t, task == t) for t in tasks]:
        if not m.any():
            continue
        out[name] = idx.epw((c < d).astype(float), m)
        mm = m & (cnow > d)
        out[name + "_cnow>d"] = idx.epw((c < d).astype(float), mm) if mm.any() else None
    return out


def paired_comparison(x_a: np.ndarray, x_b: np.ndarray) -> dict:
    """Paired per-episode comparison of two predictors (lower is better), Wilcoxon signed-rank test."""
    diff = x_a - x_b
    return dict(mean_a=float(x_a.mean()), mean_b=float(x_b.mean()), median_diff=float(np.median(diff)),
                wins_a=int((diff < 0).sum()), wins_b=int((diff > 0).sum()), n=int(len(diff)),
                p_wilcoxon=float(wilcoxon(x_a, x_b).pvalue))
