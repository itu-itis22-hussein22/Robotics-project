"""Split-conformal calibration of the clearance bound (A) and the zone-derived bound (B).

Three ways to turn calibration scores into a quantile q:
  sub1   episode-level "subsample once" (Dunn et al.): one uniformly drawn window per
         calibration episode, ordinary split-conformal quantile. Repeated for n_draws
         random draws; metrics are averaged over draws.
  hcp    hierarchical conformal prediction (Lee et al.): every window of calibration episode
         k gets weight 1/((n+1) N_k), plus mass 1/(n+1) at +inf.
  pooled all calibration windows treated as exchangeable (NOT valid: windows overlap and
         cluster by episode; kept only as the pilot-v1 comparison).
Two scopes:
  global   one quantile from all calibration episodes;
  pertask  Mondrian: one quantile per task from that task's calibration episodes only.

The exact quantile rules (incl. +inf handling) reproduce the pilots' calib.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from common.constants import TASKS
from conformal.scores import bound_clearance, bound_zone, score_clearance, score_zone, sigma_t

# --------------------------------------------------------------------------------------
# Quantile rules
# --------------------------------------------------------------------------------------


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score; +inf if that index > n.

    Guarantee: if the n calibration scores and the test score are exchangeable, then
    P(s_test <= q) >= 1 - alpha, and <= 1 - alpha + 1/(n+1) when scores are a.s. distinct.
    For bound A (s = ^c - c) this is P(c >= ^c - q) >= 1 - alpha.
    Edge cases: n = 0 -> +inf; a finite q needs n >= 1/alpha - 1 (9 at alpha=0.1, 19 at 0.05).
    """
    s = np.asarray(scores)
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))  # same float expression as the pilot (reproducibility)
    return np.inf if k > n else float(np.sort(s)[k - 1])


def hcp_weights(episode_ids: np.ndarray) -> tuple[np.ndarray, int]:
    """Per-window weights 1/((n+1) N_k) for hcp. Returns (weights, n_episodes).

    The finite weights sum to n/(n+1); the remaining 1/(n+1) sits at +inf.
    """
    u, inv, cnt = np.unique(episode_ids, return_inverse=True, return_counts=True)
    n = len(u)
    return 1.0 / ((n + 1) * cnt[inv]), n


def hcp_quantile(scores: np.ndarray, episode_ids: np.ndarray, alpha: float) -> float:
    """Hierarchical conformal quantile q = inf{t : F(t) >= 1 - alpha}.

    F puts weight 1/((n+1) N_k) on each window of calibration episode k and 1/(n+1) on +inf.
    Guarantee (lower bound only): P(c >= L) >= 1 - alpha for a new episode and a uniformly
    drawn window of it, under hierarchical exchangeability (episodes exchangeable; windows
    within an episode exchangeable given the episode). Returns +inf when n/(n+1) < 1 - alpha.
    The 1e-12 tolerance avoids missing the exact 1 - alpha level by floating-point error.
    """
    s = np.asarray(scores)
    w, _ = hcp_weights(np.asarray(episode_ids))
    o = np.argsort(s)
    F = np.cumsum(w[o])
    i = np.searchsorted(F, 1 - alpha - 1e-12)
    return np.inf if i >= len(s) else float(s[o][i])


def pooled_quantile(scores: np.ndarray, alpha: float) -> float:
    """Plain split-conformal quantile over ALL calibration windows.

    Assumes window exchangeability, which does NOT hold (overlap, episode clustering). No
    guarantee is claimed; reported for comparison only.
    """
    return conformal_quantile(scores, alpha)


# --------------------------------------------------------------------------------------
# Subsample-once draws (common random numbers across predictors, bounds and alphas)
# --------------------------------------------------------------------------------------


def make_sub1_draws(ep: np.ndarray, cal_masks: list[np.ndarray], n_draws: int, seed: int) -> list[list[np.ndarray]]:
    """For each rotation (in order): n_draws arrays with one random window index per calibration episode.

    One Generator (default_rng(seed)) is consumed rotation by rotation, draw by draw, episode by
    episode (sorted episode ids), exactly as calib.py / k5an.py. Because the draws depend only on the
    window layout, every predictor gets the SAME draws, so differences between predictors are not
    due to different draws.
    """
    rng = np.random.default_rng(seed)
    out = []
    for cal in cal_masks:
        cal_eps = np.unique(ep[cal])
        pos = {k: np.where(ep == k)[0] for k in cal_eps}
        out.append([np.array([rng.choice(pos[k]) for k in cal_eps]) for _ in range(n_draws)])
    return out


def quantile(method: str, s: np.ndarray, ep: np.ndarray, cal_group: np.ndarray, group: np.ndarray,
             alpha: float, draw: np.ndarray | None = None) -> float:
    """q for one (method, group). cal_group = cal & group mask; draw = window indices of one sub1 draw."""
    if method == "sub1":
        idx = draw[group[draw]]  # keep the drawn windows of this group's (task's) episodes
        return conformal_quantile(s[idx], alpha)
    if method == "hcp":
        return hcp_quantile(s[cal_group], ep[cal_group], alpha)
    if method == "pooled":
        return pooled_quantile(s[cal_group], alpha)
    raise ValueError(method)


# --------------------------------------------------------------------------------------
# Calibration over the 5 rotations
# --------------------------------------------------------------------------------------


@dataclass
class RotationData:
    """Everything calibration needs from one rotation's prediction file (one predictor, one setting).

    All arrays are over ALL windows (same order in every rotation); masks select train/cal/eval.
    d: (N,T) per-frame predicted distance min_j ||g~ - ^y_j||; e: (N,T) arm error (bound B only).
    """
    rotation: int
    ep: np.ndarray
    task: np.ndarray
    c: np.ndarray
    d: np.ndarray
    train: np.ndarray
    cal: np.ndarray
    ev: np.ndarray
    e: np.ndarray | None = None
    chat: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.chat = self.d.min(1)


@dataclass
class CalibrationResult:
    """L[key][draw] = list over rotations of L on that rotation's eval windows; q[key] = per-(rotation, group) info."""
    L: dict = field(default_factory=dict)
    q: dict = field(default_factory=dict)


def calibrate(rots: list[RotationData], draws: list[list[np.ndarray]], bounds: Iterable[str] = ("A", "B"),
              methods: Iterable[str] = ("sub1", "hcp", "pooled"), scopes: Iterable[str] = ("global", "pertask"),
              alphas: Iterable[float] = (0.05, 0.10), alphas_A_extra: Iterable[float] = (),
              tasks: Iterable[str] = TASKS) -> CalibrationResult:
    """Run every (bound, method, scope, alpha) on every rotation (pilot calib.py inner loop).

    Keys are (bound, method, scope, alpha). Bound A additionally runs the alphas in
    alphas_A_extra (for the declared-clear-vs-alpha figure).
    Per-task (Mondrian) scope gives P(c >= L | task) >= 1 - alpha for every task (sub1), because
    each task is calibrated with its own exchangeable episodes.
    """
    tasks = list(tasks)
    res = CalibrationResult()
    for rd, rdraws in zip(rots, draws):
        sig = sigma_t(rd.e, rd.train) if rd.e is not None else None
        S = {"A": score_clearance(rd.chat, rd.c)}
        if sig is not None:
            S["B"] = score_zone(rd.e, sig)
        n_ev = int(rd.ev.sum())
        for bound in bounds:
            if bound not in S:
                continue
            s = S[bound]
            al = sorted(set(alphas) | (set(alphas_A_extra) if bound == "A" else set()))
            for a in al:
                for scope in scopes:
                    groups = [("all", np.ones_like(rd.ev))] if scope == "global" else [(t, rd.task == t) for t in tasks]
                    for method in methods:
                        key = (bound, method, scope, float(a))
                        nd = len(rdraws) if method == "sub1" else 1
                        res.L.setdefault(key, [[] for _ in range(nd)])
                        res.q.setdefault(key, [])
                        for di in range(nd):
                            L = np.full(n_ev, np.nan)
                            for g, gm in groups:
                                cm = rd.cal & gm
                                em = (gm & rd.ev)[rd.ev]  # positions of this group among eval windows
                                q = quantile(method, s, rd.ep, cm, gm, a, rdraws[di] if method == "sub1" else None)
                                m = rd.ev & gm
                                L[em] = bound_clearance(rd.chat[m], q) if bound == "A" else bound_zone(rd.d[m], q, sig)
                                radii = (q * sig * 100).tolist() if bound == "B" else None  # cm, all 15 frames
                                res.q[key].append(dict(rotation=rd.rotation, group=g, draw=di,
                                                       n_cal_eps=int(len(np.unique(rd.ep[cm]))), q=float(q),
                                                       radii_cm=radii))
                            res.L[key][di].append(L)
    return res


def summarise_q(qinfo: list[dict], bound: str, groups: Iterable[str]) -> dict:
    """Per group: share of +inf q, mean of finite q (cm for A, dimensionless q_B for B), mean radii (B)."""
    out = {}
    for g in groups:
        rows = [x for x in qinfo if x["group"] == g]
        if not rows:
            continue
        qs = np.array([x["q"] for x in rows])
        fin = qs[np.isfinite(qs)]
        rad = [x["radii_cm"] for x in rows if x["radii_cm"] is not None and np.isfinite(x["q"])]
        rad_mean = np.mean(rad, 0).tolist() if rad else None
        out[g] = dict(q_inf_frac=float(np.isinf(qs).mean()),
                      q_mean_finite=(float(fin.mean()) * (100 if bound == "A" else 1) if len(fin) else None),
                      radii_cm=rad_mean,
                      radii_cm_t3_8_15=([rad_mean[2], rad_mean[7], rad_mean[14]] if rad_mean else None),
                      n_cal_eps_mean=float(np.mean([x["n_cal_eps"] for x in rows])))
    return out
