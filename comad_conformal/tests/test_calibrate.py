"""Conformal quantile rules, hcp weights, sub1 coverage, Mondrian per-task calibration."""
import math

import numpy as np
import pytest

from conformal.calibrate import (RotationData, calibrate, conformal_quantile, hcp_quantile, hcp_weights,
                                 make_sub1_draws, quantile)


# ---------------- quantile index and +inf edge cases ----------------

@pytest.mark.parametrize("n,alpha,k", [(9, 0.1, 9), (19, 0.05, 19), (99, 0.1, 90), (20, 0.1, 19), (33, 0.1, 31)])
def test_quantile_index(n, alpha, k):
    s = np.random.default_rng(0).permutation(np.arange(1, n + 1)).astype(float)  # values 1..n, shuffled
    assert k == math.ceil((n + 1) * (1 - alpha))
    assert conformal_quantile(s, alpha) == float(k)  # the k-th smallest of 1..n is k


@pytest.mark.parametrize("n,alpha", [(0, 0.1), (8, 0.1), (18, 0.05), (1, 0.4)])
def test_quantile_infinite_when_index_exceeds_n(n, alpha):
    assert conformal_quantile(np.ones(n), alpha) == np.inf


def test_minimum_n_for_finite_bound():
    # a finite q needs n >= 1/alpha - 1: 9 at alpha = 0.1, 19 at alpha = 0.05
    assert np.isfinite(conformal_quantile(np.zeros(9), 0.1)) and np.isinf(conformal_quantile(np.zeros(8), 0.1))
    assert np.isfinite(conformal_quantile(np.zeros(19), 0.05)) and np.isinf(conformal_quantile(np.zeros(18), 0.05))


def test_bound_with_infinite_q_is_vacuous():
    chat = np.array([0.3, 0.5])
    L = chat - conformal_quantile(np.ones(3), 0.1)
    assert np.all(L == -np.inf) and np.all(np.array([0.0, 0.1]) >= L)


# ---------------- hcp ----------------

def test_hcp_weights_sum_to_one_with_inf_mass():
    ep = np.array([0, 0, 0, 1, 2, 2, 5, 5, 5, 5])
    w, n = hcp_weights(ep)
    assert n == 4
    assert np.isclose(w.sum() + 1 / (n + 1), 1.0)
    for k in np.unique(ep):  # every episode has total weight 1/(n+1)
        assert np.isclose(w[ep == k].sum(), 1 / (n + 1))


def test_hcp_one_window_per_episode_equals_split_conformal():
    rng = np.random.default_rng(1)
    s = rng.normal(size=30)
    for a in (0.05, 0.1, 0.2):
        assert hcp_quantile(s, np.arange(30), a) == conformal_quantile(s, a)


def test_hcp_infinite_when_finite_mass_too_small():
    s = np.arange(40.0)
    ep = np.repeat(np.arange(10), 4)  # n = 10 episodes: finite mass 10/11 < 0.95
    assert hcp_quantile(s, ep, 0.05) == np.inf
    assert np.isfinite(hcp_quantile(s, ep, 0.1))  # 10/11 >= 0.9


# ---------------- sub1 coverage on synthetic exchangeable episodes ----------------

def _episode_scores(rng, n_eps, a=1.0):
    """Hierarchical model: episode effect + within-episode noise; variable episode lengths."""
    out = []
    for _ in range(n_eps):
        mu = rng.normal(0, a)
        out.append(mu + rng.normal(0, 0.5, size=rng.integers(5, 60)))
    return out


def test_sub1_coverage_close_to_nominal():
    rng = np.random.default_rng(123)
    alpha, n_cal, trials = 0.1, 30, 3000
    hits = []
    for _ in range(trials):
        cal = _episode_scores(rng, n_cal)
        q = conformal_quantile(np.array([rng.choice(e) for e in cal]), alpha)  # one window per episode
        new = _episode_scores(rng, 1)[0]
        hits.append(rng.choice(new) <= q)  # uniform window of a new episode
    cov = np.mean(hits)
    se = math.sqrt(0.1 * 0.9 / trials)
    assert 1 - alpha - 4 * se <= cov <= 1 - alpha + 1 / (n_cal + 1) + 4 * se


def test_pooled_windows_can_undercover_while_sub1_does_not():
    """With strong episode effects, pooling windows of few long episodes under-covers new episodes."""
    rng = np.random.default_rng(7)
    alpha, trials = 0.1, 1500
    pooled, sub1 = [], []
    for _ in range(trials):
        cal = _episode_scores(rng, 12, a=2.0)
        new = rng.choice(_episode_scores(rng, 1, a=2.0)[0])
        pooled.append(new <= conformal_quantile(np.concatenate(cal), alpha))
        sub1.append(new <= conformal_quantile(np.array([rng.choice(e) for e in cal]), alpha))
    assert np.mean(sub1) >= 1 - alpha - 0.03
    assert np.mean(pooled) < np.mean(sub1)


# ---------------- Mondrian (per task) ----------------

def _two_task_rotation(rng, n_eps_per_task=40, scale_b=4.0):
    """Two tasks; task 'b' has 4x larger over-estimation errors. One rotation: half cal, half eval."""
    ep, task, c, chat = [], [], [], []
    k = 0
    for t, sc in [("a", 1.0), ("b", scale_b)]:
        for _ in range(2 * n_eps_per_task):
            n = int(rng.integers(5, 20))
            cc = rng.uniform(0.3, 1.0, n)
            ep += [k] * n; task += [t] * n; c += list(cc); chat += list(cc + rng.normal(0, 0.02 * sc, n))
            k += 1
    ep, task, c, chat = map(np.array, (ep, task, c, chat))
    cal = (ep % 2) == 0
    return RotationData(0, ep, task, c, chat[:, None], ~cal & False, cal, ~cal)


def test_mondrian_gives_per_task_coverage():
    rng = np.random.default_rng(3)
    cov = {"global": {"a": [], "b": []}, "pertask": {"a": [], "b": []}}
    for _ in range(30):
        rd = _two_task_rotation(rng)
        draws = make_sub1_draws(rd.ep, [rd.cal], 20, int(rng.integers(1e9)))
        res = calibrate([rd], draws, bounds=["A"], methods=["sub1"], scopes=["global", "pertask"], alphas=[0.1], tasks=["a", "b"])
        ev_task, ev_c = rd.task[rd.ev], rd.c[rd.ev]
        for scope in cov:
            for L in res.L[("A", "sub1", scope, 0.1)]:
                for t in "ab":
                    cov[scope][t].append(np.mean(ev_c[ev_task == t] >= L[0][ev_task == t]))
    # global calibration under-covers the hard task b and over-covers a; per task fixes both
    assert np.mean(cov["global"]["b"]) < 0.87 and np.mean(cov["global"]["a"]) > 0.95
    for t in "ab":
        assert abs(np.mean(cov["pertask"][t]) - 0.9) < 0.04


def test_sub1_draws_one_window_per_calibration_episode_and_shared():
    ep = np.repeat(np.arange(6), [3, 5, 2, 4, 1, 6])
    cal = np.isin(ep, [1, 3, 5])
    d1 = make_sub1_draws(ep, [cal, ~cal], 4, seed=0)
    d2 = make_sub1_draws(ep, [cal, ~cal], 4, seed=0)
    for rot1, rot2 in zip(d1, d2):
        for a, b in zip(rot1, rot2):
            assert np.array_equal(a, b)  # common random numbers: same seed, same draws
    for draw in d1[0]:
        assert sorted(ep[draw].tolist()) == [1, 3, 5]


def test_quantile_dispatch_group_filter():
    s = np.arange(10.0)
    ep = np.arange(10)
    grp = ep < 5
    draw = np.arange(10)
    assert quantile("sub1", s, ep, grp, grp, 0.5, draw) == conformal_quantile(s[:5], 0.5)
    assert quantile("pooled", s, ep, grp, grp, 0.5) == conformal_quantile(s[:5], 0.5)
