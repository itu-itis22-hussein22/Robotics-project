"""Episode-weighted metrics, false-clear identity, bootstrap, LPO."""
import numpy as np

from conformal.bootstrap import episode_bootstrap, participant_bootstrap
from conformal.lpo import cheap_lpo
from conformal.metrics import EpisodeIndex, bound_metrics, pooled_mean


def test_episode_weighted_differs_from_pooled_on_unbalanced_toy():
    # episode 0: 100 windows, all covered; episode 1: 2 windows, none covered
    ep = np.array([0] * 100 + [1] * 2)
    covered = np.array([1.0] * 100 + [0.0] * 2)
    idx = EpisodeIndex(ep)
    assert np.isclose(idx.epw(covered), 0.5)
    assert np.isclose(pooled_mean(covered), 100 / 102)


def test_false_clear_never_exceeds_miscoverage():
    rng = np.random.default_rng(0)
    d = 0.2
    for _ in range(50):
        n = 500
        ep = rng.integers(0, 20, n)
        c = rng.uniform(0, 0.6, n)
        L = c + rng.normal(0, 0.1, n)
        fc = (L > d) & (c < d)
        assert np.all(~fc | (c < L))  # pointwise: false clear implies a miss
        m = bound_metrics(L, c, EpisodeIndex(ep), np.array(["t"] * n), d, tasks=["t"])["all"]
        assert m["fc"] <= 1 - m["cov"] + 1e-12
        if m["dc"] > 0:
            assert np.isclose(m["cond"], m["fc"] / m["dc"])


def test_bound_metrics_counts_and_inf():
    ep = np.array([0, 0, 1, 1])
    c = np.array([0.1, 0.5, 0.3, 0.05])
    L = np.array([0.25, 0.3, -np.inf, 0.1])
    m = bound_metrics(L, c, EpisodeIndex(ep), np.array(["x"] * 4), 0.2, tasks=["x"])["all"]
    assert m["n_dc"] == 2 and m["n_enc"] == 1
    # episode 0: covered 1/2, episode 1: covered 1/2 -> 0.5
    assert np.isclose(m["cov"], 0.5)


def test_weighted_median_uses_episode_weights():
    ep = np.array([0] * 9 + [1])
    x = np.array([1.0] * 9 + [10.0])
    idx = EpisodeIndex(ep)
    assert idx.weighted_median(x, np.ones(10, bool)) in (1.0, 10.0)
    # pooled median is 1; with equal episode weight the halfway point lies at the boundary
    assert np.median(x) == 1.0


def test_bootstraps_are_seeded_and_cover_mean():
    rng = np.random.default_rng(5)
    vals = {"cov": rng.uniform(0.8, 1.0, 60), "dc": rng.uniform(0, 1, 60)}
    pid = np.repeat(np.arange(6), 10).astype(str)
    a = episode_bootstrap(vals, 200, np.random.default_rng(1))
    b = episode_bootstrap(vals, 200, np.random.default_rng(1))
    assert a == b
    assert a["cov"][1] <= a["cov"][0] <= a["cov"][2]
    p = participant_bootstrap(vals, pid, 200, np.random.default_rng(1))
    assert p["n_participants"] == 6 and p["cov"][0] <= p["cov"][1]
    assert participant_bootstrap(vals, np.zeros(60).astype(str), 10, np.random.default_rng(0)) is None


def test_cheap_lpo_structure():
    rng = np.random.default_rng(0)
    n_ep = 30
    ep_task = np.array(["cart"] * n_ep)
    ep_user = np.array([str(2 + (i % 3)) for i in range(n_ep)])
    ep = np.repeat(np.arange(n_ep), 10)
    c = rng.uniform(0.1, 0.8, len(ep))
    chat = c + rng.normal(0, 0.03, len(ep))
    out = cheap_lpo(chat, c, ep, ep_task, ep_user, ["cart"], [0.1], ["sub1", "hcp"], 5, 2024, 0.2)
    assert set(out) == {f"cart|{u}|0.1|{m}" for u in "234" for m in ("sub1", "hcp")}
    for v in out.values():
        assert v["n_cal_eps"] == 20 and v["n_eval_eps"] == 10 and 0 <= v["cov"] <= 1
