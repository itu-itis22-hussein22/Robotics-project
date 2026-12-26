"""Multi-hypothesis clearance: min over K, top-scored, c_beta; relaxed WTA loss (if torch is installed)."""
import numpy as np
import pytest

from conformal.scores import clearance
from multihyp.hypotheses import c_beta, clearance_per_hypothesis, k5_variants, min_over_k, top_scored


def _toy(N=4, K=3, T=15, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(N, T, 3))
    H = rng.normal(size=(N, K, T, 9, 3))
    return g, H


def test_min_over_k_equals_closest_hypothesis():
    g, H = _toy()
    chatk = clearance_per_hypothesis(g, H)
    for k in range(H.shape[1]):
        assert np.allclose(chatk[:, k], clearance(g, H[:, k]))  # each column = single-prediction clearance
    assert np.allclose(min_over_k(chatk), np.min([clearance(g, H[:, k]) for k in range(H.shape[1])], 0))


def test_min_over_k_is_never_larger_than_any_single_head():
    g, H = _toy(N=20, K=5, seed=1)
    chatk = clearance_per_hypothesis(g, H)
    assert np.all(min_over_k(chatk)[:, None] <= chatk)


def test_k_equals_one_reduces_to_single_prediction():
    g, H = _toy(K=1)
    assert np.allclose(min_over_k(clearance_per_hypothesis(g, H)), clearance(g, H[:, 0]))


def test_c_beta_limits():
    rng = np.random.default_rng(2)
    chatk = rng.uniform(0, 1, (50, 5))
    prob = rng.dirichlet(np.ones(5), 50)
    cb1, n1 = c_beta(chatk, prob, 1.0)
    assert np.allclose(cb1, chatk.min(1)) and np.all(n1 == 5)
    cb0, n0 = c_beta(chatk, prob, 1e-9)
    assert np.allclose(cb0, top_scored(chatk, prob)) and np.all(n0 == 1)
    cb5, n5 = c_beta(chatk, prob, 0.5)
    assert np.all(cb5 >= chatk.min(1)) and np.all(cb5 <= cb0) and np.all((1 <= n5) & (n5 <= 5))


def test_k5_variants_keys():
    chatk = np.ones((3, 5)); prob = np.full((3, 5), 0.2)
    ch, sizes = k5_variants(chatk, prob, (0.5, 0.8))
    assert set(ch) == {"min_k", "top_scored", "c_beta=0.5", "c_beta=0.8"} and set(sizes) == {"c_beta=0.5", "c_beta=0.8"}


def test_relaxed_wta_loss():
    torch = pytest.importorskip("torch")
    from multihyp.wta import relaxed_wta_loss

    L = torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.5, 6.0]])
    loss, mn, am = relaxed_wta_loss(L, eps=0.05)
    exp = np.mean([0.95 * 1 + 0.025 * 5, 0.95 * 0.5 + 0.025 * 10])
    assert np.isclose(float(loss), exp) and am.tolist() == [0, 1]
