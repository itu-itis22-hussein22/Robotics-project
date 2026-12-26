"""Per-cluster calibration: validity on synthetic clusters with very different errors."""
import numpy as np

from conformal.calibrate import RotationData
from scripts.run_ablations import cluster_bounds


def _rotation(rng, n_ep=90, n_w=20, hard_share=0.2):
    ep = np.repeat(np.arange(n_ep), n_w)
    lab = (rng.uniform(size=len(ep)) < hard_share).astype(int)
    c = rng.uniform(0.3, 1, len(ep))
    chat = c + rng.normal(0, np.where(lab == 1, 0.10, 0.01))
    return RotationData(0, ep, np.full(len(ep), "cart"), c, chat[:, None], ep < 10, (ep >= 10) & (ep < 50), ep >= 50), lab


def test_each_cluster_is_covered():
    rng = np.random.default_rng(0)
    cov = {0: [], 1: []}
    for i in range(60):
        rd, lab = _rotation(rng)
        Ls, sizes = cluster_bounds([rd], [lab], 0.1, 3, i)
        assert min(sizes) >= 30
        for g in (0, 1):
            m = rd.ev & (lab == g)
            cov[g].append(np.mean([(rd.c[m] >= L[m]).mean() for L in Ls]))
    for g in (0, 1):  # [0.9, 0.9 + 1/41] up to simulation noise
        assert 0.89 < np.mean(cov[g]) < 0.94


def test_small_cluster_gets_infinite_margin():
    rd, lab = _rotation(np.random.default_rng(0))
    lab[:] = 0
    lab[(rd.ep >= 10) & (rd.ep < 18)] = 1  # only 8 calibration episodes (< 1/alpha - 1 = 9)
    lab[rd.ep == 60] = 1
    Ls, sizes = cluster_bounds([rd], [lab], 0.1, 2, 0)
    assert 8 in sizes and np.isneginf(Ls[0][rd.ep == 60]).all() and np.isfinite(Ls[0][rd.ep == 61]).all()


def test_calibration_size_matches_theory():
    """Exchangeable scores: mean coverage follows ceil((n+1)(1-a))/(n+1); 5 episodes give no finite bound."""
    from common.config import load_config
    from scripts.run_ablations import eval_ncal

    cfg = load_config()
    cfg["data"]["tasks"], cfg["ablation"]["n_cal_repeats"] = ["cart"], 60
    rng = np.random.default_rng(1)
    ep = np.repeat(np.arange(600), 5)
    c = rng.uniform(0.3, 1, len(ep))
    chat = c + rng.normal(0, 0.05, len(ep))
    f = ep % 5  # every episode is evaluated in exactly one rotation, as in the real folds
    rots = [RotationData(k, ep, np.full(len(ep), "cart"), c, chat[:, None], (f == (k + 3) % 5) | (f == (k + 4) % 5),
                         (f == (k + 1) % 5) | (f == (k + 2) % 5), f == k) for k in range(5)]
    r = eval_ncal(rots, cfg)
    assert r["cart|5"]["no_finite_bound"] == 1 and r["cart|5"]["dc"] == 0 and r["cart|5"]["cov"] == 1
    for n in (9, 17, 25):
        assert abs(r[f"cart|{n}"]["cov"] - r[f"cart|{n}"]["expected"]) < 0.04
    assert r["cart|9"]["q_sd_cm"] > r["cart|25"]["q_sd_cm"] > r["cart|all"]["q_sd_cm"]
