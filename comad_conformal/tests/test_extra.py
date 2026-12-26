"""Adaptive bound, goal swap and the extra evaluation step, on synthetic data."""
import os
import pickle

import numpy as np

from common.config import load_config
from common.io import load_json, pred_path, save_npz
from conformal.adaptive import fit_scale
from conformal.calibrate import conformal_quantile
from data.episodes import stack_windows
from data.folds import rotation_folds
from models.goal_swap import draw_donors, swap_goal
from models.predict import o2_paths_for_rotation, predict_cv
from tests.test_pipeline_synthetic import _episodes


def test_donors_same_task_other_episode():
    ep = np.repeat(np.arange(6), 10)
    task = np.array(["cabinet", "cart", "tabletop"])[ep % 3]
    D = draw_donors(ep, task, 4, 0)
    assert D.min() >= 0
    assert (task[D] == task[:, None]).all() and (ep[D] != ep[:, None]).all()
    assert (D == draw_donors(ep, task, 4, 0)).all()


def test_swap_changes_only_the_goal():
    R = np.random.default_rng(0).normal(size=(5, 30, 2, 3)).astype(np.float32)
    W = {"R": R.copy()}
    R2 = swap_goal(W, np.array([1, 2, 3, 4, 0]))["R"]
    assert (R2[:, :-1] == R[:, :-1]).all() and (R2[0, -1] == R[1, -1]).all() and (W["R"] == R).all()


def test_adaptive_scale_positive_and_valid():
    """Heteroscedastic errors: coverage holds and the adaptive margin follows the error size."""
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(300):
        n = 400
        f = rng.uniform(0, 1, (n, 2))
        c = rng.uniform(0.2, 1, n)
        chat = c + rng.normal(0, 0.01 + 0.1 * f[:, 0])
        tr = np.arange(n) < 200
        u = fit_scale(chat, c, f, tr)
        assert (u > 0).all()
        s = (chat - c) / u
        q = conformal_quantile(s[200:240], 0.1)
        cov.append((c[240:] >= chat[240:] - q * u[240:]).mean())
    assert 0.89 < np.mean(cov) < 0.94  # [1 - a, 1 - a + 1/41] up to simulation noise
    assert np.corrcoef(u, f[:, 0])[0, 1] > 0.8


def test_run_extra_evaluate(tmp_path):
    from scripts.run_extra import step_evaluate, swap_path

    cfg = load_config()
    cfg["paths"] = dict(interact_root="", data_dir="", out_dir=str(tmp_path / "out"), results_dir=str(tmp_path / "res"))
    cfg["conformal"]["n_draws"], cfg["bootstrap"]["n_boot"] = 3, 20
    os.makedirs(cfg["paths"]["out_dir"])
    rng = np.random.default_rng(0)
    eps = _episodes(rng)
    with open(tmp_path / "out" / "episodes.pkl", "wb") as f:
        pickle.dump(eps, f)
    from scripts.run_all import episodes_and_meta
    _, meta = episodes_and_meta(cfg, 12345)
    W = stack_windows(eps, range(len(eps)))
    for r in range(5):
        tr = [i for i in range(len(eps)) if meta["fold"][i] in rotation_folds(r)[0]]
        cv = predict_cv(W, ["P", "O", "O2"], o2_paths_for_rotation(eps, W, tr, cfg["online_goal"])[0])
        save_npz(pred_path(cfg["paths"]["out_dir"], 12345, "cv", 0, r), cv)
        save_npz(pred_path(cfg["paths"]["out_dir"], 12345, "interact", 0, r), cv)
        chat = cv["d_P"].min(1)
        save_npz(swap_path(cfg["paths"]["out_dir"], 12345, 0, r), dict(  # a "swap" that changes nothing
            ep=W["ep"], start=W["start"], chat_true=chat, fde_true=cv["fde_P"], chat_swap=np.stack([chat] * 2, 1),
            fde_swap=np.stack([cv["fde_P"] + 1] * 2, 1), shift_mm=np.zeros((len(chat), 2)), goal_moved_m=np.ones((len(chat), 2))))
    step_evaluate(cfg, 12345, [0])
    x = load_json(str(tmp_path / "res" / "fs12345" / "extra_interact_P_seed0.json"))
    # the plain bound computed two ways must agree
    a, b = x["adaptive"]["plain|0.2"]["all"], x["zone_alpha"]["A|sub1|pertask|0.2"]["all"]
    assert abs(a["cov"] - b["cov"]) < 1e-9 and abs(a["dc"] - b["dc"]) < 1e-9
    assert sum(v["n_windows"] for v in x["goal_cluster"].values()) == len(W["ep"])
    g = load_json(str(tmp_path / "res" / "fs12345" / "goalswap_interact_seed0.json"))
    assert abs(g["bound_true"]["all"]["cov"] - g["bound_swap"]["all"]["cov"]) < 1e-6
    assert g["all"]["FDE"]["wins_a"] == g["all"]["FDE"]["n"]
