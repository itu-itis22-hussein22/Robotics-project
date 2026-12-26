"""End-to-end CPU run of evaluate -> summary -> tables -> figures on synthetic episodes.

The constant-velocity predictor is real (numpy). A fake "interact" predictor (CV + noise, two
training seeds) and fake K=5 / strict-LPO files stand in for the GPU-trained models.
"""
import os
import pickle
import sys

import numpy as np

from common.config import load_config
from common.io import load_json, lpo_pred_path, pred_path, save_npz
from data.episodes import stack_windows, window_starts
from data.folds import rotation_folds
from models.predict import o2_paths_for_rotation, predict_cv


def _episodes(rng, n_per_task=25, T=50):
    eps = []
    users = {"cabinet": ["1", "2", "3"], "cart": ["2", "4", "5"], "tabletop": ["7", "10", "11"]}
    for task, close in [("cabinet", 0.6), ("cart", 0.15), ("tabletop", 0.3)]:
        for k in range(n_per_task):
            a = np.cumsum(rng.normal(0, 0.004, (T, 9, 3)), 0).astype(np.float32) + 1.0
            r = np.ones((T, 2, 3), np.float32)
            target = a[:, 5].mean(0) + np.array([close, 0, 0], np.float32)
            path = np.linspace(target + [0.5, 0, 0], target, T) + rng.normal(0, 0.03, (T, 3)) * np.linspace(0, 1, T)[:, None]
            r[:, 1] = path; r[:, 0] = path + 0.05
            b = np.ones((T, 2, 3), np.float32)
            eps.append(dict(id=f"train/{task}/{k}", split="train", task=task, epi=str(k), a=a, b=b, r=r,
                            starts=window_starts(a, b, r), meta={"Person_1": int(users[task][k % 3])}, keys=["P1", "P2", "R"]))
    return eps


def test_end_to_end(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))
    from scripts import make_figures, make_tables
    from scripts.run_all import episodes_and_meta, step_evaluate, step_summary

    rng = np.random.default_rng(0)
    cfg = load_config()
    cfg["paths"] = dict(interact_root=str(tmp_path / "interact"), data_dir=str(tmp_path / "data"),
                        out_dir=str(tmp_path / "out"), results_dir=str(tmp_path / "results"))
    cfg["conformal"]["n_draws"] = 4
    cfg["conformal"]["alpha_sweep"] = [0.2]
    cfg["bootstrap"]["n_boot"] = 50
    cfg["models"]["learned"] = ["interact"]
    fs = 12345
    os.makedirs(cfg["paths"]["out_dir"])
    eps = _episodes(rng)
    with open(os.path.join(cfg["paths"]["out_dir"], "episodes.pkl"), "wb") as f:
        pickle.dump(eps, f)
    eps, meta = episodes_and_meta(cfg, fs)
    W = stack_windows(eps, range(len(eps)))
    out = cfg["paths"]["out_dir"]
    for r in range(5):
        tr = [i for i in range(len(eps)) if meta["fold"][i] in rotation_folds(r)[0]]
        GT, _ = o2_paths_for_rotation(eps, W, tr, cfg["online_goal"])
        cv = predict_cv(W, ["P", "O", "O2"], GT)
        save_npz(pred_path(out, fs, "cv", 0, r), cv)
        for s in (0, 1):  # fake learned model: CV prediction with smaller, seed-dependent noise
            fake = dict(cv)
            for S in ("P", "O", "O2"):
                fake[f"d_{S}"] = cv[f"d_{S}"] + rng.normal(0, 0.01, cv[f"d_{S}"].shape)
                fake[f"e_{S}"] = 0.3 * cv[f"e_{S}"]
                fake[f"fde_{S}"] = 0.3 * cv[f"fde_{S}"]
            save_npz(pred_path(out, fs, "interact", s, r), fake)
            K = 5
            chat = fake["d_P"].min(1)
            k5 = {"ep": W["ep"], "start": W["start"]}
            for S in ("P", "O"):
                k5[f"chatk_{S}"] = (chat[:, None] + np.abs(rng.normal(0, 0.02, (len(chat), K)))).astype(np.float32)
                k5[f"prob_{S}"] = rng.dirichlet(np.ones(K), len(chat)).astype(np.float32)
                k5[f"fdek_{S}"] = (fake[f"fde_{S}"][:, None] + rng.uniform(0, 5, (len(chat), K))).astype(np.float32)
            save_npz(pred_path(out, fs, "interact_k5", s, r), k5)
            if r == 0:
                for U in ("2", "4", "5"):
                    save_npz(lpo_pred_path(out, fs, "interact", s, "cart", U), fake)

    step_evaluate(cfg, [fs], [0, 1])
    rd = cfg["paths"]["results_dir"]
    res = load_json(os.path.join(rd, f"fs{fs}", "interact_P_seed0.json"))
    m = res["table"]["A|sub1|pertask|0.1"]["metrics"]["all"]
    assert 0 <= m["cov"] <= 1 and m["fc"] <= 1 - m["cov"] + 1e-9
    assert res["n_eval_eps"] == len(eps)  # every episode evaluated exactly once
    assert "boot_ep" in res["headline"] and res["headline"]["boot_participant"]["n_participants"] == 8
    assert os.path.exists(os.path.join(rd, f"fs{fs}", "interact_k5_P_seed1.json"))
    assert os.path.exists(os.path.join(rd, f"fs{fs}", "lpo_strict_seed0.json"))

    summ = step_summary(cfg, [fs])
    e = summ[f"fs{fs}/interact_P"]["table/A|sub1|pertask|0.1/metrics/all/cov"]
    assert e["n"] == 2 and e["std"] >= 0

    cfg_path = tmp_path / "cfg.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(cfg))
    sys.argv = ["make_tables", "--config", str(cfg_path)]
    make_tables.main()
    assert "Bounds" in (tmp_path / "results" / "tables.md").read_text(encoding="utf-8")
    sys.argv = ["make_figures", "--config", str(cfg_path), "--fold-seed", str(fs)]
    make_figures.main()
    figs = os.listdir(tmp_path / "results" / "figures")
    assert {"coverage_per_task.png", "declared_clear_vs_alpha.png", "zone_radius_vs_horizon.png",
            "early_warning_pr.png", "lead_time_hist.png", "example_trajectory.png"} <= set(figs)
