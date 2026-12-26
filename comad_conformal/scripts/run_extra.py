"""Additional analyses that run_all.py does not cover.

    python scripts/run_extra.py --steps train    --train-seeds 0 1 2   # GPU: InteRACT + goal-swap predictions
    python scripts/run_extra.py --steps evaluate --train-seeds 0 1 2   # CPU: everything below

  zone_alpha    zone-derived bound at alpha = 0.2 (run_all has 0.05 and 0.1)
  adaptive      normalised clearance score (conformal/adaptive.py)
  warning_L     early warning with the calibrated bound L instead of ^c
  goal_cluster  coverage per robot-goal cluster
  goal_swap     sensitivity of the prediction to the robot goal (models/goal_swap.py)
All use the folds, sub1 draws and episode-weighted metrics of run_all.py.
Output: results/fs<f>/extra_<model>_<setting>_seed<s>.json and goalswap_interact_seed<s>.json.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.config import derive_seed, load_config  # noqa: E402
from common.constants import GRIPPER  # noqa: E402
from common.io import load_npz, model_path, pred_path, save_json, save_npz  # noqa: E402
from conformal.adaptive import fit_scale, motion_features  # noqa: E402
from conformal.bootstrap import episode_bootstrap  # noqa: E402
from conformal.calibrate import calibrate, make_sub1_draws, quantile  # noqa: E402
from conformal.metrics import EpisodeIndex, average_over_draws, bound_metrics, paired_comparison  # noqa: E402
from data.episodes import stack_windows  # noqa: E402
from models.goal_swap import draw_donors, predict_goal_swap  # noqa: E402
from models.predict import fit_reach_targets  # noqa: E402
from scripts.evaluate import rotation_data  # noqa: E402
from scripts.run_all import episodes_and_meta, episodes_in, get_o2_paths, load_rotations, rot_split  # noqa: E402
from warning.early_warning import (detect_onsets, lead_time_summary, ranking_metrics, recall_at_fa,  # noqa: E402
                                   recall_heldout_threshold, window_lookup)


def swap_path(out_dir: str, fs: int, s: int, r: int) -> str:
    return pred_path(out_dir, fs, "goalswap_interact", s, r)


# ------------------------------------------------------------------ training (GPU)

def step_train(cfg: dict, fs: int, seeds: list[int], rotations: list[int]) -> None:
    """Same training recipe, seeds and prediction files as run_all.py, plus the goal-swap predictions."""
    from models.predict import predict_cv, predict_model
    from models.train import load_trained, save_model, train_hr_model

    p, t, x = cfg["paths"], cfg["training"], cfg["extra"]
    eps, meta = episodes_and_meta(cfg, fs)
    W = stack_windows(eps, range(len(eps)))
    donors = draw_donors(W["ep"], meta["task"][W["ep"]], x["n_swaps"], x["swap_seed"])
    for r in rotations:
        o2 = get_o2_paths(cfg, fs, r, eps, meta, W)
        fn = pred_path(p["out_dir"], fs, "cv", 0, r)
        if not os.path.exists(fn):
            save_npz(fn, predict_cv(W, cfg["models"]["settings"], o2))
        for s in seeds:
            fn, ck = pred_path(p["out_dir"], fs, "interact", s, r), model_path(p["out_dir"], fs, "interact", s, r)
            if os.path.exists(fn) and os.path.exists(swap_path(p["out_dir"], fs, s, r)):
                continue
            if os.path.exists(ck):
                model = load_trained("interact", ck, p["interact_root"], t["device"])
            else:
                model, log = train_hr_model("interact", eps, episodes_in(meta, rot_split(cfg, r)[0]), p["interact_root"],
                                            derive_seed(0, s, r), t["epochs"], t["lr"], t["adam_default_lr"],
                                            t["batch_size"], t["device"], log_every=10)
                save_model(model, ck)
                save_json(log, ck.replace(".pt", "_log.json"))
            save_npz(fn, predict_model(model, "interact", W, cfg["models"]["settings"], t["device"], t["predict_batch_size"], o2))
            save_npz(swap_path(p["out_dir"], fs, s, r), predict_goal_swap(model, W, donors, t["device"], t["predict_batch_size"]))
            print("done", "seed", s, "rotation", r, flush=True)


# ------------------------------------------------------------------ evaluation (CPU)

def per_task_bounds(rots, draws, scores, margin, alpha: float, scope: str, tasks) -> list[np.ndarray]:
    """One out-of-fold L (all windows, global order) per sub1 draw, with L = ^c - q * margin.

    scores, margin: per rotation (N,). margin = 1 gives the plain clearance bound.
    """
    n_draws = len(draws[0])
    Ls = [np.full(len(rots[0].ep), np.nan) for _ in range(n_draws)]
    for rd, rdraws, s, m in zip(rots, draws, scores, margin):
        groups = [np.ones_like(rd.ev)] if scope == "global" else [rd.task == t for t in tasks]
        for L, dr in zip(Ls, rdraws):
            for g in groups:
                q = quantile("sub1", s, rd.ep, rd.cal & g, g, alpha, dr)
                w = rd.ev & g
                L[w] = rd.chat[w] - q * m[w]
    return Ls


def eval_zone(rots, draws, cfg) -> dict:
    """Zone-derived bound at the extra alphas, next to the clearance bound at the same alpha."""
    tasks, d, al = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], cfg["extra"]["zone_alphas"]
    res = calibrate(rots, draws, ["A", "B"], ["sub1"], ["global", "pertask"], al, [], tasks)
    ep, c, tk = (np.concatenate([getattr(rd, k)[rd.ev] for rd in rots]) for k in ("ep", "c", "task"))
    idx = EpisodeIndex(ep)
    return {"|".join(map(str, k)): average_over_draws([bound_metrics(np.concatenate(L), c, idx, tk, d, tasks) for L in v])
            for k, v in res.L.items()}


def eval_adaptive(rots, draws, feats, cfg) -> dict:
    tasks, d = cfg["data"]["tasks"], cfg["conformal"]["d_clear"]
    U = [fit_scale(rd.chat, rd.c, feats, rd.train) for rd in rots]
    one = [np.ones(len(rd.c)) for rd in rots]
    c, tk, idx = rots[0].c, rots[0].task, EpisodeIndex(rots[0].ep)
    out = {}
    for a in cfg["extra"]["adaptive_alphas"]:
        for name, margin in [("plain", one), ("adaptive", U)]:
            S = [(rd.chat - rd.c) / m for rd, m in zip(rots, margin)]
            Ls = per_task_bounds(rots, draws, S, margin, a, "pertask", tasks)
            out[f"{name}|{a}"] = average_over_draws([bound_metrics(L, c, idx, tk, d, tasks) for L in Ls])
    return out


def mean_dicts(ds: list[dict]) -> dict:
    """Leaf-wise mean over draws of nested dicts (non-numeric leaves and lists are dropped)."""
    out = {}
    for k, v in ds[0].items():
        if isinstance(v, dict):
            out[k] = mean_dicts([x[k] for x in ds])
        elif isinstance(v, (int, float)) and v is not None:
            out[k] = float(np.mean([x[k] for x in ds]))
    return out


def eval_warning(rots, draws, files, onsets, meta, cfg) -> dict:
    """Early warning with L (per task, headline alpha), averaged over draws, and with ^c for reference.

    Two uses of L: (i) as a ranking score with the threshold tuned to 10% false alarms, as for ^c;
    (ii) as an untuned alarm that fires whenever the window is not declared clear (L <= d).
    """
    tasks, d, fa = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], cfg["warning"]["false_alarm_rate"]
    a = cfg["conformal"]["headline"]["alpha"]
    rd0, n = rots[0], len(rots[0].ep)
    c, ep, tk, cnow = rd0.c, rd0.ep, rd0.task, files[0]["cnow"].astype(float)
    lookup = window_lookup(ep, files[0]["start"])
    chat = np.empty(n)
    for rd in rots:
        chat[rd.ev] = rd.chat[rd.ev]

    def tuned(value, per_rot_value) -> dict:
        rk = ranking_metrics({"s": -value}, c, cnow, ep, tk, d, tasks)
        r = recall_at_fa(value, c, cnow, tk, d, fa)
        r.update(recall_heldout_threshold([dict(value=v, c=rd.c, cnow=cnow, cal=rd.cal, ev=rd.ev)
                                           for v, rd in zip(per_rot_value, rots)], d, fa))
        lt = lead_time_summary(onsets, lookup, value < r["tau_m"], meta["task"], cfg["warning"]["max_lead_frames"], tasks)
        return dict(rank={t: rk[t]["s"] for t in rk if "s" in rk[t]}, recall=r,
                    lead={k: lt[k] for k in ("median_lead_s", "frac_ge_0p5s") if k in lt})

    cand, pos = cnow > d, c < d
    tuned_L, alarm = [], []
    for di in range(len(draws[0])):
        per_rot = []
        for rd, rdraws in zip(rots, draws):
            q = np.empty(n)
            for t in tasks:
                g = rd.task == t
                q[g] = quantile("sub1", rd.chat - rd.c, rd.ep, rd.cal & g, g, a, rdraws[di])
            per_rot.append(rd.chat - q)
        L = np.empty(n)
        for rd, v in zip(rots, per_rot):
            L[rd.ev] = v[rd.ev]
        tuned_L.append(tuned(L, per_rot))
        warn = L <= d
        row = {}
        for name, m in [("all", np.ones(n, bool))] + [(t, tk == t) for t in tasks]:
            if (m & cand & pos).any():
                row[name] = dict(recall=float(warn[m & cand & pos].mean()), fa=float(warn[m & cand & ~pos].mean()),
                                 precision=float(pos[m & cand & warn].mean()))
        lt = lead_time_summary(onsets, lookup, warn, meta["task"], cfg["warning"]["max_lead_frames"], tasks)
        row["lead"] = {k: lt[k] for k in ("median_lead_s", "frac_ge_0p5s") if k in lt}
        alarm.append(row)
    return {"chat": tuned(chat, [rd.chat for rd in rots]), "L": mean_dicts(tuned_L), "not_clear_alarm": mean_dicts(alarm)}


def goal_clusters(eps, W, cfg) -> tuple[np.ndarray, dict]:
    """Cluster label per window: nearest reach target to the recorded gripper position at the horizon.

    The targets are fitted once per task on all episodes, because the labels only group windows for
    reporting; they never enter prediction or calibration. Labels are ordered by cluster size.
    """
    o, end = cfg["online_goal"], W["R"][:, -1, GRIPPER]
    tk = np.array([eps[i]["task"] for i in W["ep"]])
    lab, info = np.full(len(end), -1), {}
    for t in cfg["data"]["tasks"]:
        f = fit_reach_targets(eps, range(len(eps)), t, tuple(o["k_range"]), o["kmeans_n_init"], o["kmeans_seed"],
                              o["speed_threshold"], o["min_run"])
        m = tk == t
        j = np.linalg.norm(end[m][:, None] - f["centres"][None], axis=-1).argmin(1)
        order = np.argsort(-np.bincount(j, minlength=f["k"]), kind="stable")
        lab[m] = np.argsort(order)[j]
        info[t] = dict(k=f["k"], silhouette=f["silhouette"], centres=np.round(f["centres"][order], 3).tolist())
    return lab, info


def eval_clusters(rots, draws, lab, cfg) -> dict:
    """Headline bound per robot-goal cluster. Coverage is guaranteed per task, NOT per cluster."""
    tasks, d, a = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], cfg["conformal"]["headline"]["alpha"]
    rd0, idx = rots[0], EpisodeIndex(rots[0].ep)
    Ls = per_task_bounds(rots, draws, [rd.chat - rd.c for rd in rots], [np.ones(len(rd.c)) for rd in rots], a, "pertask", tasks)
    cov, dc = np.mean([rd0.c >= L for L in Ls], 0), np.mean([L > d for L in Ls], 0)
    fc = np.mean([(L > d) & (rd0.c < d) for L in Ls], 0)
    out = {}
    for t in tasks:
        for k in np.unique(lab[rd0.task == t]):
            m = (rd0.task == t) & (lab == k)
            v, e = idx.per_episode(cov, m)
            ci = episode_bootstrap({"cov": v}, cfg["bootstrap"]["n_boot"], np.random.default_rng(cfg["bootstrap"]["seed"]))["cov"]
            out[f"{t}|{k}"] = dict(cov=float(v.mean()), cov_lo=ci[1], cov_hi=ci[2], dc=idx.epw(dc, m), fc=idx.epw(fc, m),
                                   encounter=idx.epw((rd0.c < d).astype(float), m), n_windows=int(m.sum()), n_eps=int(len(e)))
    return out


def eval_goal_swap(rots, draws, swaps: list[dict], cnow, cfg) -> dict:
    """True versus swapped goal on evaluation windows; margins q come from the true-goal calibration."""
    tasks, d, a = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], cfg["conformal"]["headline"]["alpha"]
    rd0, n = rots[0], len(rots[0].ep)
    idx = EpisodeIndex(rd0.ep)
    K = swaps[0]["chat_swap"].shape[1]
    ch, ft = np.empty(n), np.empty(n)
    cs, fsw, sh, mv = (np.empty((n, K)) for _ in range(4))
    for rd, Z in zip(rots, swaps):
        ev = rd.ev
        ch[ev], ft[ev] = Z["chat_true"][ev], Z["fde_true"][ev]
        cs[ev], fsw[ev], sh[ev], mv[ev] = Z["chat_swap"][ev], Z["fde_swap"][ev], Z["shift_mm"][ev], Z["goal_moved_m"][ev]
    err_t, err_s = np.abs(ch - rd0.c) * 100, np.abs(cs - rd0.c[:, None]).mean(1) * 100
    out = {}
    for name, m in [("all", np.ones(n, bool))] + [(t, rd0.task == t) for t in tasks]:
        pe = lambda x: idx.per_episode(x, m)[0]  # noqa: E731
        out[name] = dict(goal_moved_cm=idx.epw(mv.mean(1) * 100, m), shift_mm=idx.epw(sh.mean(1), m),
                         FDE=paired_comparison(pe(ft), pe(fsw.mean(1))), abs_chat_minus_c_cm=paired_comparison(pe(err_t), pe(err_s)))
    one = [np.ones(n)] * len(rots)
    S = [rd.chat - rd.c for rd in rots]
    Lt = per_task_bounds(rots, draws, S, one, a, "pertask", tasks)
    out["bound_true"] = average_over_draws([bound_metrics(L, rd0.c, idx, rd0.task, d, tasks) for L in Lt])
    out["bound_swap"] = average_over_draws([bound_metrics(L - ch + cs[:, k], rd0.c, idx, rd0.task, d, tasks)
                                            for L in Lt for k in range(K)])
    ap = lambda v: ranking_metrics({"s": -v}, rd0.c, cnow, rd0.ep, rd0.task, d, tasks)["all"]["s"]  # noqa: E731
    out["warning_true"], out["warning_swap"] = ap(ch), mean_dicts([ap(cs[:, k]) for k in range(K)])
    return out


def step_evaluate(cfg: dict, fs: int, seeds: list[int]) -> None:
    p, cc = cfg["paths"], cfg["conformal"]
    eps, meta = episodes_and_meta(cfg, fs)
    W = stack_windows(eps, range(len(eps)))
    feats, onsets = motion_features(W), detect_onsets(eps, cc["d_clear"])
    lab, info = goal_clusters(eps, W, cfg)
    rd = os.path.join(p["results_dir"], f"fs{fs}")
    save_json(info, os.path.join(rd, "goal_clusters.json"))
    for model, s in [("cv", 0)] + [("interact", s) for s in seeds]:
        files = load_rotations(cfg, fs, model, s)
        if files is None:
            print("missing predictions", model, s)
            continue
        for S in cfg["models"]["settings"]:
            rots = rotation_data(files, f"d_{S}", f"e_{S}", meta["fold"], meta["task"], cfg["folds"])
            draws = make_sub1_draws(rots[0].ep, [x.cal for x in rots], cc["n_draws"], cc["draw_seed"])
            save_json(dict(model=model, setting=S, train_seed=s, fold_seed=fs, zone_alpha=eval_zone(rots, draws, cfg),
                           adaptive=eval_adaptive(rots, draws, feats, cfg), warning_L=eval_warning(rots, draws, files, onsets, meta, cfg),
                           goal_cluster=eval_clusters(rots, draws, lab, cfg)), os.path.join(rd, f"extra_{model}_{S}_seed{s}.json"))
            fns = [swap_path(p["out_dir"], fs, s, r) for r in range(len(rots))]
            if model == "interact" and S == "P" and all(map(os.path.exists, fns)):
                save_json(eval_goal_swap(rots, draws, [load_npz(f) for f in fns], files[0]["cnow"].astype(float), cfg),
                          os.path.join(rd, f"goalswap_interact_seed{s}.json"))
            print("evaluated", model, S, s, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", nargs="+", default=["train", "evaluate"], choices=["train", "evaluate"])
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rotations", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fold-seed", type=int, default=12345)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    for k in ("interact_root", "data_dir", "out_dir", "results_dir"):
        ap.add_argument("--" + k.replace("_", "-"), default=None, help=f"overrides paths.{k}")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for k in ("interact_root", "data_dir", "out_dir", "results_dir"):
        if getattr(a, k):
            cfg["paths"][k] = getattr(a, k)
    cfg["training"]["epochs"] = a.epochs or cfg["training"]["epochs"]
    cfg["training"]["device"] = a.device or cfg["training"]["device"]
    if "train" in a.steps:
        step_train(cfg, a.fold_seed, a.train_seeds, a.rotations)
    if "evaluate" in a.steps:
        step_evaluate(cfg, a.fold_seed, a.train_seeds)


if __name__ == "__main__":
    main()
