"""Ablations: no pre-training, margin per goal cluster, declaration distance, horizon, calibration size.

    python scripts/run_ablations.py --steps train    [--shard 0/2]   # GPU: InteRACT from scratch
    python scripts/run_ablations.py --steps evaluate                  # CPU; needs run_extra.py's predictions

  scratch    InteRACT trained on the human-robot folds from random weights, 30 and 100 epochs
  cluster    one margin per robot-goal cluster instead of one per task
  distance   declared clear / encounter rate / warning for d = 10 ... 30 cm
  horizon    clearance over the next 1/3, 2/3 and 1 s (same 1 s predictions, cut short)
  ncal       number of calibration episodes per task
Output: results/fs<f>/ablation_<name>_seed<s>.json.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.config import derive_seed, load_config  # noqa: E402
from common.constants import GRIPPER, T_IN  # noqa: E402
from common.io import load_json, load_npz, model_path, pred_path, save_json, save_npz  # noqa: E402
from conformal.calibrate import RotationData, calibrate, conformal_quantile, make_sub1_draws  # noqa: E402
from conformal.metrics import EpisodeIndex, average_over_draws, base_rates, bound_metrics, paired_comparison  # noqa: E402
from conformal.scores import dist_over_joints  # noqa: E402
from data.episodes import stack_windows  # noqa: E402
from models.predict import fit_reach_targets  # noqa: E402
from scripts.evaluate import rotation_data  # noqa: E402
from scripts.run_all import episodes_and_meta, episodes_in, get_o2_paths, load_rotations, o2_path_file, rot_split  # noqa: E402
from scripts.run_extra import goal_clusters, per_task_bounds  # noqa: E402
from warning.early_warning import ranking_metrics, recall_at_fa, recall_heldout_threshold  # noqa: E402


# ------------------------------------------------------------------ no pre-training (GPU)

def step_train(cfg: dict, fs: int, seeds: list[int], shard: tuple[int, int]) -> None:
    """One run of max(scratch_epochs) epochs per (seed, rotation), from random weights.

    Kept: weights every checkpoint_every epochs and at scratch_epochs; full predictions at
    scratch_epochs; and the best epoch, chosen by the final-frame error on the CALIBRATION folds.
    The evaluation fold is never used for the choice, so the best model's error there is unbiased.
    Its conformal bound is not reported, because its calibration scores are no longer independent of it.
    """
    from models.predict import predict_human, predict_model
    from models.train import save_model, train_hr_model
    from conformal.scores import fde_mm
    from common.constants import T_IN

    p, t, ab = cfg["paths"], cfg["training"], cfg["ablation"]
    snaps, last = ab["scratch_epochs"], max(ab["scratch_epochs"])
    eps, meta = episodes_and_meta(cfg, fs)
    W = stack_windows(eps, range(len(eps)))
    jobs = [(s, r) for s in seeds for r in range(cfg["folds"]["n_folds"])][shard[0]::shard[1]]
    for s, r in jobs:
        if os.path.exists(pred_path(p["out_dir"], fs, "scratchbest", s, r)):
            continue
        o2 = get_o2_paths(cfg, fs, r, eps, meta, W)
        Wc = stack_windows(eps, episodes_in(meta, rot_split(cfg, r)[1]))
        idx, best, val = EpisodeIndex(Wc["ep"]), {"fde": np.inf}, []

        def full(model) -> dict:
            return predict_model(model, "interact", W, cfg["models"]["settings"], t["device"], t["predict_batch_size"], o2)  # noqa: B023

        def after_epoch(epoch: int, model) -> None:
            v = idx.epw(fde_mm(predict_human(model, Wc, "P", t["device"], t["predict_batch_size"]), Wc["A"][:, T_IN:]))  # noqa: B023
            val.append(v)  # noqa: B023
            if v < best["fde"]:  # noqa: B023
                best.update(fde=v, epoch=epoch, state={k: x.detach().cpu().clone() for k, x in model.state_dict().items()})  # noqa: B023
            if epoch % ab["checkpoint_every"] == 0 or epoch in snaps:
                save_model(model, model_path(p["out_dir"], fs, f"scratch{epoch}", s, r))  # noqa: B023
                Z = full(model)
                save_npz(pred_path(p["out_dir"], fs, f"scratch{epoch}", s, r),  # noqa: B023
                         Z if epoch in snaps else {k: Z[k] for k in ("ep", "start", "fde_P", "fde_O", "fde_O2")})

        model, log = train_hr_model("interact", eps, episodes_in(meta, rot_split(cfg, r)[0]), p["interact_root"], derive_seed(0, s, r),
                                    last, t["lr"], t["adam_default_lr"], t["batch_size"], t["device"], log_every=10,
                                    pretrained=False, on_epoch=after_epoch)
        log.update(calibration_fde_mm=val, best_epoch=best["epoch"], best_calibration_fde_mm=best["fde"])
        save_json(log, model_path(p["out_dir"], fs, "scratch", s, r).replace(".pt", "_log.json"))
        model.load_state_dict(best["state"])
        save_model(model, model_path(p["out_dir"], fs, "scratchbest", s, r))
        save_npz(pred_path(p["out_dir"], fs, "scratchbest", s, r), full(model))
        print("done", "seed", s, "rotation", r, "best epoch", best["epoch"], f"{best['fde']:.1f} mm", flush=True)


# ------------------------------------------------------------------ evaluation (CPU)

def oof_chat(rots) -> np.ndarray:
    x = np.empty(len(rots[0].ep))
    for rd in rots:
        x[rd.ev] = rd.chat[rd.ev]
    return x


def headline(rots, draws, files, cfg) -> dict:
    """Bound, error and warning metrics of one predictor with the headline configuration."""
    tasks, d, a = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], cfg["conformal"]["headline"]["alpha"]
    rd0, idx, cnow = rots[0], EpisodeIndex(rots[0].ep), files[0]["cnow"].astype(float)
    one = [np.ones(len(rd0.c))] * len(rots)
    Ls = per_task_bounds(rots, draws, [rd.chat - rd.c for rd in rots], one, a, "pertask", tasks)
    chat = oof_chat(rots)
    rk = ranking_metrics({"s": -chat}, rd0.c, cnow, rd0.ep, rd0.task, d, tasks)["all"]["s"]
    rc = recall_heldout_threshold([dict(value=rd.chat, c=rd.c, cnow=cnow, cal=rd.cal, ev=rd.ev) for rd in rots], d,
                                  cfg["warning"]["false_alarm_rate"])
    return dict(bound=average_over_draws([bound_metrics(L, rd0.c, idx, rd0.task, d, tasks) for L in Ls]),
                abs_chat_minus_c_cm=idx.epw(np.abs(chat - rd0.c) * 100), warning={**rk, **rc})


def eval_scratch(cfg, fs, s, meta) -> dict:
    """InteRACT with and without pre-training: same folds, seeds and window draws."""
    base, out = load_rotations(cfg, fs, "interact", s), {}
    bounds = [f"scratch{n}" for n in cfg["ablation"]["scratch_epochs"]]
    every, last = cfg["ablation"]["checkpoint_every"], max(cfg["ablation"]["scratch_epochs"])
    names = sorted({f"scratch{n}" for n in range(every, last + 1, every)} | set(bounds), key=lambda x: int(x[7:])) + ["scratchbest"]
    sets = {"pretrained": base, **{n: load_rotations(cfg, fs, n, s) for n in names}}
    if any(v is None for v in sets.values()):
        return {}
    for S in cfg["models"]["settings"]:
        fde = {}
        for name, files in sets.items():
            rots = rotation_data(base, f"d_{S}", None, meta["fold"], meta["task"], cfg["folds"])  # masks (same windows for all)
            draws = make_sub1_draws(rots[0].ep, [x.cal for x in rots], cfg["conformal"]["n_draws"], cfg["conformal"]["draw_seed"])
            x = np.empty(len(rots[0].ep))
            for rd, Z in zip(rots, files):
                x[rd.ev] = Z[f"fde_{S}"][rd.ev]
            idx = EpisodeIndex(rots[0].ep)
            fde[name] = idx.per_episode(x)[0]
            out[f"{S}|{name}"] = {"FDE_mm": float(fde[name].mean())}
            if name in ["pretrained"] + bounds:
                rots = rotation_data(files, f"d_{S}", None, meta["fold"], meta["task"], cfg["folds"])
                out[f"{S}|{name}"].update(headline(rots, draws, files, cfg))
            if name != "pretrained":
                out[f"{S}|{name}"]["FDE_vs_pretrained"] = paired_comparison(fde["pretrained"], fde[name])
    logs = [load_json(model_path(cfg["paths"]["out_dir"], fs, "scratch", s, r).replace(".pt", "_log.json")) for r in range(len(base))]
    out["best_epoch"] = {str(r): x["best_epoch"] for r, x in enumerate(logs)}
    out["calibration_fde_mm"] = np.mean([x["calibration_fde_mm"] for x in logs], 0)
    out["train_mpjpe_mm"] = np.mean([x["epoch_mpjpe_mm"] for x in logs], 0)
    return out


def known_goal_labels(eps, W, meta, cfg, fs: int, r: int, S: str) -> np.ndarray:
    """Cluster label per window from information available in setting S; centres from TRAINING episodes only.

    P: nearest reach target to the planned end position. O and O2: nearest target to the end of the O2 path.
    """
    o, tasks = cfg["online_goal"], cfg["data"]["tasks"]
    end = W["R"][:, -1, GRIPPER] if S == "P" else load_npz(o2_path_file(cfg, fs, r))["GT"][:, -1]
    tk, lab = meta["task"][W["ep"]], np.full(len(end), -1)
    for i, t in enumerate(tasks):
        C = fit_reach_targets(eps, episodes_in(meta, rot_split(cfg, r)[0]), t, tuple(o["k_range"]), o["kmeans_n_init"],
                              o["kmeans_seed"], o["speed_threshold"], o["min_run"])["centres"]
        m = tk == t
        lab[m] = 100 * i + np.linalg.norm(end[m][:, None] - C[None], axis=-1).argmin(1)
    return lab


def cluster_bounds(rots, labels: list[np.ndarray], alpha: float, n_draws: int, seed: int) -> tuple[list[np.ndarray], list[int]]:
    """Mondrian bound per cluster. One window is drawn per calibration episode AND cluster, so the scores
    of a cluster are exchangeable with a uniform window of that cluster in a new episode that visits it.
    q = +inf (never declared clear) when a cluster has fewer than 1/alpha - 1 calibration episodes."""
    rng = np.random.default_rng(seed)
    Ls, sizes = [np.full(len(rots[0].ep), np.nan) for _ in range(n_draws)], []
    for rd, lab in zip(rots, labels):
        s = rd.chat - rd.c
        for g in np.unique(lab[rd.ev]):
            cm, w = rd.cal & (lab == g), rd.ev & (lab == g)
            pos = [np.where(cm & (rd.ep == e))[0] for e in np.unique(rd.ep[cm])]
            sizes.append(len(pos))
            for L in Ls:
                L[w] = rd.chat[w] - conformal_quantile(np.array([s[rng.choice(q)] for q in pos]), alpha)
    return Ls, sizes


def eval_cluster(rots, draws, labels, report, cfg) -> dict:
    """Per-task versus per-cluster margins, reported per task and on run_extra.py's goal clusters."""
    tasks, d, a = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], cfg["conformal"]["headline"]["alpha"]
    rd0, idx = rots[0], EpisodeIndex(rots[0].ep)
    one = [np.ones(len(rd0.c))] * len(rots)
    Lt = per_task_bounds(rots, draws, [rd.chat - rd.c for rd in rots], one, a, "pertask", tasks)
    Lc, sizes = cluster_bounds(rots, labels, a, cfg["conformal"]["n_draws"], cfg["conformal"]["draw_seed"])
    out: dict = {"n_cal_eps_min": int(min(sizes)), "n_cal_eps_median": float(np.median(sizes)),
                 "share_no_finite_bound": float(np.mean(np.array(sizes) < 1 / a - 1))}
    for name, Ls in (("pertask", Lt), ("percluster", Lc)):
        out[name] = {"bound": average_over_draws([bound_metrics(L, rd0.c, idx, rd0.task, d, tasks) for L in Ls]), "cluster": {}}
        cov, dc = np.mean([rd0.c >= L for L in Ls], 0), np.mean([L > d for L in Ls], 0)
        for t in tasks:
            for k in np.unique(report[rd0.task == t]):
                m = (rd0.task == t) & (report == k)
                out[name]["cluster"][f"{t}|{k}"] = dict(cov=idx.epw(cov, m), dc=idx.epw(dc, m))
    return out


def eval_distance(rots, draws, files, cfg) -> dict:
    """Headline margins are independent of d; only the declaration and the encounter event change."""
    tasks, a = cfg["data"]["tasks"], float(cfg["conformal"]["headline"]["alpha"])
    cal = calibrate(rots, draws, ["A", "B"], ["sub1"], ["pertask"], [a], [], tasks)
    ep, c, tk = (np.concatenate([getattr(rd, k)[rd.ev] for rd in rots]) for k in ("ep", "c", "task"))
    idx, cnow = EpisodeIndex(ep), np.concatenate([files[0]["cnow"].astype(float)[rd.ev] for rd in rots])
    chat, out = np.concatenate([rd.chat[rd.ev] for rd in rots]), {}
    for d in cfg["ablation"]["d_sweep"]:
        row = {b: average_over_draws([bound_metrics(np.concatenate(L), c, idx, tk, d, tasks) for L in cal.L[(b, "sub1", "pertask", a)]])["all"]
               for b in ("A", "B")}
        row["encounter_rate"] = base_rates(c, cnow, idx, tk, d, tasks)["all"]
        for nm, v in (("chat", chat), ("cnow", cnow)):
            rk = ranking_metrics({"s": -v}, c, cnow, ep, tk, d, tasks)["all"]
            row["warning_" + nm] = {**rk.get("s", {}), "recall": recall_at_fa(v, c, cnow, tk, d, cfg["warning"]["false_alarm_rate"])["recall"],
                                    "n_pos": rk["pos"]}
        out[f"{round(d * 100)}cm"] = row
    return out


def eval_horizon(rots, draws, files, true_d: np.ndarray, cfg) -> dict:
    """Clearance, bounds and warning when only the first h future frames count. true_d: (N,T) true distances."""
    tasks, d, a = cfg["data"]["tasks"], cfg["conformal"]["d_clear"], float(cfg["conformal"]["headline"]["alpha"])
    cnow, out = files[0]["cnow"].astype(float), {}
    for h in cfg["ablation"]["horizons"]:
        c = true_d[:, :h].min(1)
        cut = [RotationData(rd.rotation, rd.ep, rd.task, c, rd.d[:, :h], rd.train, rd.cal, rd.ev, rd.e[:, :h]) for rd in rots]
        cal = calibrate(cut, draws, ["A", "B"], ["sub1"], ["pertask"], [a], [], tasks)
        ep, ce, tk = (np.concatenate([getattr(rd, k)[rd.ev] for rd in cut]) for k in ("ep", "c", "task"))
        idx, chat = EpisodeIndex(ep), np.concatenate([rd.chat[rd.ev] for rd in cut])
        now = np.concatenate([cnow[rd.ev] for rd in cut])
        row = {b: average_over_draws([bound_metrics(np.concatenate(L), ce, idx, tk, d, tasks) for L in cal.L[(b, "sub1", "pertask", a)]])
               for b in ("A", "B")}
        row["q_cm"] = {t: float(np.mean([x["q"] for x in cal.q[("A", "sub1", "pertask", a)] if x["group"] == t])) * 100 for t in tasks}
        row["abs_chat_minus_c_cm"] = idx.epw(np.abs(chat - ce) * 100)
        row["encounter_rate"] = idx.epw((ce < d).astype(float))
        for nm, v in (("chat", chat), ("cnow", now)):
            rk = ranking_metrics({"s": -v}, ce, now, ep, tk, d, tasks)["all"]
            row["warning_" + nm] = {**rk.get("s", {}), "n_pos": rk["pos"],
                                    "recall": recall_at_fa(v, ce, now, tk, d, cfg["warning"]["false_alarm_rate"])["recall"]}
        out[f"{h}frames"] = row
    return out


def eval_ncal(rots, cfg) -> dict:
    """Coverage, declared clear and stability of the margin with n calibration episodes per task.

    Each repeat draws n of the rotation's calibration episodes of the task and one window from each.
    q_sd_cm is the standard deviation of the margin over repeats, averaged over rotations.
    expected is the theoretical coverage ceil((n+1)(1-alpha))/(n+1) for distinct scores.
    """
    ab, tasks = cfg["ablation"], cfg["data"]["tasks"]
    d, a = cfg["conformal"]["d_clear"], cfg["conformal"]["headline"]["alpha"]
    rng, idx, out = np.random.default_rng(ab["n_cal_seed"]), EpisodeIndex(rots[0].ep), {}
    c = rots[0].c
    for t in tasks:
        T = rots[0].task == t
        pools = [[np.where(rd.ep == e)[0] for e in np.unique(rd.ep[rd.cal & T])] for rd in rots]
        for n in ab["n_cal"] + ["all"]:
            if n != "all" and n > min(map(len, pools)):
                continue
            cov, dc, qs = [], [], []
            for _ in range(ab["n_cal_repeats"]):
                L, q_row = np.full(len(c), np.nan), []
                for rd, pool in zip(rots, pools):
                    pick = pool if n == "all" else [pool[i] for i in rng.choice(len(pool), n, replace=False)]
                    w = np.array([rng.choice(x) for x in pick])
                    q = conformal_quantile(rd.chat[w] - c[w], a)
                    m = rd.ev & T
                    L[m] = rd.chat[m] - q
                    q_row.append(q)
                cov.append(idx.epw((c >= L).astype(float), T)); dc.append(idx.epw((L > d).astype(float), T)); qs.append(q_row)
            qs, size = np.array(qs), (float(np.mean([len(p) for p in pools])) if n == "all" else float(n))
            inf = bool(np.isinf(qs).any())
            exp = np.mean([min(1.0, np.ceil((k + 1) * (1 - a)) / (k + 1)) for k in ([len(p) for p in pools] if n == "all" else [n])])
            out[f"{t}|{n}"] = dict(n=size, cov=float(np.mean(cov)), dc=float(np.mean(dc)), expected=float(exp), no_finite_bound=float(np.isinf(qs).mean()),
                                   q_cm=None if inf else float(qs.mean() * 100), q_sd_cm=None if inf else float(qs.std(0, ddof=1).mean() * 100))
    return out


def step_evaluate(cfg: dict, fs: int, seeds: list[int]) -> None:
    cc, rd = cfg["conformal"], os.path.join(cfg["paths"]["results_dir"], f"fs{fs}")
    eps, meta = episodes_and_meta(cfg, fs)
    W = stack_windows(eps, range(len(eps)))
    report, _ = goal_clusters(eps, W, cfg)
    labels = {S: [known_goal_labels(eps, W, meta, cfg, fs, r, S) for r in range(cfg["folds"]["n_folds"])] for S in ("P", "O")}
    labels["O2"] = labels["O"]
    true_d = dist_over_joints(W["R"][:, T_IN:, GRIPPER], W["A"][:, T_IN:]).astype(float)
    for s in seeds:
        files = load_rotations(cfg, fs, "interact", s)
        if files is None:
            print("missing predictions: run scripts/run_extra.py first, seed", s)
            continue
        clus, dist, hori, ncal = {}, {}, {}, {}
        for S in cfg["models"]["settings"]:
            rots = rotation_data(files, f"d_{S}", f"e_{S}", meta["fold"], meta["task"], cfg["folds"])
            draws = make_sub1_draws(rots[0].ep, [x.cal for x in rots], cc["n_draws"], cc["draw_seed"])
            clus[S] = eval_cluster(rots, draws, labels[S], report, cfg)
            dist[S] = eval_distance(rots, draws, files, cfg)
            hori[S] = eval_horizon(rots, draws, files, true_d, cfg)
            ncal[S] = eval_ncal(rots, cfg)
        save_json(clus, os.path.join(rd, f"ablation_cluster_seed{s}.json"))
        save_json(dist, os.path.join(rd, f"ablation_distance_seed{s}.json"))
        save_json(hori, os.path.join(rd, f"ablation_horizon_seed{s}.json"))
        save_json(ncal, os.path.join(rd, f"ablation_ncal_seed{s}.json"))
        scratch = eval_scratch(cfg, fs, s, meta)
        if scratch:
            save_json(scratch, os.path.join(rd, f"ablation_scratch_seed{s}.json"))
        print("evaluated seed", s, "scratch" if scratch else "(no scratch predictions)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", nargs="+", default=["train", "evaluate"], choices=["train", "evaluate"])
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fold-seed", type=int, default=12345)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th training job, starting at i")
    for k in ("interact_root", "data_dir", "out_dir", "results_dir"):
        ap.add_argument("--" + k.replace("_", "-"), default=None, help=f"overrides paths.{k}")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for k in ("interact_root", "data_dir", "out_dir", "results_dir"):
        if getattr(a, k):
            cfg["paths"][k] = getattr(a, k)
    if "train" in a.steps:
        i, n = map(int, a.shard.split("/"))
        step_train(cfg, a.fold_seed, a.train_seeds, (i, n))
    if "evaluate" in a.steps:
        step_evaluate(cfg, a.fold_seed, a.train_seeds)


if __name__ == "__main__":
    main()
