"""One command for the whole pipeline.

    python scripts/run_all.py --train-seeds 0 1 2 --fold-seeds 12345
    python scripts/run_all.py --steps evaluate summary        # CPU only, from saved predictions

Steps (default: all, in this order):
  setup     clone InteRACT @ 8cd1c27, install, set base_dev_dir           (models/setup_interact.py)
  extract   range-request extraction of HR data.json / metadata.json       (data/extract.py)
  train     per fold seed, training seed, model, rotation: train + predict (models/train.py, predict.py)
            also: constant velocity, O2 gripper paths, K=5 heads, strict-LPO models
  evaluate  calibration + metrics + early warning + LPO -> results/fs<f>/<model>_<setting>_seed<s>.json
  summary   mean +- std over training seeds -> results/summary.json
Existing prediction files are reused (delete them to recompute).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.config import derive_seed, load_config  # noqa: E402
from common.io import (load_json, load_npz, lpo_pred_path, model_path, pred_path, result_path, save_json,  # noqa: E402
                       save_npz)
from conformal.lpo import strict_lpo  # noqa: E402
from conformal.metrics import EpisodeIndex, paired_comparison  # noqa: E402
from data.episodes import episode_arrays, load_or_cache, stack_windows  # noqa: E402
from data.folds import assign_folds, rotation_folds  # noqa: E402
from scripts.evaluate import evaluate_k5, evaluate_single, oof  # noqa: E402
from warning.early_warning import detect_onsets  # noqa: E402

ALL_STEPS = ["setup", "extract", "train", "evaluate", "summary"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def episodes_and_meta(cfg: dict, fold_seed: int) -> tuple[list[dict], dict]:
    p = cfg["paths"]
    eps = load_or_cache(p["data_dir"], os.path.join(p["out_dir"], "episodes.pkl"), cfg["data"]["tasks"])
    lab = episode_arrays(eps, cfg["bootstrap"]["participant_by_task"])
    fold = assign_folds(lab["task"], fold_seed, cfg["folds"]["n_folds"], cfg["data"]["tasks"])
    return eps, dict(task=lab["task"], user=lab["user"], fold=fold)


def rot_split(cfg: dict, r: int) -> tuple[list[int], list[int], list[int]]:
    f = cfg["folds"]
    return rotation_folds(r, f["n_folds"], f["n_train_folds"], f["n_cal_folds"])


def episodes_in(meta: dict, folds: list[int], exclude_user: str | None = None) -> list[int]:
    return [i for i in range(len(meta["fold"])) if meta["fold"][i] in folds
            and (exclude_user is None or meta["user"][i] != exclude_user)]


# --------------------------------------------------------------------------------------
# training + prediction (GPU, Colab)
# --------------------------------------------------------------------------------------

def o2_path_file(cfg: dict, fs: int, r: int) -> str:
    return os.path.join(cfg["paths"]["out_dir"], "preds", f"fs{fs}", f"o2paths_rot{r}.npz")


def get_o2_paths(cfg: dict, fs: int, r: int, eps, meta, W) -> np.ndarray:
    """O2 gripper paths for rotation r (clusters on its training episodes); cached, seed independent."""
    from models.predict import o2_paths_for_rotation

    fn = o2_path_file(cfg, fs, r)
    if os.path.exists(fn):
        return load_npz(fn)["GT"]
    GT, info = o2_paths_for_rotation(eps, W, episodes_in(meta, rot_split(cfg, r)[0]), cfg["online_goal"], cfg["data"]["tasks"])
    save_npz(fn, {"GT": GT})
    save_json(info, fn.replace(".npz", "_clusters.json"))
    return GT


def step_train(cfg: dict, fold_seeds: list[int], train_seeds: list[int]) -> None:
    from models.predict import predict_cv, predict_model
    from models.train import load_trained, save_model, train_hr_model

    p, t, mc = cfg["paths"], cfg["training"], cfg["models"]
    settings = mc["settings"]
    for fs in fold_seeds:
        eps, meta = episodes_and_meta(cfg, fs)
        W = stack_windows(eps, range(len(eps)))  # all windows of all episodes (fixed global order)
        n_rot = cfg["folds"]["n_folds"]
        o2 = {r: (get_o2_paths(cfg, fs, r, eps, meta, W) if "O2" in settings else None) for r in range(n_rot)}
        if mc["run_cv"]:
            for r in range(n_rot):
                fn = pred_path(p["out_dir"], fs, "cv", 0, r)
                if not os.path.exists(fn):
                    save_npz(fn, predict_cv(W, settings, o2[r]))
        for s in train_seeds:
            for kind in mc["learned"]:
                for r in range(n_rot):
                    fn = pred_path(p["out_dir"], fs, kind, s, r)
                    if os.path.exists(fn):
                        continue
                    ck = model_path(p["out_dir"], fs, kind, s, r)
                    if os.path.exists(ck):  # reuse a saved model, e.g. from trained_models/
                        model = load_trained(kind, ck, p["interact_root"], t["device"])
                    else:
                        model, log = train_hr_model(kind, eps, episodes_in(meta, rot_split(cfg, r)[0]),
                                                    p["interact_root"], derive_seed(0, s, r), t["epochs"], t["lr"],
                                                    t["adam_default_lr"], t["batch_size"], t["device"])
                        save_model(model, ck)
                        save_json(log, ck.replace(".pt", "_log.json"))
                    save_npz(fn, predict_model(model, kind, W, settings, t["device"], t["predict_batch_size"], o2[r]))
            if mc["run_k5"]:
                step_train_k5(cfg, fs, s, eps, meta, W)
            if mc["run_lpo_strict"]:
                for task in cfg["lpo"]["strict_tasks"]:
                    for U in sorted(set(meta["user"][meta["task"] == task]), key=lambda u: int(u) if u.isdigit() else 999):
                        fn = lpo_pred_path(p["out_dir"], fs, "interact", s, task, U)
                        if os.path.exists(fn):
                            continue
                        r0 = cfg["lpo"]["strict_rotation"]
                        # user U removed from training in EVERY task (user IDs are dataset-wide)
                        tr = episodes_in(meta, rot_split(cfg, r0)[0], exclude_user=U)
                        model, log = train_hr_model("interact", eps, tr, p["interact_root"], derive_seed(0, s, r0),
                                                    t["epochs"], t["lr"], t["adam_default_lr"], t["batch_size"], t["device"])
                        save_npz(fn, predict_model(model, "interact", W, ["P", "O"], t["device"], t["predict_batch_size"], None))


def step_train_k5(cfg: dict, fs: int, s: int, eps, meta, W) -> None:
    from models.train import load_trained
    from multihyp.wta import predict_k5, train_k5

    p, t, m = cfg["paths"], cfg["training"], cfg["multihyp"]
    for r in range(cfg["folds"]["n_folds"]):
        fn = pred_path(p["out_dir"], fs, "interact_k5", s, r)
        if os.path.exists(fn):
            continue
        ck = model_path(p["out_dir"], fs, "interact", s, r)
        k5, log = train_k5(lambda: load_trained("interact", ck, p["interact_root"], t["device"]), eps,
                           episodes_in(meta, rot_split(cfg, r)[0]), derive_seed(m["seed_base"], s, r), m,
                           t["batch_size"], t["device"])
        save_json(log, fn.replace(".npz", "_log.json"))
        save_npz(fn, predict_k5(k5, W, m["settings"], t["predict_batch_size"]))


# --------------------------------------------------------------------------------------
# evaluation (CPU)
# --------------------------------------------------------------------------------------

def load_rotations(cfg: dict, fs: int, model: str, s: int) -> list[dict] | None:
    fns = [pred_path(cfg["paths"]["out_dir"], fs, model, s, r) for r in range(cfg["folds"]["n_folds"])]
    if not all(os.path.exists(f) for f in fns):
        return None
    return [load_npz(f) for f in fns]


def step_evaluate(cfg: dict, fold_seeds: list[int], train_seeds: list[int]) -> None:
    rd = cfg["paths"]["results_dir"]
    mc = cfg["models"]
    for fs in fold_seeds:
        eps, meta = episodes_and_meta(cfg, fs)
        onsets = detect_onsets(eps, cfg["conformal"]["d_clear"])
        models = list(mc["learned"]) + (["cv"] if mc["run_cv"] else [])
        for model in models:
            for s in ([0] if model == "cv" else train_seeds):  # CV has no training seed
                files = load_rotations(cfg, fs, model, s)
                if files is None:
                    print("missing predictions", model, s, "fs", fs)
                    continue
                for S in mc["settings"]:
                    if f"d_{S}" not in files[0]:
                        continue
                    res = evaluate_single(files, S, meta, onsets, cfg)
                    res.update(model=model, train_seed=s, fold_seed=fs)
                    save_json(res, result_path(rd, fs, model, S, s))
                    print("saved", result_path(rd, fs, model, S, s), flush=True)
        for s in train_seeds:
            k5, single = load_rotations(cfg, fs, "interact_k5", s), load_rotations(cfg, fs, "interact", s)
            if mc["run_k5"] and k5 is not None and single is not None:
                for S in cfg["multihyp"]["settings"]:
                    res = evaluate_k5(k5, single, S, meta, cfg)
                    res.update(model="interact_k5", train_seed=s, fold_seed=fs)
                    save_json(res, result_path(rd, fs, "interact_k5", S, s))
            paired = step_paired(cfg, fs, s, meta)
            if paired:
                save_json(paired, os.path.join(rd, f"fs{fs}", f"paired_seed{s}.json"))
            lpo = step_strict_lpo(cfg, fs, s, meta)
            if lpo:
                save_json(lpo, os.path.join(rd, f"fs{fs}", f"lpo_strict_seed{s}.json"))


def step_paired(cfg: dict, fs: int, s: int, meta: dict) -> dict:
    """Paired per-episode comparison of the learned models (FDE, |^c - c|), Wilcoxon."""
    out: dict = {}
    names = [m for m in cfg["models"]["learned"] if load_rotations(cfg, fs, m, s) is not None]
    for S in cfg["models"]["settings"]:
        per: dict = {}
        for m in names:
            files = load_rotations(cfg, fs, m, s)
            if f"d_{S}" not in files[0]:
                continue
            O = oof(files, {"chat": [Z[f"d_{S}"].min(1).astype(float) for Z in files],
                            "fde": [Z[f"fde_{S}"].astype(float) for Z in files]}, meta["fold"], cfg["folds"])
            idx = EpisodeIndex(O["ep"])
            per[m] = {"FDE_mm": idx.per_episode(O["fde"])[0], "abs_chat_minus_c_cm": idx.per_episode(np.abs(O["chat"] - O["c"]) * 100)[0]}
        ms = list(per)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                for met in ["FDE_mm", "abs_chat_minus_c_cm"]:
                    out[f"{S}|{met}|{ms[i]} vs {ms[j]}"] = paired_comparison(per[ms[i]][met], per[ms[j]][met])
    return out


def step_strict_lpo(cfg: dict, fs: int, s: int, meta: dict) -> dict:
    """Strict LPO analysis for InteRACT (P, O) and constant velocity."""
    p, l, c = cfg["paths"], cfg["lpo"], cfg["conformal"]
    out: dict = {}
    train_folds = rot_split(cfg, l["strict_rotation"])[0]
    cv = load_rotations(cfg, fs, "cv", 0)
    for task in l["strict_tasks"]:
        users = sorted(set(meta["user"][meta["task"] == task]), key=lambda u: int(u) if u.isdigit() else 999)
        files = {U: load_npz(fn) for U in users if os.path.exists(fn := lpo_pred_path(p["out_dir"], fs, "interact", s, task, U))}
        if len(files) != len(users):
            continue
        for S in ["P", "O"]:
            out[f"{task}|interact|{S}"] = strict_lpo(files, f"d_{S}", meta["task"], meta["user"], meta["fold"], task,
                                                     train_folds, c["alphas"], l["methods"], c["n_draws"], l["strict_seed"],
                                                     c["d_clear"])
            if cv is not None:  # CV needs no retraining; its rotation-0 file holds all windows
                out[f"{task}|cv|{S}"] = strict_lpo({U: cv[0] for U in users}, f"d_{S}", meta["task"], meta["user"],
                                                   meta["fold"], task, train_folds, c["alphas"], l["methods"], c["n_draws"],
                                                   l["strict_seed"], c["d_clear"])
    return out


# --------------------------------------------------------------------------------------
# summary over training seeds
# --------------------------------------------------------------------------------------

SKIP_KEYS = {"curves", "leads_s", "q_by_rotation", "per_user", "radii_cm"}


def flatten(d, prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a nested dict -> {'a/b/c': value}. Lists are indexed; None and strings skipped."""
    out: dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in SKIP_KEYS:
                continue
            out.update(flatten(v, f"{prefix}{k}/"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}{i}/"))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix[:-1]] = float(d)
    return out


def step_summary(cfg: dict, fold_seeds: list[int]) -> dict:
    """mean, std (ddof=1 if >1 seed, else 0) and n over training seeds for every numeric result."""
    rd = cfg["paths"]["results_dir"]
    groups: dict = defaultdict(list)
    for fs in fold_seeds:
        d = os.path.join(rd, f"fs{fs}")
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json") or "_seed" not in fn:
                continue
            stem = fn[:-5].rsplit("_seed", 1)[0]  # e.g. 'interact_P', 'paired', 'lpo_strict'
            groups[(fs, stem)].append(flatten(load_json(os.path.join(d, fn))))
    summary: dict = {}
    for (fs, stem), runs in groups.items():
        keys = set.intersection(*[set(r) for r in runs])
        ent = {}
        for k in sorted(keys):
            v = np.array([r[k] for r in runs])
            fin = v[np.isfinite(v)]
            ent[k] = dict(mean=float(fin.mean()) if len(fin) else float(v[0]),
                          std=float(fin.std(ddof=1)) if len(fin) > 1 else 0.0, n=int(len(v)), n_finite=int(len(fin)))
            if k.endswith("p_wilcoxon"):  # p-values must not be averaged; keep one per seed
                ent[k]["values"] = v.tolist()
        summary[f"fs{fs}/{stem}"] = ent
    save_json(summary, os.path.join(rd, "summary.json"))
    print("summary groups", len(summary))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--fold-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--steps", nargs="+", default=ALL_STEPS, choices=ALL_STEPS)
    ap.add_argument("--models", nargs="+", default=None, help="subset of learned models (interact marginal align)")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    train_seeds = a.train_seeds if a.train_seeds is not None else cfg["training"]["train_seeds"]
    fold_seeds = a.fold_seeds if a.fold_seeds is not None else cfg["folds"]["fold_seeds"]
    if a.models:
        cfg["models"]["learned"] = a.models
    if a.epochs:
        cfg["training"]["epochs"] = a.epochs
    p = cfg["paths"]
    if "setup" in a.steps:
        from models.setup_interact import check, clone, install, set_base_dev_dir
        clone(p["interact_root"]); install(p["interact_root"]); set_base_dev_dir(p["interact_root"]); check(p["interact_root"])
    if "extract" in a.steps:
        from data.extract import extract
        extract(p["data_dir"], cfg["data"]["tasks"], cfg["data"]["extract_threads"], cfg["data"]["extract_retries"])
    if "train" in a.steps:
        step_train(cfg, fold_seeds, train_seeds)
    if "evaluate" in a.steps:
        step_evaluate(cfg, fold_seeds, train_seeds)
    if "summary" in a.steps:
        step_summary(cfg, fold_seeds)


if __name__ == "__main__":
    main()
