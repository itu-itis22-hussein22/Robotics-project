"""Glue: from the 5 rotation prediction files of one predictor to one result dict.

This is the pilots' calib.py (+ the per-predictor parts of extra.py and k5an.py) for ONE
(predictor, setting). Everything that is random uses a seed from the config, and the sub1
draws depend only on the window layout, so every predictor gets the same draws.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from conformal.bootstrap import episode_bootstrap, participant_bootstrap  # noqa: E402
from conformal.calibrate import RotationData, calibrate, make_sub1_draws, summarise_q  # noqa: E402
from conformal.lpo import cheap_lpo, lpo_average  # noqa: E402
from conformal.metrics import EpisodeIndex, average_over_draws, base_rates, bound_metrics  # noqa: E402
from data.folds import rotation_masks  # noqa: E402
from multihyp.hypotheses import k5_variants  # noqa: E402
from warning.early_warning import (lead_time_summary, pr_curve_points, ranking_metrics, recall_at_fa,  # noqa: E402
                                   recall_heldout_threshold, window_lookup)


def key_str(key: tuple) -> str:
    """('A','sub1','pertask',0.1) -> 'A|sub1|pertask|0.1' (pilot keys without the predictor prefix)."""
    return "|".join(map(str, key))


def rotation_data(files: list[dict], d_key: str, e_key: str | None, ep_fold: np.ndarray, ep_task: np.ndarray,
                  fcfg: dict, chat_override: list[np.ndarray] | None = None) -> list[RotationData]:
    """Build RotationData for every rotation. chat_override (per rotation (N,)) replaces d (K5 variants)."""
    rots = []
    for r, Z in enumerate(files):
        ep = Z["ep"]
        tr, ca, ev = rotation_masks(ep_fold[ep], r, fcfg["n_folds"], fcfg["n_train_folds"], fcfg["n_cal_folds"])
        d = chat_override[r][:, None] if chat_override is not None else Z[d_key].astype(float)
        e = Z[e_key].astype(float) if e_key else None
        rots.append(RotationData(r, ep, ep_task[ep], Z["c"].astype(float), d, tr, ca, ev, e))
    return rots


def oof(files: list[dict], arrays: dict[str, list[np.ndarray]] | None, ep_fold: np.ndarray, fcfg: dict) -> dict:
    """Out-of-fold arrays in global window order: every window from the rotation that evaluates it."""
    ep = files[0]["ep"]
    out = {"ep": ep, "start": files[0]["start"], "c": files[0]["c"].astype(float), "cnow": files[0]["cnow"].astype(float)}
    for name, per_rot in (arrays or {}).items():
        x = np.zeros_like(per_rot[0], dtype=float)
        for r, v in enumerate(per_rot):
            _, _, ev = rotation_masks(ep_fold[ep], r, fcfg["n_folds"], fcfg["n_train_folds"], fcfg["n_cal_folds"])
            x[ev] = v[ev]
        out[name] = x
    return out


def bound_table(rots: list[RotationData], cal_res, d: float, tasks: list[str]) -> tuple[dict, dict]:
    """Episode-weighted metrics for every calibration key, averaged over sub1 draws; plus eval arrays."""
    ev_ep = np.concatenate([rd.ep[rd.ev] for rd in rots])  # rotation order (as calib.py)
    ev_c = np.concatenate([rd.c[rd.ev] for rd in rots])
    ev_task = np.concatenate([rd.task[rd.ev] for rd in rots])
    idx = EpisodeIndex(ev_ep)
    table = {}
    for key, per_draw in cal_res.L.items():
        Ls = [np.concatenate(dr) for dr in per_draw]
        table[key_str(key)] = dict(metrics=average_over_draws([bound_metrics(L, ev_c, idx, ev_task, d, tasks) for L in Ls]),
                                   q=summarise_q(cal_res.q[key], key[0], ["all"] + tasks), n_draws=len(Ls))
    return table, dict(ep=ev_ep, c=ev_c, task=ev_task, idx=idx)


def headline_bootstrap(cal_res, key: tuple, ev: dict, ep_user: np.ndarray, d: float, bcfg: dict) -> dict:
    """Episode and participant bootstrap CIs of coverage and declared clear for the headline configuration."""
    Ls = [np.concatenate(dr) for dr in cal_res.L[key]]
    idx = ev["idx"]
    per_ep = {"cov": np.mean([idx.per_episode((ev["c"] >= L).astype(float))[0] for L in Ls], 0),
              "dc": np.mean([idx.per_episode((L > d).astype(float))[0] for L in Ls], 0)}
    rng = np.random.default_rng(bcfg["seed"])  # one generator: episode bootstrap first, then participants
    out = {"key": key_str(key), "boot_ep": episode_bootstrap(per_ep, bcfg["n_boot"], rng)}
    out["boot_participant"] = participant_bootstrap(per_ep, ep_user[idx.uep], bcfg["n_boot"], rng)
    return out


def evaluate_single(files: list[dict], setting: str, meta: dict, onsets: list, cfg: dict) -> dict:
    """All metrics for one (single-hypothesis predictor, setting)."""
    ccfg, fcfg, wcfg = cfg["conformal"], cfg["folds"], cfg["warning"]
    tasks, d = list(cfg["data"]["tasks"]), ccfg["d_clear"]
    ep_fold, ep_task, ep_user = meta["fold"], meta["task"], meta["user"]
    rots = rotation_data(files, f"d_{setting}", f"e_{setting}", ep_fold, ep_task, fcfg)
    draws = make_sub1_draws(rots[0].ep, [rd.cal for rd in rots], ccfg["n_draws"], ccfg["draw_seed"])
    cal_res = calibrate(rots, draws, ccfg["bounds"], ccfg["methods"], ccfg["scopes"], ccfg["alphas"],
                        ccfg.get("alpha_sweep", []), tasks)
    table, ev = bound_table(rots, cal_res, d, tasks)
    res: dict = {"setting": setting, "n_eval_windows": int(len(ev["ep"])), "n_eval_eps": int(len(ev["idx"].uep)),
                 "eval_eps_per_task": {t: int(len(np.unique(ev["ep"][ev["task"] == t]))) for t in tasks},
                 "table": table}
    h = ccfg["headline"]
    hkey = (h["bound"], h["method"], h["scope"], float(h["alpha"]))
    res["headline"] = headline_bootstrap(cal_res, hkey, ev, ep_user, d, cfg["bootstrap"])
    # per (rotation, task) mean finite q of the headline config (for the example-trajectory figure)
    res["headline"]["q_by_rotation"] = {
        f"{r}|{g}": (float(np.mean(fin)) if (fin := [x["q"] for x in cal_res.q[hkey] if x["rotation"] == r and x["group"] == g
                                                     and np.isfinite(x["q"])]) else None)
        for r in range(len(rots)) for g in (tasks if h["scope"] == "pertask" else ["all"])}

    # ---- early warning ranking on evaluation windows (rotation order), FDE, base rates ----
    ev_chat = np.concatenate([rd.chat[rd.ev] for rd in rots])
    ev_cnow = np.concatenate([Z["cnow"].astype(float)[rd.ev] for Z, rd in zip(files, rots)])
    ev_fde = np.concatenate([Z[f"fde_{setting}"].astype(float)[rd.ev] for Z, rd in zip(files, rots)])
    res["EW"] = ranking_metrics({"model": -ev_chat, "cnow": -ev_cnow}, ev["c"], ev_cnow, ev["ep"], ev["task"], d, tasks)
    idx = ev["idx"]
    res["FDE_mm"] = {"all": idx.epw(ev_fde), **{t: idx.epw(ev_fde, ev["task"] == t) for t in tasks if (ev["task"] == t).any()}}
    res["base_rate"] = base_rates(ev["c"], ev_cnow, idx, ev["task"], d, tasks)
    res["abs_chat_minus_c_cm"] = idx.epw(np.abs(ev_chat - ev["c"]) * 100)

    # ---- out-of-fold arrays: recall at 10% FA, lead time, LPO (cheap) ----
    O = oof(files, {"chat": [rd.chat for rd in rots]}, ep_fold, fcfg)
    tk = ep_task[O["ep"]]
    fa = wcfg["false_alarm_rate"]
    res["recall_at_fa"], res["lead_time"], res["curves"] = {}, {}, {}
    lookup = window_lookup(O["ep"], O["start"])
    for nm, val in [("model", O["chat"]), ("cnow", O["cnow"])]:
        rc = recall_at_fa(val, O["c"], O["cnow"], tk, d, fa)
        per_rot = [dict(value=(rd.chat if nm == "model" else Z["cnow"].astype(float)), c=rd.c,
                        cnow=Z["cnow"].astype(float), cal=rd.cal, ev=rd.ev) for Z, rd in zip(files, rots)]
        rc.update(recall_heldout_threshold(per_rot, d, fa))
        res["recall_at_fa"][nm] = rc
        res["lead_time"][nm] = lead_time_summary(onsets, lookup, val < rc["tau_m"], ep_task,
                                                 wcfg["max_lead_frames"], tasks)
        res["curves"]["pr_" + nm] = pr_curve_points(-val, O["c"], O["cnow"], d, wcfg["pr_curve_points"])
    lcfg = cfg["lpo"]
    per_user = cheap_lpo(O["chat"], O["c"], O["ep"], ep_task, ep_user, tasks, ccfg["alphas"], lcfg["methods"],
                         ccfg["n_draws"], lcfg["cheap_seed"], d)
    res["lpo_cheap"] = {"per_user": per_user,
                        "average": {f"{a}|{m}": lpo_average(per_user, a, m) for a in ccfg["alphas"] for m in lcfg["methods"]}}
    return res


def evaluate_k5(k5_files: list[dict], single_files: list[dict], setting: str, meta: dict, cfg: dict) -> dict:
    """K=5 analysis (pilot k5an.py): bound A, sub1, per task, for min_k / top-scored / c_beta and the single model."""
    ccfg, fcfg = cfg["conformal"], cfg["folds"]
    tasks, d = list(cfg["data"]["tasks"]), ccfg["d_clear"]
    variants_per_rot, sizes_per_rot = [], []
    for Z in k5_files:
        ch, sz = k5_variants(Z[f"chatk_{setting}"].astype(float), Z[f"prob_{setting}"].astype(float), cfg["multihyp"]["betas"])
        variants_per_rot.append(ch)
        sizes_per_rot.append(sz)
    names = ["single"] + list(variants_per_rot[0])
    res: dict = {"setting": setting, "bound": {}, "fde": {}, "set_size": {}, "EW": {}}
    for name in names:
        chats = [Z[f"d_{setting}"].min(1).astype(float) for Z in single_files] if name == "single" \
            else [v[name] for v in variants_per_rot]
        rots = rotation_data(single_files, "", None, meta["fold"], meta["task"], fcfg, chat_override=chats)
        draws = make_sub1_draws(rots[0].ep, [rd.cal for rd in rots], ccfg["n_draws"], ccfg["draw_seed"])
        cal_res = calibrate(rots, draws, ["A"], ["sub1"], ["pertask"], ccfg["alphas"], [], tasks)
        table, ev = bound_table(rots, cal_res, d, tasks)
        res["bound"][name] = table
        ev_chat = np.concatenate([rd.chat[rd.ev] for rd in rots])
        ev_cnow = np.concatenate([Z["cnow"].astype(float)[rd.ev] for Z, rd in zip(single_files, rots)])
        res["EW"][name] = ranking_metrics({"model": -ev_chat}, ev["c"], ev_cnow, ev["ep"], ev["task"], d, tasks)["all"]
    # FDE: single, minFDE@K, top-scored, head 0 (episode-weighted over evaluation episodes)
    parts: dict[str, list] = {"ep": [], "single": [], "minFDE@K": [], "top_scored": [], "head0": []}
    for r, (Z, S1) in enumerate(zip(k5_files, single_files)):
        ep = S1["ep"]
        _, _, ev = rotation_masks(meta["fold"][ep], r, fcfg["n_folds"], fcfg["n_train_folds"], fcfg["n_cal_folds"])
        fk, pr = Z[f"fdek_{setting}"].astype(float), Z[f"prob_{setting}"].astype(float)
        parts["ep"].append(ep[ev]); parts["single"].append(S1[f"fde_{setting}"].astype(float)[ev])
        parts["minFDE@K"].append(fk.min(1)[ev]); parts["top_scored"].append(fk[np.arange(len(fk)), pr.argmax(1)][ev])
        parts["head0"].append(fk[:, 0][ev])
        for b, nk in sizes_per_rot[r].items():
            res["set_size"].setdefault(b, []).append(nk[ev])
    idx = EpisodeIndex(np.concatenate(parts["ep"]))
    res["fde"] = {k: idx.epw(np.concatenate(v)) for k, v in parts.items() if k != "ep"}
    res["set_size"] = {k: float(np.concatenate(v).mean()) for k, v in res["set_size"].items()}
    return res
