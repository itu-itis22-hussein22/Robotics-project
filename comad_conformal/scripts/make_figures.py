"""Figures (matplotlib, PNG) from the per-seed result JSONs and the prediction files.

    python scripts/make_figures.py [--fold-seed 12345] [--seed 0] [--out results/figures]

1 coverage_per_task.png         coverage per task per method (headline alpha, bound A, per task), per predictor
2 declared_clear_vs_alpha.png   declared clear vs alpha (bound A, sub1; per task and global), one panel per setting
3 zone_radius_vs_horizon.png    zone radius sigma_t * q_B vs horizon, with the constant bound-A margin q
4 early_warning_pr.png          precision-recall curves on windows with c_now > d, one panel per setting
5 lead_time_hist.png            lead-time histogram (model vs current distance)
6 example_trajectory.png        one evaluation episode: c, c_hat and the bound L = c_hat - q over time
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import load_config  # noqa: E402
from common.constants import T_IN  # noqa: E402
from common.io import load_json, load_npz, pred_path, result_path  # noqa: E402
from data.episodes import episode_arrays, load_or_cache  # noqa: E402
from data.folds import assign_folds, rotation_masks  # noqa: E402

# Categorical palette in fixed order (one colour per predictor, never cycled); light mode.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
NAMES = {"interact": "InteRACT", "marginal": "Marginal", "align": "Align", "cv": "CV"}
SETTING_ORDER = ["P", "O", "O2"]

plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "lines.linewidth": 2, "legend.frameon": False})


def load_results(cfg: dict, fs: int, seed: int) -> dict:
    """{(model, setting): result dict} for one training seed (CV uses seed 0)."""
    out = {}
    for m in NAMES:
        for S in cfg["models"]["settings"]:
            fn = result_path(cfg["paths"]["results_dir"], fs, m, S, 0 if m == "cv" else seed)
            if os.path.exists(fn):
                out[(m, S)] = load_json(fn)
    return out


def _settings(R: dict) -> list[str]:
    return sorted({k[1] for k in R}, key=lambda x: SETTING_ORDER.index(x) if x in SETTING_ORDER else 9)


def fig_coverage(R: dict, cfg: dict, out: str) -> None:
    tasks, a = cfg["data"]["tasks"], float(cfg["conformal"]["headline"]["alpha"])
    methods = cfg["conformal"]["methods"]
    keys = list(R)
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 3.4), sharey=True, squeeze=False)
    w = 0.8 / len(methods)
    for ax, t in zip(axes[0], tasks):
        for j, m in enumerate(methods):
            vals = [R[k]["table"].get(f"A|{m}|pertask|{a}", {}).get("metrics", {}).get(t, {}).get("cov", np.nan) for k in keys]
            ax.bar(np.arange(len(keys)) + (j - (len(methods) - 1) / 2) * w, vals, w * 0.92, color=PALETTE[j], label=m)
        ax.axhline(1 - a, color=INK, lw=1, ls="--")
        ax.set_title(t)
        ax.set_xticks(np.arange(len(keys)), [f"{NAMES[k[0]]} {k[1]}" for k in keys], rotation=60, ha="right")
        ax.set_ylim(max(0.0, 1 - 4 * a), 1.0)
    axes[0][0].set_ylabel(f"coverage P(c >= L), alpha = {a}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, title="method", loc="upper right", ncol=len(methods))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(out, dpi=160); plt.close(fig)


def fig_dc_vs_alpha(R: dict, cfg: dict, out: str) -> None:
    """Small multiples by setting (one colour per predictor); solid = per task, dashed = global."""
    alphas = sorted(set(cfg["conformal"]["alphas"]) | set(cfg["conformal"].get("alpha_sweep", [])))
    settings = _settings(R)
    fig, axes = plt.subplots(1, len(settings), figsize=(3.4 * len(settings), 3.2), sharey=True, squeeze=False)
    for ax, S in zip(axes[0], settings):
        for i, m in enumerate(NAMES):
            if (m, S) not in R:
                continue
            for scope, ls in [("pertask", "-"), ("global", "--")]:
                dc = [R[(m, S)]["table"].get(f"A|sub1|{scope}|{float(a)}", {}).get("metrics", {}).get("all", {}).get("dc", np.nan)
                      for a in alphas]
                ax.plot(alphas, dc, ls=ls, marker="o", ms=4, color=PALETTE[i], label=f"{NAMES[m]} ({scope})")
        ax.set_title(f"setting {S}, bound A, sub1"); ax.set_xlabel("alpha")
    axes[0][0].set_ylabel("declared clear P(L > d)")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def fig_radius(R: dict, cfg: dict, out: str) -> None:
    a = float(cfg["conformal"]["headline"]["alpha"])
    t_axis = np.arange(1, 16) / 15.0
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, m in enumerate(NAMES):
        if (m, "P") not in R:
            continue
        res = R[(m, "P")]
        q = res["table"].get(f"B|sub1|global|{a}", {}).get("q", {}).get("all", {})
        if q.get("radii_cm"):
            ax.plot(t_axis, q["radii_cm"], color=PALETTE[i], label=f"{NAMES[m]}: zone radius sigma_t q_B")
        qa = res["table"].get(f"A|sub1|global|{a}", {}).get("q", {}).get("all", {}).get("q_mean_finite")
        if qa is not None:
            ax.axhline(qa, color=PALETTE[i], lw=1, ls="--", label=f"{NAMES[m]}: clearance margin q (A)")
    ax.axhline(cfg["conformal"]["d_clear"] * 100, color=INK, lw=1, ls=":", label="d")
    ax.set_xlabel("horizon t (s)"); ax.set_ylabel("cm"); ax.set_title(f"setting P, global, sub1, alpha = {a}")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def fig_pr(R: dict, out: str) -> None:
    """Small multiples by setting; current distance (dashed gray) is the same in every panel."""
    settings = _settings(R)
    fig, axes = plt.subplots(1, len(settings), figsize=(3.4 * len(settings), 3.4), sharey=True, squeeze=False)
    for ax, S in zip(axes[0], settings):
        cnow = None
        for i, m in enumerate(NAMES):
            c = R.get((m, S), {}).get("curves", {}).get("pr_model")
            if c:
                ax.plot(c["recall"], c["precision"], color=PALETTE[i], label=NAMES[m])
                cnow = cnow or (R[(m, S)]["curves"].get("pr_cnow"), c["base_rate"])
        if cnow and cnow[0]:
            ax.plot(cnow[0]["recall"], cnow[0]["precision"], color=MUTED, ls="--", label="current distance")
            ax.axhline(cnow[1], color=GRID, lw=1)
        ax.set_title(f"setting {S}"); ax.set_xlabel("recall")
    axes[0][0].set_ylabel("precision (c_now > d, event c < d)")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def fig_lead(R: dict, out: str) -> None:
    key = ("interact", "O") if ("interact", "O") in R else next(iter(R), None)
    if key is None:
        return
    lt = R[key]["lead_time"]
    bins = np.arange(0, 17) / 15.0 - 1 / 30  # one bin per 15 Hz frame
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for j, (nm, lab) in enumerate([("model", f"{NAMES[key[0]]} {key[1]}"), ("cnow", "current distance")]):
        if "leads_s" in lt.get(nm, {}):
            ax.hist(lt[nm]["leads_s"], bins=bins, color=[PALETTE[0], MUTED][j], alpha=0.75, label=lab,
                    edgecolor="white", linewidth=1)
    ax.set_xlabel("warning lead time (s, capped at 1 s)"); ax.set_ylabel("onsets")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def fig_example(cfg: dict, fs: int, seed: int, R: dict, out: str, model: str = "interact", setting: str = "P") -> None:
    """True clearance, predicted clearance and the per-task bound for the cart eval episode with most encounters.

    q is the headline configuration's mean finite q over the sub1 draws for that rotation and task.
    """
    if (model, setting) not in R:
        return
    p = cfg["paths"]
    eps = load_or_cache(p["data_dir"], os.path.join(p["out_dir"], "episodes.pkl"), cfg["data"]["tasks"])
    lab = episode_arrays(eps)
    fold = assign_folds(lab["task"], fs, cfg["folds"]["n_folds"], cfg["data"]["tasks"])
    d = cfg["conformal"]["d_clear"]
    best = None
    for r in range(cfg["folds"]["n_folds"]):
        fn = pred_path(p["out_dir"], fs, model, seed, r)
        if not os.path.exists(fn):
            return
        Z = load_npz(fn)
        _, _, ev = rotation_masks(fold[Z["ep"]], r, cfg["folds"]["n_folds"])
        for e in np.unique(Z["ep"][ev]):
            m = Z["ep"] == e
            n_enc = int((Z["c"][m] < d).sum())
            if lab["task"][e] == "cart" and (best is None or n_enc > best[0]):
                best = (n_enc, r, e, Z["start"][m], Z["c"][m], Z[f"d_{setting}"][m].min(1))
    if best is None:
        return
    _, r, e, start, c, chat = best
    q = R[(model, setting)]["headline"]["q_by_rotation"].get(f"{r}|{lab['task'][e]}")
    tsec = (start + T_IN - 1) / 15.0
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(tsec, c * 100, color=INK, lw=1.5, label="true clearance c")
    ax.plot(tsec, chat * 100, color=PALETTE[0], label="predicted clearance c_hat")
    if q is not None:
        ax.plot(tsec, (chat - q) * 100, color=PALETTE[1], label=f"bound L = c_hat - q (q = {q * 100:.1f} cm)")
    ax.axhline(d * 100, color=MUTED, lw=1, ls="--", label="d = 20 cm")
    ax.set_xlabel("time of last observed frame (s)"); ax.set_ylabel("cm")
    ax.set_title(f"{eps[e]['id']}  ({NAMES[model]}, setting {setting}, rotation {r})")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--fold-seed", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    fs = a.fold_seed if a.fold_seed is not None else cfg["folds"]["fold_seeds"][0]
    out = a.out or os.path.join(cfg["paths"]["results_dir"], "figures")
    os.makedirs(out, exist_ok=True)
    R = load_results(cfg, fs, a.seed)
    if not R:
        print("no results found")
        return
    fig_coverage(R, cfg, os.path.join(out, "coverage_per_task.png"))
    fig_dc_vs_alpha(R, cfg, os.path.join(out, "declared_clear_vs_alpha.png"))
    fig_radius(R, cfg, os.path.join(out, "zone_radius_vs_horizon.png"))
    fig_pr(R, os.path.join(out, "early_warning_pr.png"))
    fig_lead(R, os.path.join(out, "lead_time_hist.png"))
    fig_example(cfg, fs, a.seed, R, os.path.join(out, "example_trajectory.png"))
    print("figures in", out)


if __name__ == "__main__":
    main()
