"""Markdown tables from results/summary.json (mean +- std over training seeds).

    python scripts/make_tables.py [--results results] [--out results/tables.md]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import load_config  # noqa: E402
from common.io import load_json  # noqa: E402

MODEL_NAMES = {"interact": "InteRACT", "marginal": "Marginal", "align": "Align", "cv": "CV"}


def fmt(e: dict | None, digits: int = 3, scale: float = 1.0) -> str:
    """'0.924 ± 0.004' (std omitted for a single seed); '∞' / '–' for inf / missing."""
    if not e:
        return "–"
    m = e["mean"] * scale
    if math.isinf(m):
        return "∞"
    if math.isnan(m):
        return "–"
    s = f"{m:.{digits}f}"
    if e["n"] > 1:
        s += f" ± {e['std'] * scale:.{digits}f}"
    return s


class Summary:
    def __init__(self, path: str) -> None:
        self.S = load_json(path)

    def get(self, group: str, key: str) -> dict | None:
        return self.S.get(group, {}).get(key)

    def groups(self, fs: str) -> list[str]:
        return [g for g in self.S if g.startswith(fs + "/")]


def bound_tables(S: Summary, fs: str, cfg: dict) -> list[str]:
    tasks = cfg["data"]["tasks"]
    c = cfg["conformal"]
    out = []
    for a in c["alphas"]:
        for scope in c["scopes"]:
            out += [f"\n### Bounds, α = {a}, {scope} ({fs})\n",
                    "| predictor | setting | bound | method | cov all | cov " + " / ".join(tasks) + " | FC | declared clear | dc "
                    + " / ".join(tasks) + " | enc. rate (FC/dc) | #clear / #enc | median slack cm | q (A cm; B q_B) |",
                    "|" + "---|" * 13]
            for model in MODEL_NAMES:
                for setting in cfg["models"]["settings"]:
                    g = f"{fs}/{model}_{setting}"
                    if g not in S.S:
                        continue
                    for bound in c["bounds"]:
                        for method in c["methods"]:
                            k = f"table/{bound}|{method}|{scope}|{float(a)}"
                            m = lambda t, x: S.get(g, f"{k}/metrics/{t}/{x}")  # noqa: E731
                            if m("all", "cov") is None:
                                continue
                            groups = ["all"] if scope == "global" else tasks
                            qs = []
                            for t in groups:
                                q = S.get(g, f"{k}/q/{t}/q_mean_finite")
                                inf = S.get(g, f"{k}/q/{t}/q_inf_frac")
                                s = fmt(q, 1 if bound == "A" else 3)
                                if inf and inf["mean"] > 0:
                                    s += f" (∞ {inf['mean'] * 100:.0f}%)"
                                qs.append(s)
                            out.append(f"| {MODEL_NAMES[model]} | {setting} | {bound} | {method} | {fmt(m('all', 'cov'))} | "
                                       + " / ".join(fmt(m(t, "cov")) for t in tasks) + f" | {fmt(m('all', 'fc'))} | {fmt(m('all', 'dc'))} | "
                                       + " / ".join(fmt(m(t, "dc")) for t in tasks) + f" | {fmt(m('all', 'cond'))} | "
                                       f"{fmt(m('all', 'n_dc'), 0)} / {fmt(m('all', 'n_enc'), 1)} | {fmt(m('all', 'med_slack_cm'), 1)} | {' / '.join(qs)} |")
    return out


def headline_table(S: Summary, fs: str, cfg: dict) -> list[str]:
    out = [f"\n### Headline with bootstrap 95% CIs ({fs}; CIs of the first seed's per-episode values, averaged over seeds)\n",
           "| predictor | setting | coverage [episode CI] | participant CI | declared clear [episode CI] | participant CI |", "|---|---|---|---|---|---|"]
    for model in MODEL_NAMES:
        for setting in cfg["models"]["settings"]:
            g = f"{fs}/{model}_{setting}"
            if g not in S.S:
                continue
            e = lambda k: S.get(g, f"headline/{k}")  # noqa: E731
            ci = lambda k: f"[{fmt(e(k + '/1'))}, {fmt(e(k + '/2'))}]"  # noqa: E731
            pci = lambda k: f"[{fmt(e(k + '/0'))}, {fmt(e(k + '/1'))}]" if e(k + "/0") else "–"  # noqa: E731
            out.append(f"| {MODEL_NAMES[model]} | {setting} | {fmt(e('boot_ep/cov/0'))} {ci('boot_ep/cov')} | {pci('boot_participant/cov')} | "
                       f"{fmt(e('boot_ep/dc/0'))} {ci('boot_ep/dc')} | {pci('boot_participant/dc')} |")
    return out


def warning_tables(S: Summary, fs: str, cfg: dict) -> list[str]:
    tasks = cfg["data"]["tasks"]
    out = [f"\n### Early warning (c_now > d; AUROC / AP pooled [episode-weighted]) ({fs})\n",
           "| predictor | setting | " + " | ".join(["all"] + tasks) + " |", "|" + "---|" * (len(tasks) + 3)]
    rows = [(m, s) for m in MODEL_NAMES for s in cfg["models"]["settings"] if f"{fs}/{m}_{s}" in S.S]
    for model, setting in rows + [("cnow", None)]:
        g = f"{fs}/{model}_{setting}" if setting else f"{fs}/{rows[0][0]}_{rows[0][1]}" if rows else None
        if g is None:
            break
        sc = "model" if setting else "cnow"
        cells = []
        for t in ["all"] + tasks:
            au, ap = S.get(g, f"EW/{t}/{sc}/auroc"), S.get(g, f"EW/{t}/{sc}/ap")
            aw, pw = S.get(g, f"EW/{t}/{sc}/auroc_epw"), S.get(g, f"EW/{t}/{sc}/ap_epw")
            cells.append(f"{fmt(au)} / {fmt(ap)} [{fmt(aw)} / {fmt(pw)}]" if au else "undefined (no positives)")
        out.append(f"| {MODEL_NAMES.get(model, 'current distance')} | {setting or '–'} | " + " | ".join(cells) + " |")
    out += [f"\n### Recall at {cfg['warning']['false_alarm_rate']:.0%} false alarms and lead time ({fs})\n",
            "| predictor | setting | τ cm | recall (in-sample τ) | recall (held-out τ) | realised FA (held-out) | median lead s | mean lead s | share ≥ 0.5 s |",
            "|---|---|---|---|---|---|---|---|---|"]
    for model, setting in rows + [("cnow", None)]:
        g = f"{fs}/{model}_{setting}" if setting else (f"{fs}/{rows[0][0]}_{rows[0][1]}" if rows else None)
        if g is None:
            break
        sc = "model" if setting else "cnow"
        r = lambda k: S.get(g, f"recall_at_fa/{sc}/{k}")  # noqa: E731
        lt = lambda k: S.get(g, f"lead_time/{sc}/{k}")  # noqa: E731
        out.append(f"| {MODEL_NAMES.get(model, 'current distance')} | {setting or '–'} | {fmt(r('tau_cm'), 1)} | {fmt(r('recall'))} | "
                   f"{fmt(r('recall_heldout_thr'))} | {fmt(r('fa_heldout_thr'))} | {fmt(lt('median_lead_s'), 2)} | {fmt(lt('mean_lead_s'), 2)} | {fmt(lt('frac_ge_0p5s'))} |")
    return out


def misc_tables(S: Summary, fs: str, cfg: dict) -> list[str]:
    tasks = cfg["data"]["tasks"]
    out = [f"\n### FDE (mm, episode-weighted), mean |ĉ − c| (cm), LPO-cheap averages ({fs})\n",
           "| predictor | setting | FDE all | FDE " + " / ".join(tasks) + " | mean abs(ĉ−c) cm | LPO cov α=0.1 sub1 (min) | LPO dc |",
           "|---|---|---|---|---|---|---|"]
    for model in MODEL_NAMES:
        for setting in cfg["models"]["settings"]:
            g = f"{fs}/{model}_{setting}"
            if g not in S.S:
                continue
            out.append(f"| {MODEL_NAMES[model]} | {setting} | {fmt(S.get(g, 'FDE_mm/all'), 1)} | "
                       + " / ".join(fmt(S.get(g, f"FDE_mm/{t}"), 1) for t in tasks)
                       + f" | {fmt(S.get(g, 'abs_chat_minus_c_cm'), 2)} | {fmt(S.get(g, 'lpo_cheap/average/0.1|sub1/mean_cov'))} "
                       f"({fmt(S.get(g, 'lpo_cheap/average/0.1|sub1/min_cov'))}) | {fmt(S.get(g, 'lpo_cheap/average/0.1|sub1/mean_dc'))} |")
    for setting in cfg["multihyp"]["settings"]:
        g = f"{fs}/interact_k5_{setting}"
        if g not in S.S:
            continue
        out += [f"\n### K = {cfg['multihyp']['K']} hypotheses, setting {setting} (bound A, sub1, per task) ({fs})\n",
                "FDE: " + ", ".join(f"{k} {fmt(S.get(g, f'fde/{k}'), 1)}" for k in ["single", "minFDE@K", "top_scored", "head0"]),
                "", "| ĉ | α | coverage | declared clear | FC | #clear / #enc |", "|---|---|---|---|---|---|"]
        for name in ["single", "min_k", "top_scored"] + [f"c_beta={b}" for b in cfg["multihyp"]["betas"]]:
            for a in cfg["conformal"]["alphas"]:
                k = f"bound/{name}/A|sub1|pertask|{float(a)}/metrics/all"
                if S.get(g, k + "/cov") is None:
                    continue
                out.append(f"| {name} | {a} | {fmt(S.get(g, k + '/cov'))} | {fmt(S.get(g, k + '/dc'))} | {fmt(S.get(g, k + '/fc'))} | "
                           f"{fmt(S.get(g, k + '/n_dc'), 0)} / {fmt(S.get(g, k + '/n_enc'), 1)} |")
    g = f"{fs}/paired"
    if g in S.S:
        out += [f"\n### Paired per-episode comparison (Wilcoxon) ({fs})\n", "| comparison | mean A | mean B | A wins | B wins | p (per seed) |", "|---|---|---|---|---|---|"]
        for key in sorted({k.rsplit("/", 1)[0] for k in S.S[g]}):
            out.append(f"| {key} | {fmt(S.get(g, key + '/mean_a'), 2)} | {fmt(S.get(g, key + '/mean_b'), 2)} | {fmt(S.get(g, key + '/wins_a'), 0)} | "
                       f"{fmt(S.get(g, key + '/wins_b'), 0)} | {', '.join(f'{p:.2g}' for p in S.get(g, key + '/p_wilcoxon')['values'])} |")
    g = f"{fs}/lpo_strict"
    if g in S.S:
        out += [f"\n### Strict leave-participant-out ({fs})\n", "| task / predictor / setting | user | α | method | coverage | declared clear | FC | q cm |", "|---|---|---|---|---|---|---|---|"]
        for key in sorted({k.rsplit("/", 1)[0] for k in S.S[g] if not k.endswith("FDE")}):
            if key.count("/") != 1:
                continue
            head, rest = key.split("/")
            u, a, m = rest.split("|")
            out.append(f"| {head} | {u} | {a} | {m} | {fmt(S.get(g, key + '/cov'))} | {fmt(S.get(g, key + '/dc'))} | {fmt(S.get(g, key + '/fc'), 4)} | {fmt(S.get(g, key + '/q_cm'), 1)} |")
    return out


def extra_tables(S: Summary, fs: str, cfg: dict) -> list[str]:
    """Results of scripts/run_extra.py (empty if it was not run for this fold seed)."""
    tasks, x = cfg["data"]["tasks"], cfg["extra"]
    rows = [(m, s) for m in MODEL_NAMES for s in cfg["models"]["settings"] if f"{fs}/extra_{m}_{s}" in S.S]
    if not rows:
        return []
    name = lambda m, s: f"| {MODEL_NAMES[m]} | {s} |"  # noqa: E731
    out = []
    for a in x["zone_alphas"]:
        out += [f"\n### Clearance (A) versus zone-derived (B) bound, α = {a}, sub1, per task ({fs})\n",
                "| predictor | setting | bound | coverage | declared clear | dc " + " / ".join(tasks) + " | FC | median slack cm |", "|" + "---|" * 8]
        for m, s in rows:
            for b in ("A", "B"):
                g = lambda t, k: fmt(S.get(f"{fs}/extra_{m}_{s}", f"zone_alpha/{b}|sub1|pertask|{a}/{t}/{k}"), 1 if k == "med_slack_cm" else 3)  # noqa: B023,E731
                out.append(f"{name(m, s)} {b} | {g('all', 'cov')} | {g('all', 'dc')} | " + " / ".join(g(t, "dc") for t in tasks)
                           + f" | {g('all', 'fc')} | {g('all', 'med_slack_cm')} |")
    out += [f"\n### Adaptive (normalised) clearance score, sub1, per task ({fs})\n",
            "| predictor | setting | α | score | coverage | declared clear | dc " + " / ".join(tasks) + " | #enc | median slack cm |", "|" + "---|" * 9]
    for m, s in rows:
        for a in x["adaptive_alphas"]:
            for k in ("plain", "adaptive"):
                g = lambda t, q, n=3: fmt(S.get(f"{fs}/extra_{m}_{s}", f"adaptive/{k}|{a}/{t}/{q}"), n)  # noqa: B023,E731
                out.append(f"{name(m, s)} {a} | {k} | {g('all', 'cov')} | {g('all', 'dc')} | " + " / ".join(g(t, "dc") for t in tasks)
                           + f" | {g('all', 'n_enc', 1)} | {g('all', 'med_slack_cm', 1)} |")
    out += [f"\n### Early warning with the bound L (α = {cfg['conformal']['headline']['alpha']}, per task) versus ĉ ({fs})\n",
            "| predictor | setting | score | AP all | AP cart / tabletop | AUROC all | recall (held-out τ) | FA | median lead s | share ≥ 0.5 s |", "|" + "---|" * 10]
    for m, s in rows:
        for k, lab in (("chat", "ĉ"), ("L", "L")):
            g = lambda q, n=3: fmt(S.get(f"{fs}/extra_{m}_{s}", f"warning_L/{k}/{q}"), n)  # noqa: B023,E731
            out.append(f"{name(m, s)} {lab} | {g('rank/all/ap')} | {g('rank/cart/ap')} / {g('rank/tabletop/ap')} | {g('rank/all/auroc')} | "
                       f"{g('recall/recall_heldout_thr')} | {g('recall/fa_heldout_thr')} | {g('lead/median_lead_s', 2)} | {g('lead/frac_ge_0p5s')} |")
        g = lambda q, n=3: fmt(S.get(f"{fs}/extra_{m}_{s}", f"warning_L/not_clear_alarm/{q}"), n)  # noqa: B023,E731
        out.append(f"{name(m, s)} alarm if L ≤ d (untuned) | – | – | – | {g('all/recall')} | {g('all/fa')} | {g('lead/median_lead_s', 2)} | {g('lead/frac_ge_0p5s')} |")
    out += [f"\n### Coverage per robot-goal cluster (bound A, sub1, per task, headline α; not guaranteed per cluster) ({fs})\n",
            "| predictor | setting | task / cluster | coverage [episode CI] | declared clear | FC | encounter rate | #windows / #episodes |", "|" + "---|" * 8]
    for m, s in rows:
        gr = S.S[f"{fs}/extra_{m}_{s}"]
        for c in sorted({k.split("/")[1] for k in gr if k.startswith("goal_cluster/")}):
            g = lambda q, n=3: fmt(gr[f"goal_cluster/{c}/{q}"], n)  # noqa: B023,E731
            out.append(f"{name(m, s)} {c.replace('|', ' / ')} | {g('cov')} [{g('cov_lo')}, {g('cov_hi')}] | {g('dc')} | {g('fc')} | {g('encounter')} | "
                       f"{gr[f'goal_cluster/{c}/n_windows']['mean']:.0f} / {gr[f'goal_cluster/{c}/n_eps']['mean']:.0f} |")
    G = f"{fs}/goalswap_interact"
    if G in S.S:
        g = lambda k, n=3: fmt(S.get(G, k), n)  # noqa: E731
        p = lambda k: ", ".join(f"{v:.1e}" for v in S.get(G, k + "/p_wilcoxon")["values"])  # noqa: E731
        out += [f"\n### Goal swap: true versus swapped robot goal (InteRACT, P, {x['n_swaps']} swaps per window) ({fs})\n",
                "| task | goal moved cm | prediction moved mm | FDE true / swapped mm | true better (episodes) | p (per seed) | abs(ĉ−c) true / swapped cm | coverage true / swapped |", "|" + "---|" * 8]
        for t in ["all"] + tasks:
            out.append(f"| {t} | {g(t + '/goal_moved_cm', 1)} | {g(t + '/shift_mm', 1)} | {g(t + '/FDE/mean_a', 1)} / {g(t + '/FDE/mean_b', 1)} | "
                       f"{g(t + '/FDE/wins_a', 0)} of {S.get(G, t + '/FDE/n')['mean']:.0f} | {p(t + '/FDE')} | {g(t + '/abs_chat_minus_c_cm/mean_a', 2)} / "
                       f"{g(t + '/abs_chat_minus_c_cm/mean_b', 2)} | {g(f'bound_true/{t}/cov')} / {g(f'bound_swap/{t}/cov')} |")
        out.append(f"\nEarly-warning AP: true goal {g('warning_true/ap')}, swapped goal {g('warning_swap/ap')}.")
    return out


def ablation_tables(S: Summary, fs: str, cfg: dict) -> list[str]:
    """Results of scripts/run_ablations.py (each table only if its results exist)."""
    sets, ab, out = cfg["models"]["settings"], cfg["ablation"], []
    G = f"{fs}/ablation_scratch"
    if G in S.S:
        g = lambda k, n=3: fmt(S.get(G, k), n)  # noqa: E731
        every, last = ab["checkpoint_every"], max(ab["scratch_epochs"])
        names = ["pretrained"] + [f"scratch{n}" for n in sorted(set(range(every, last + 1, every)) | set(ab["scratch_epochs"]))] + ["scratchbest"]
        out += [f"\n### InteRACT without human-human pre-training ({fs})\n",
                "best = epoch with the lowest error on the calibration folds; bounds only for fixed epochs.\n",
                "| setting | model | FDE mm | pre-trained better (episodes) | coverage | declared clear | #enc | median slack cm | AP | recall at 10% FA |", "|" + "---|" * 10]
        for s in sets:
            for n in names:
                k = f"{s}|{n}"
                out.append(f"| {s} | {n} | {g(k + '/FDE_mm', 1)} | {g(k + '/FDE_vs_pretrained/wins_a', 0)} | {g(k + '/bound/all/cov')} | {g(k + '/bound/all/dc')} | "
                           f"{g(k + '/bound/all/n_enc', 1)} | {g(k + '/bound/all/med_slack_cm', 1)} | {g(k + '/warning/ap')} | {g(k + '/warning/recall_heldout_thr')} |")
    G = f"{fs}/ablation_cluster"
    if G in S.S:
        g = lambda k, n=3: fmt(S.get(G, k), n)  # noqa: B023,E731
        out += [f"\n### Margin per task versus per robot-goal cluster (InteRACT, bound A, headline α) ({fs})\n",
                "| setting | group | coverage per task / per cluster | declared clear per task / per cluster |", "|" + "---|" * 4]
        for s in sets:
            for t in ["all"] + cfg["data"]["tasks"]:
                out.append(f"| {s} | {t} | " + " | ".join(f"{g(f'{s}/pertask/bound/{t}/{q}')} / {g(f'{s}/percluster/bound/{t}/{q}')}" for q in ("cov", "dc")) + " |")
            for c in sorted({k.split("/")[3] for k in S.S[G] if k.startswith(f"{s}/pertask/cluster/")}):
                out.append(f"| {s} | {c.replace('|', ' / ')} | " + " | ".join(f"{g(f'{s}/pertask/cluster/{c}/{q}')} / {g(f'{s}/percluster/cluster/{c}/{q}')}" for q in ("cov", "dc")) + " |")
    G = f"{fs}/ablation_distance"
    if G in S.S:
        g = lambda k, n=3: fmt(S.get(G, k), n)  # noqa: B023,E731
        out += [f"\n### Declaration distance d (InteRACT, sub1, per task, headline α) ({fs})\n",
                "| setting | d | encounter rate (all windows) | declared clear clearance / zone | FC | enc. rate among clear | AP ĉ / current distance | recall ĉ / current distance |", "|" + "---|" * 8]
        for s in sets:
            for d in ab["d_sweep"]:
                k = f"{s}/{round(d * 100)}cm"
                out.append(f"| {s} | {round(d * 100)} cm | {g(k + '/encounter_rate')} | {g(k + '/A/dc')} / {g(k + '/B/dc')} | {g(k + '/A/fc')} | {g(k + '/A/cond')} | "
                           f"{g(k + '/warning_chat/ap')} / {g(k + '/warning_cnow/ap')} | {g(k + '/warning_chat/recall')} / {g(k + '/warning_cnow/recall')} |")
    G = f"{fs}/ablation_horizon"
    if G in S.S:
        g = lambda k, n=3: fmt(S.get(G, k), n)  # noqa: B023,E731
        out += [f"\n### Prediction horizon (InteRACT, sub1, per task, headline α and d) ({fs})\n",
                "The 1 s predictions are cut after h frames (15 Hz); the model is not retrained.\n",
                "| setting | horizon | encounter rate | clearance error cm | margin cm (" + " / ".join(cfg["data"]["tasks"]) + ") | coverage | declared clear clearance / zone | AP ĉ / current distance | recall ĉ / current distance |", "|" + "---|" * 9]
        for s in sets:
            for h in ab["horizons"]:
                k = f"{s}/{h}frames"
                out.append(f"| {s} | {h / 15:.2f} s | {g(k + '/encounter_rate')} | {g(k + '/abs_chat_minus_c_cm', 1)} | " + " / ".join(g(f"{k}/q_cm/{t}", 1) for t in cfg["data"]["tasks"])
                           + f" | {g(k + '/A/all/cov')} | {g(k + '/A/all/dc')} / {g(k + '/B/all/dc')} | {g(k + '/warning_chat/ap')} / {g(k + '/warning_cnow/ap')} | "
                           f"{g(k + '/warning_chat/recall')} / {g(k + '/warning_cnow/recall')} |")
    G = f"{fs}/ablation_ncal"
    if G in S.S:
        g = lambda k, n=3: fmt(S.get(G, k), n)  # noqa: B023,E731
        out += [f"\n### Number of calibration episodes per task (InteRACT, bound A, headline α) ({fs})\n",
                f"{ab['n_cal_repeats']} random draws per size; margin SD = spread of the margin over these draws. 'none' = no finite margin exists.\n",
                "| setting | task | episodes | coverage | expected | declared clear | margin cm | margin SD cm |", "|" + "---|" * 8]
        for s in sets:
            for t in cfg["data"]["tasks"]:
                for n in ab["n_cal"] + ["all"]:
                    k = f"{s}/{t}|{n}"
                    if f"{k}/cov" not in S.S[G]:
                        continue
                    q = [g(f"{k}/{x}", 1) for x in ("q_cm", "q_sd_cm")] if f"{k}/q_cm" in S.S[G] and S.S[G][f"{k}/no_finite_bound"]["mean"] == 0 else ["none", "none"]
                    size = n if n != "all" else f"all ({S.S[G][k + '/n']['mean']:.1f})"
                    out.append(f"| {s} | {t} | {size} | {g(k + '/cov')} | {g(k + '/expected')} | {g(k + '/dc')} | {q[0]} | {q[1]} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rd = a.results or cfg["paths"]["results_dir"]
    S = Summary(os.path.join(rd, "summary.json"))
    lines = ["# Results (generated by scripts/make_tables.py; mean ± std over training seeds)"]
    for fs in sorted({g.split("/")[0] for g in S.S}):
        lines += headline_table(S, fs, cfg) + bound_tables(S, fs, cfg) + warning_tables(S, fs, cfg) + misc_tables(S, fs, cfg) + extra_tables(S, fs, cfg) + ablation_tables(S, fs, cfg)
    out = a.out or os.path.join(rd, "tables.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
