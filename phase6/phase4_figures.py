"""
phase4_figures.py — unlearning figures (en-US, 16 pt axes), tables and captions, from <run>/phase4/k*.json.

Naming used everywhere: "Ours (m = k)" = exact transport requested from the clients every k rounds (m = 1 is the
exact JVP at every round); "Ours + FT" = ours followed by fine-tuning; "Ours (rule)" = the decision rule that picks
between them before removing; "Ours, server-only" = transport without client work (ablation).
Published methods: FedEraser, FedRecover. Baselines: naive subtraction, naive + FT, FT only, no unlearning.
Reference: retraining.

Usage:
  python phase4_figures.py --out /mnt/d/ful_runs_p3
  python phase4_figures.py --out /mnt/d/ful_runs_p3 --runs p01 p02
Outputs (default <out>/phase4_figs/): figNN_*.pdf / .png, table_*.{csv,md,tex}, captions.md,
thresholds_calibrated.json
"""
import argparse
import glob
import json
import math
import os

import numpy as np

import paper_figures as pf  # same style (rcParams), statistics and table writer as figures 1–18
from paper_figures import (AXIS, INK, INK2, MUTED, SURFACE, WIDE_FIG, clean, finite, fmt, jload, mean_ci,
                           mean_sd, pearson, save, write_table)

plt = pf.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter  # noqa: E402

# validated categorical palette, fixed order; sequential blue ramp (ordinal steps 250–650) for the schedule m
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                           "#008300", "#6250d6", "#e34948")
RAMP = {1: "#104281", 2: "#1c5cab", 3: "#2a78d6", 5: "#5598e7", 10: "#86b6ef"}
STATUS = {"direct": ("#0ca30c", "o", "Direct removal"), "direct_ft": ("#fab219", "^", "Removal + FT"),
          "fallback": ("#d03b3b", "X", "Fallback")}
GROUP_ORDER = ("Ours", "Published methods", "Baselines", "Reference")
FLOOR = 1e-3     # log-scale floor for costs that are ~0 (server arithmetic only)
LOGFLOOR = 1e-4  # floor of the log panels of the forest plots (geometric means)
FAIL = 0.05      # accuracy gap on D_k above this counts as a failed removal
STALE = ("table_p4_*", "captions_p4.md", "fig25_sweep_clients.*")  # outputs of older versions of this script


def ramp(m):
    return RAMP.get(m, min(RAMP.items(), key=lambda kv: abs(math.log(kv[0]) - math.log(m)))[1])


def is_sched(name):
    return name.startswith("sparse") and name[6:].isdigit()


def spec(name):
    """label, color, marker"""
    if is_sched(name):
        m = int(name[6:])
        return f"Ours (m = {m})", ramp(m), "s" if m == 1 else "o"
    S = {"sparse_ft": ("Ours + FT", AQUA, "o"), "rule_cal": ("Ours (rule)", BLUE, "*"),
         "server": ("Ours, server-only", VIOLET, "P"), "server_ft": ("Ours, server-only + FT", VIOLET, "P"),
         "nonexp": ("Ours (m = 1, rotation only)", INK2, "s"),
         "federaser": ("FedEraser", RED, "^"), "fedrecover": ("FedRecover", GREEN, "h"),
         "naive": ("Naive subtraction", ORANGE, "D"), "naive_ft": ("Naive + FT", YELLOW, "D"),
         "ft_only": ("FT only", MAGENTA, "v"), "original": ("No unlearning", MUTED, "v"),
         "oracle": ("Retrain", INK, "*"), "oracle_long": ("Retrain (T+R)", INK, "*")}
    return S[name]


def group_of(name):
    if is_sched(name) or name in ("sparse_ft", "rule_cal", "server", "server_ft", "nonexp"):
        return "Ours"
    if name in ("federaser", "fedrecover"):
        return "Published methods"
    if name in ("oracle", "oracle_long"):
        return "Reference"
    return "Baselines"


def by_group(names):
    return sorted(names, key=lambda n: GROUP_ORDER.index(group_of(n)))


def grouped_legend(target, names, **kw):
    """legend with one column per group (Ours | Published methods | Baselines | Reference), bold group titles."""
    by = {}
    for n in names:
        by.setdefault(group_of(n), []).append(n)
    order = [g for g in GROUP_ORDER if g in by]
    L = max(len(by[g]) for g in order)
    handles, labels = [], []
    for g in order:
        handles.append(Line2D([], [], ls="none"))
        labels.append(g)
        for n in by[g]:
            lab, col, mk = spec(n)
            handles.append(Line2D([], [], marker=mk, color=col, ls="none", ms=15 if mk == "*" else 11, mec=SURFACE))
            labels.append(lab)
        for _ in range(L - len(by[g])):
            handles.append(Line2D([], [], ls="none"))
            labels.append("")
    leg = target.legend(handles, labels, ncol=len(order), frameon=False, handlelength=1.0, handletextpad=0.5,
                        columnspacing=2.2, **kw)
    for t in leg.get_texts():
        if t.get_text() in order:
            t.set_fontweight("bold")
    return leg


# ----------------------------------------------------------------------------- loading
def calib_targets(out, run):
    for p in (os.path.join(out, run, "targets.txt"), os.path.join(out, "targets.txt")):
        if os.path.exists(p):
            return {int(x) for x in open(p).read().split()}
    return set()


def load(out, runs=None, sub="phase4"):
    recs = []
    for d in sorted(os.listdir(out)):
        if runs and d not in runs:
            continue
        files = sorted(glob.glob(os.path.join(out, d, sub, "k*.json")))
        cal = calib_targets(out, d)
        for f in files:
            r = jload(f)
            r["calib"] = r["k"] in cal  # clients used to calibrate the decision threshold
            recs.append(r)
    return recs


def M(r, name, key):
    v = r["methods"].get(name, {}).get(key)
    return float(v) if finite(v) else float("nan")


def absM(r, name, key):
    return abs(M(r, name, key))


def cosT(r, name):
    v = r["trajectory"][-1].get(f"cos_{name}")
    return float(v) if finite(v) else float("nan")


def errT(r, name):
    v = r["trajectory"][-1].get(f"err_{name}")
    return float(v) if finite(v) else float("nan")


def has(recs, name):
    return any(name in r["methods"] for r in recs)


def groups(recs):
    held = [r for r in recs if not r["calib"]]
    if held and len(held) < len(recs):
        return [("Held-out clients", held), ("All clients", recs)]
    return [("All clients", recs)]


def separators(ax, methods, y):
    """thin lines between groups of rows (Ours / Published / Baselines / Reference)."""
    for i in range(1, len(methods)):
        if group_of(methods[i]) != group_of(methods[i - 1]):
            ax.axhline((y[i] + y[i - 1]) / 2, color=AXIS, lw=1.0)


def forest(axes, recs, methods, cols):
    """one row per method, one panel per metric (mean ± 95% CI over removals)."""
    y = np.arange(len(methods))[::-1]
    for ax, col_spec in zip(axes, cols):
        fn, title, log = col_spec[:3]
        lf = col_spec[3] if len(col_spec) > 3 else LOGFLOOR
        for yi, m in zip(y, methods):
            lab, col, mk = spec(m)
            vals = clean([fn(r, m) for r in recs])
            if not vals:
                continue
            ms = 16 if mk == "*" else 11
            if log:  # ratios and divergences: geometric mean, CI in log space
                if max(vals) <= lf:
                    ax.plot([lf], [yi], mk, color=col, ms=ms, mfc=SURFACE, mew=2)
                    ax.annotate("≈ 0", (lf, yi), textcoords="offset points", xytext=(10, -5), fontsize=13,
                                color=INK2)
                    continue
                lm, lh, _ = mean_ci([math.log10(max(v, lf)) for v in vals])
                mm, lo, hi = 10 ** lm, 10 ** (lm - lh), 10 ** (lm + lh)
                ax.errorbar([mm], [yi], xerr=[[mm - lo], [hi - mm]], fmt=mk, color=col, ms=ms, mec=SURFACE,
                            mew=1.2, ecolor=col, elinewidth=2.2)
                continue
            mm, hh, _ = mean_ci(vals)
            ax.errorbar([mm], [yi], xerr=[[hh], [hh]], fmt=mk, color=col, ms=ms, mec=SURFACE, mew=1.2, ecolor=col,
                        elinewidth=2.2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        separators(ax, methods, y)
        if log:
            ax.set_xscale("log")
        else:
            ax.axvline(0, color=INK, lw=1.2)
    axes[0].set_yticks(y, [spec(m)[0] for m in methods])


# ----------------------------------------------------------------------------- calibrated decision rule
IDX = (("nu", "nu_green"), ("P_k", "P_green"), ("log_amp", "amp_green"))


def rule_thresholds(green):
    """two categories: direct removal if every index <= threshold, otherwise ours + FT."""
    return dict(nu_green=green["nu_green"], P_green=green["P_green"], amp_green=green["amp_green"],
                nu_red=math.inf, P_red=math.inf, amp_red=math.inf)


def calibrate(recs, main):
    """thresholds chosen on the given removals: (1) fewest failures sent to direct removal, (2) fewest good removals
    sent to fine-tuning, (3) fewest indices in use; ties -> larger threshold. Candidates: midpoints between
    neighbouring observed values (and infinity = index not used)."""
    from phase4 import decide
    fail = [absM(r, main, "d_acc_target") > FAIL for r in recs]
    cands = {}
    for key, _ in IDX:
        v = sorted({r["indices"][key] for r in recs if finite(r["indices"][key])})
        cands[key] = [math.inf] + sorted([(a + b) / 2 for a, b in zip(v[:-1], v[1:])], reverse=True)
    best, best_thr = None, None
    for a_ in cands["log_amp"]:
        for p_ in cands["P_k"]:
            for n_ in cands["nu"]:
                thr = rule_thresholds(dict(nu_green=n_, P_green=p_, amp_green=a_))
                cats = [decide(r["indices"], thr) for r in recs]
                missed = sum(f and c == "direct" for f, c in zip(fail, cats))
                extra = sum((not f) and c != "direct" for f, c in zip(fail, cats))
                obj = (missed, extra, sum(math.isfinite(x) for x in (n_, p_, a_)))
                if best is None or obj < best:
                    best, best_thr = obj, thr
    return best_thr, dict(missed=best[0], unnecessary_ft=best[1], indices_used=best[2], n=len(recs),
                          failures=int(sum(fail)))


def add_rule(r, thr, main, name):
    """adds the rule with thresholds thr as a method (same cost accounting as phase4.py)."""
    from phase4 import decide
    cat = decide(r["indices"], thr)
    pick = {"direct": main, "direct_ft": "sparse_ft", "fallback": r.get("fallback", "naive_ft")}[cat]
    if pick not in r["methods"]:
        pick = main
    m = dict(r["methods"][pick])
    cref, ind, base = r["cost_reference"], r["indices"], r["methods"][main]
    extra = pick not in (main, "sparse_ft")
    m["seconds"] = m["seconds"] + ind["probe_seconds"] + (base["seconds"] if extra else 0.0)
    m["client_units"] = m["client_units"] + ind["probe_units"] + (base["client_units"] if extra else 0.0)
    m["rel_seconds"] = m["seconds"] / cref["retrain_seconds"]
    m["rel_client"] = m["client_units"] / cref["retrain_units"]
    if "comm_rounds" in m:
        m["comm_rounds"] = m["comm_rounds"] + 1 + (base.get("comm_rounds", 0) if extra else 0)
        m["rel_comm"] = m["comm_rounds"] / r["R"]
    m["picked"] = pick
    r["methods"][name] = m
    return cat


def rule_outcome(r, scale, main):
    from phase4 import decide
    thr = {k: v * scale for k, v in r["thresholds_cal"].items()}
    cat = decide(r["indices"], thr)
    pick = {"direct": main, "direct_ft": "sparse_ft", "fallback": r.get("fallback", "naive_ft")}[cat]
    if pick not in r["methods"]:
        pick = main
    sec = M(r, pick, "seconds") + r["indices"]["probe_seconds"]
    if pick not in (main, "sparse_ft"):
        sec += M(r, main, "seconds")
    return absM(r, pick, "d_acc_target"), sec / r["cost_reference"]["retrain_seconds"], cat


# ----------------------------------------------------------------------------- figures
ACC_GAP = "Accuracy gap on D_k"
MIA_GAP = "MIA gap"
DIST = "Distance to retrain (lower is better)"


def fig19_traceability(recs, dest, figs, notes, main):
    names = [n for n in (main, "sparse1", "server", "naive") if f"cos_{n}" in recs[0]["trajectory"][0]]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    for ax, key, ylabel in ((axes[0], "cos", "Alignment (cosine)"), (axes[1], "err", "Relative error")):
        for n in names:
            lab, col, _ = spec(n)
            b = pf.band([[row.get(f"{key}_{n}", float("nan")) for row in r["trajectory"]] for r in recs])
            if b is None:
                continue
            lo, hi = (np.clip(b[2], -1, 1), np.clip(b[3], -1, 1)) if key == "cos" else (b[2], b[3])
            ax.fill_between(b[0], lo, hi, color=col, alpha=0.14, lw=0)
            ax.plot(b[0], b[1], color=col, ls="--" if n == "naive" else "-")
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].axhline(1, color=INK, lw=1, ls=":")
    handles = [Line2D([], [], color=spec(n)[1], lw=2.5, ls="--" if n == "naive" else "-") for n in names]
    fig.legend(handles, [spec(n)[0] for n in names], loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(names), frameon=False)
    save(fig, dest, "fig19_traceability", figs)
    notes["fig19"] = {n: mean_ci([cosT(r, n) for r in recs]) for n in names}


def fig20_tradeoff(recs, dest, figs, notes, main, schedules):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), sharex=True)
    panels = ((axes[0], lambda r, n: cosT(r, n), "Alignment (cosine)"),
              (axes[1], lambda r, n: absM(r, n, "d_acc_target"), ACC_GAP))
    shown = []
    for ax, fn, ylabel in panels:
        pts = []
        for m in schedules:
            n = f"sparse{m}"
            x, _, nx = mean_ci([M(r, n, "rel_seconds") for r in recs])
            yv, yh, ny = mean_ci([fn(r, n) for r in recs])
            if nx and ny:
                pts.append((x, yv, yh, n))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=AXIS, lw=1.6, zorder=1)
        extra = []
        for n in ("server", "naive"):
            if has(recs, n):
                x, _, _ = mean_ci([M(r, n, "rel_seconds") for r in recs])
                yv, yh, _ = mean_ci([fn(r, n) for r in recs])
                extra.append((max(x, FLOOR), yv, yh, n))
        for x, yv, yh, n in pts + extra:
            lab, col, mk = spec(n)
            ax.errorbar([x], [yv], yerr=[yh], fmt=mk, color=col, ms=12, mec=SURFACE, mew=1.2, ecolor=col,
                        elinewidth=2, zorder=3)
            if ax is axes[0]:
                shown.append(n)
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.text(0.94, 0.5, "retrain", transform=ax.get_xaxis_transform(), color=INK2, fontsize=13, rotation=90,
                ha="right", va="center")
        ax.set_xscale("log")
        ax.set_xlabel("Time relative to retrain")
        ax.set_ylabel(ylabel)
    order = sorted([n for n in shown if is_sched(n)], key=lambda n: int(n[6:])) + [n for n in shown if not is_sched(n)]
    handles = [Line2D([], [], marker=spec(n)[2], color=spec(n)[1], ls="none", ms=11, mec=SURFACE) for n in order]
    fig.legend(handles, [spec(n)[0] for n in order], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4,
               frameon=False)
    save(fig, dest, "fig20_cost_quality_tradeoff", figs)


COST_METHODS = ["sparse10", "sparse5", "sparse3", "sparse2", "sparse1", "sparse_ft", "rule_cal", "server",
                "federaser", "fedrecover", "naive", "naive_ft", "ft_only", "oracle", "oracle_long"]


def fig21_cost(recs, dest, figs, notes, main):
    methods = [m for m in COST_METHODS if has(recs, m)]
    panels = [("rel_seconds", "Time"), ("rel_client", "Client computation")]
    if any("rel_comm" in r["methods"].get("naive", {}) for r in recs):
        panels.append(("rel_comm", "Rounds with clients online"))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.6 * len(panels), 0.52 * len(methods) + 2.2), sharey=True)
    y = np.arange(len(methods))[::-1]
    out = {}
    for ax, (key, title) in zip(axes, panels):
        for yi, m in zip(y, methods):
            lab, col, mk = spec(m)
            mm, hh, n = mean_ci([M(r, m, key) for r in recs])
            if not n:
                continue
            out.setdefault(m, {})[key] = (mm, hh)
            ms = 16 if mk == "*" else 11
            if mm <= FLOOR:
                ax.plot([FLOOR], [yi], mk, color=col, ms=ms, mfc=SURFACE, mew=2)
                ax.annotate("0" if key == "rel_comm" else "≈ 0", (FLOOR, yi), textcoords="offset points",
                            xytext=(10, -5), fontsize=13, color=INK2)
                continue
            ax.hlines(yi, FLOOR, mm, color=col, lw=5, alpha=0.35)
            ax.errorbar([mm], [yi], xerr=[[min(hh, mm - FLOOR)], [hh]], fmt=mk, color=col, ms=ms, mec=SURFACE,
                        mew=1.2, ecolor=col, elinewidth=2)
            ax.annotate(f"{mm:.2f}×", (mm + hh, yi), textcoords="offset points", xytext=(8, -5), fontsize=12,
                        color=INK2)
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(FLOOR * 0.7, None)
        ax.set_title(title)
        ax.set_xlabel("Relative to retrain (log)")
        ax.grid(axis="y", visible=False)
        separators(ax, methods, y)
    axes[0].set_yticks(y, [spec(m)[0] for m in methods])
    save(fig, dest, "fig21_cost", figs)
    notes["fig21"] = out


def fig22_single(recs, dest, figs, notes, main):
    methods = by_group([m for m in (main, "sparse1", "server", "fedrecover", "federaser", "naive", "original",
                                    "oracle") if has(recs, m)])
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.62 * len(methods) + 2.4), sharey=True)
    forest(axes, recs, methods, [(lambda r, m: absM(r, m, "mia_gap"), MIA_GAP, False),
                                 (lambda r, m: absM(r, m, "d_acc_target"), ACC_GAP, False),
                                 (lambda r, m: max(M(r, m, "kl"), 1e-6), "KL divergence", True)])
    for ax in axes:
        ax.set_xlabel(DIST)
    grouped_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    save(fig, dest, "fig22_single_shot", figs)
    notes["fig22"] = {m: dict(mia=mean_ci([absM(r, m, "mia_gap") for r in recs]),
                              dacc=mean_ci([absM(r, m, "d_acc_target") for r in recs])) for m in methods}


def fig23_finetune(recs, dest, figs, notes, main):
    methods = by_group([m for m in ("sparse_ft", "server_ft", "naive_ft", "ft_only", "oracle_long") if has(recs, m)])
    if len(methods) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.7 * len(methods) + 2.4), sharey=True)
    forest(axes, recs, methods, [(lambda r, m: absM(r, m, "mia_gap"), MIA_GAP, False),
                                 (lambda r, m: absM(r, m, "d_acc_target"), ACC_GAP, False),
                                 (lambda r, m: M(r, m, "eps"), "Parameter distance (ε)", False)])
    for ax in axes:
        ax.set_xlabel("Distance to retrain T+R (lower is better)")
    grouped_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    save(fig, dest, "fig23_finetune", figs)


def fig24_pareto(recs, dest, figs, notes, main):
    methods = by_group([m for m in (main, "sparse_ft", "rule_cal", "fedrecover", "federaser", "naive_ft", "ft_only",
                                    "naive") if has(recs, m)])
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.4))
    for ax, key, ylabel in ((axes[0], "d_acc_target", ACC_GAP), (axes[1], "mia_gap", MIA_GAP)):
        for m in methods:
            lab, col, mk = spec(m)
            xs = clean([M(r, m, "rel_seconds") for r in recs])
            ys = clean([absM(r, m, key) for r in recs])
            if not xs or not ys:
                continue
            x = max(float(np.mean(xs)), FLOOR)
            yv, yh, _ = mean_ci(ys)
            yv = max(yv, FLOOR)
            lo = max(yv - yh, FLOOR)
            ax.errorbar([x], [yv], yerr=[[yv - lo], [yh]], fmt=mk, color=col, ms=17 if mk == "*" else 12,
                        mec=SURFACE, mew=1.2, ecolor=col, elinewidth=1.8, zorder=3)
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.text(0.94, 0.5, "retrain", transform=ax.get_xaxis_transform(), color=INK2, fontsize=13, rotation=90,
                ha="right", va="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time relative to retrain (log)")
        ax.set_ylabel(ylabel + " (log)")
    grouped_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    save(fig, dest, "fig24_pareto", figs)


def fig25_clients(recs, dest, figs, notes, main):
    ks = sorted({r["k"] for r in recs})
    if len(ks) < 2:
        return
    by = {k: [r for r in recs if r["k"] == k] for k in ks}
    # (a) permeation intensity per client
    fig, ax = plt.subplots(figsize=(10, 6))
    ms = [mean_ci([r["indices_true"]["P_true"] for r in by[k]]) for k in ks]
    ax.bar(ks, [m[0] for m in ms], yerr=[m[1] for m in ms], color=INK2, edgecolor=SURFACE, lw=1.5,
           error_kw=dict(ecolor=INK, lw=1.2))
    ax.set_ylabel("Permeation intensity P_k")
    ax.set_xlabel("Removed client")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.grid(axis="x", visible=False)
    save(fig, dest, "fig25a_permeation_by_client", figs)
    # (b) alignment per client: ours vs naive
    fig, ax = plt.subplots(figsize=(10, 6))
    for n, dx in ((main, 0.15), ("naive", -0.15)):
        lab, col, mk = spec(n)
        ms = [mean_ci([cosT(r, n) for r in by[k]]) for k in ks]
        ax.errorbar(np.array(ks) + dx, [m[0] for m in ms], yerr=[m[1] for m in ms], fmt=mk, color=col, ms=11,
                    mec=SURFACE, mew=1.2, ecolor=col, elinewidth=2, ls="none", label=lab)
    ax.set_ylabel("Alignment (cosine)")
    ax.set_xlabel("Removed client")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, dest, "fig25b_alignment_by_client", figs)
    # (c) decision of the rule per client
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(ks))
    for cat in ("direct", "direct_ft", "fallback"):
        cnt = np.array([sum(r["decision_cal"] == cat for r in by[k]) for k in ks], dtype=float)
        if not cnt.any():
            continue
        col, _, lab = STATUS[cat]
        ax.bar(ks, cnt, bottom=bottom, color=col, edgecolor=SURFACE, lw=2, label=lab)
        bottom += cnt
    ax.set_ylabel("Number of removals")
    ax.set_xlabel("Removed client")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, dest, "fig25c_decision_by_client", figs)
    notes["fig25"] = dict(n_clients=len(ks), n=len(recs),
                          counts={c: sum(r["decision_cal"] == c for r in recs) for c in STATUS})


def _decision_scatter(ax, recs, xfn, yfn):
    for cat, (col, mk, lab) in STATUS.items():
        pts = [(xfn(r), yfn(r)) for r in recs if r["decision_cal"] == cat]
        pts = [p for p in pts if finite(p[0]) and finite(p[1])]
        if pts:
            ax.plot(*zip(*pts), mk, color=col, mec=SURFACE, mew=1.0, ms=10, ls="none", alpha=0.9)


def fig26_indices(recs, dest, figs, notes, main):
    cal = recs[0]["thresholds_cal"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    dacc = lambda r: absM(r, main, "d_acc_target")  # noqa: E731
    ax = axes[0]
    xf, yf = (lambda r: r["indices_true"]["rho_true"]), (lambda r: r["geometry"][main]["rho"])
    _decision_scatter(ax, recs, xf, yf)
    xs, ys = [xf(r) for r in recs], [yf(r) for r in recs]
    pts = clean(xs + ys)
    if pts:
        lo, hi = min(pts) * 0.97, max(pts) * 1.03
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls="--")
    r1, n1 = pearson(xs, ys)
    ax.set_title(f"r = {r1:.2f}", fontweight="normal")
    ax.set_xlabel("True permeation ρ")
    ax.set_ylabel("Estimated permeation ρ̂")
    ax = axes[1]
    _decision_scatter(ax, recs, lambda r: max(r["indices"]["nu"], 1e-3), dacc)
    if math.isfinite(cal["nu_green"]):
        ax.axvline(cal["nu_green"], color=INK, lw=1.6, ls="--")
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    r2, _ = pearson([math.log(max(r["indices"]["nu"], 1e-3)) for r in recs], [dacc(r) for r in recs])
    ax.set_title(f"r = {r2:.2f}", fontweight="normal")
    ax.set_xlabel("Index ν (before removal)")
    ax.set_ylabel(ACC_GAP + ", direct")
    ax = axes[2]
    _decision_scatter(ax, recs, lambda r: r["indices"]["P_k"], dacc)
    if math.isfinite(cal["P_green"]):
        ax.axvline(cal["P_green"], color=INK, lw=1.6, ls="--")
    r3, _ = pearson([r["indices"]["P_k"] for r in recs], [dacc(r) for r in recs])
    ax.set_title(f"r = {r3:.2f}", fontweight="normal")
    ax.set_xlabel("Index P̂_k (before removal)")
    ax.set_ylabel(ACC_GAP + ", direct")
    used = {r["decision_cal"] for r in recs}
    handles = [Line2D([], [], marker=mk, color=col, ls="none", ms=11, label=lab)
               for c, (col, mk, lab) in STATUS.items() if c in used]
    handles.append(Line2D([], [], color=INK, lw=1.6, ls="--", label="Decision threshold"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False)
    save(fig, dest, "fig26_index_validation", figs)
    notes["fig26"] = dict(r_rho=r1, n=n1, r_nu=r2, r_P=r3)


def strategies(main):
    return [(main, BLUE, None), ("sparse_ft", AQUA, None), ("rule_cal", BLUE, "//"), ("naive_ft", YELLOW, None)]


def fig27_rule(recs, dest, figs, notes, main):
    if not has(recs, "rule_cal"):
        return
    G = groups(recs)
    S = [s for s in strategies(main) if has(recs, s[0])]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))
    width = 0.8 / len(S)
    res = {}
    for ax, (key, ylabel) in zip(axes, (("d_acc_target", ACC_GAP), ("mia_gap", MIA_GAP),
                                       ("rel_seconds", "Time relative to retrain"))):
        for j, (m, col, hatch) in enumerate(S):
            xs, ms, hs = [], [], []
            for g, (gname, members) in enumerate(G):
                fn = (lambda r: M(r, m, key)) if key == "rel_seconds" else (lambda r: absM(r, m, key))
                mm, hh, n = mean_ci([fn(r) for r in members])
                if n:
                    xs.append(g - 0.4 + width * (j + 0.5))
                    ms.append(mm)
                    hs.append(hh)
                    res.setdefault(m, {}).setdefault(gname, {})[key] = (mm, hh)
            ax.bar(xs, ms, width=width * 0.94, color=col if hatch is None else SURFACE,
                   edgecolor=col if hatch else SURFACE, hatch=hatch, lw=1.8, yerr=hs,
                   error_kw=dict(ecolor=INK2, lw=1.2))
        ax.set_xticks(range(len(G)), [g for g, _ in G])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        if key == "rel_seconds":
            ax.axhline(1, color=INK, lw=1.2, ls="--")
            ax.text(0.5, 1.0, "retrain", transform=ax.get_yaxis_transform(), ha="center", va="bottom", color=INK2,
                    fontsize=13)
    handles = [Patch(facecolor=col if hatch is None else SURFACE, edgecolor=col, hatch=hatch, lw=1.8,
                     label=spec(m)[0]) for m, col, hatch in S]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(S), frameon=False)
    save(fig, dest, "fig27_decision_rule", figs)
    notes["fig27"] = res


def fig28_sensitivity(recs, dest, figs, notes, main):
    if not has(recs, "sparse_ft"):
        return
    scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    rows = []
    for s in scales:
        out = [rule_outcome(r, s, main) for r in recs]
        rows.append((s, mean_ci([o[0] for o in out]), mean_ci([o[1] for o in out]),
                     float(np.mean([o[0] > FAIL for o in out])), float(np.mean([o[2] == "direct" for o in out]))))
    ax = axes[0]
    ax.plot([r[2][0] for r in rows], [r[1][0] for r in rows], color=AXIS, lw=1.6, zorder=1)
    merged = {}
    for s_, gap, cost, fail, direct in rows:
        merged.setdefault((round(cost[0], 4), round(gap[0], 5)), []).append((s_, gap, cost))
    for q, (_, items) in enumerate(sorted(merged.items())):
        used = any(it[0] == 1.0 for it in items)
        col = BLUE if used else ramp(10)
        gap, cost = items[0][1], items[0][2]
        ax.errorbar([cost[0]], [gap[0]], yerr=[gap[1]], fmt="o", color=col, ms=13 if used else 10, mec=SURFACE,
                    mew=1.2, ecolor=col, elinewidth=2, zorder=3)
        sc = [it[0] for it in items]
        lab = f"×{sc[0]:g}" if len(sc) == 1 else f"×{min(sc):g} to ×{max(sc):g}"
        ax.annotate(lab + (" (used)" if used else ""), (cost[0], gap[0]), textcoords="offset points",
                    xytext=(10, 10 if q % 2 else -22), fontsize=13, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_xlabel("Time relative to retrain")
    ax.set_ylabel(ACC_GAP)
    ax.set_title("Threshold scaled by a factor")
    ax = axes[1]
    xs = np.arange(len(scales))
    ax.bar(xs - 0.2, [r[3] for r in rows], width=0.38, color=STATUS["fallback"][0], edgecolor=SURFACE, lw=1.5,
           label=f"Failed removals (gap > {FAIL:g})")
    ax.bar(xs + 0.2, [r[4] for r in rows], width=0.38, color=STATUS["direct"][0], edgecolor=SURFACE, lw=1.5,
           label="Removed directly")
    ax.set_xticks(xs, [f"×{s:g}" for s in scales])
    ax.set_xlabel("Threshold scale")
    ax.set_ylabel("Fraction of removals")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    ax.grid(axis="x", visible=False)
    save(fig, dest, "fig28_threshold_sensitivity", figs)
    notes["fig28"] = rows


def fig29_headline(recs, dest, figs, notes, main):
    methods = by_group([m for m in (main, "sparse_ft", "rule_cal", "fedrecover", "federaser", "naive_ft", "ft_only",
                                    "naive") if has(recs, m)])
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.62 * len(methods) + 2.4), sharey=True)
    forest(axes, recs, methods, [(lambda r, m: absM(r, m, "d_acc_target"), ACC_GAP, False),
                                 (lambda r, m: absM(r, m, "mia_gap"), MIA_GAP, False),
                                 (lambda r, m: M(r, m, "rel_seconds"), "Time relative to retrain", True, FLOOR)])
    axes[2].axvline(1, color=INK, lw=1.2, ls="--")
    for ax in axes[:2]:
        ax.set_xlabel(DIST)
    axes[2].set_xlabel("Relative cost (log)")
    grouped_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    save(fig, dest, "fig29_headline", figs)


def fig30_ablation(recs, dest, figs, notes, main):
    if not recs[0].get("ablation"):
        return
    wins = sorted({a["window"] for a in recs[0]["ablation"]})
    fig, ax = plt.subplots(figsize=(10, 6.2))
    xs = np.arange(len(wins))
    res = {}
    handles = []
    for j, (comp, hatch, lab) in enumerate((("hutch", None, "Server-only, residual curvature"),
                                            ("identity", "//", "Server-only, no residual curvature"))):
        ms = [mean_ci([a["cos_T"] for r in recs for a in r["ablation"] if a["window"] == w and a["complement"] == comp])
              for w in wins]
        res[comp] = ms
        ax.bar(xs + (j - 0.5) * 0.39, [m[0] for m in ms], width=0.37, yerr=[m[1] for m in ms],
               color=VIOLET if hatch is None else SURFACE, edgecolor=VIOLET, hatch=hatch, lw=1.8,
               error_kw=dict(ecolor=INK2, lw=1.2))
        handles.append(Patch(facecolor=VIOLET if hatch is None else SURFACE, edgecolor=VIOLET, hatch=hatch, lw=1.8,
                             label=lab))
    for n, ls in ((main, "-"), ("sparse1", ":"), ("naive", "--")):
        if not has(recs, n):
            continue
        lab, col, _ = spec(n)
        mm, _, _ = mean_ci([cosT(r, n) for r in recs])
        ax.axhline(mm, color=col, lw=2, ls=ls)
        handles.append(Line2D([], [], color=col, lw=2, ls=ls, label=lab))
    ax.set_xticks(xs, ["isotropic" if w == 0 else f"{w} pairs" for w in wins])
    ax.set_xlabel("Secant window (server-only)")
    ax.set_ylabel("Alignment (cosine)")
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    ax.grid(axis="x", visible=False)
    save(fig, dest, "fig30_server_ablation", figs)
    notes["fig30"] = res


def fig31_amplification(recs, dest, figs, notes, main):
    names = [n for n in ("sparse1", main) if n in recs[0]["geometry"]]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    out = {}
    for ax, key, tkey, xlabel, ylabel in ((axes[0], "log_amp", "log_amp_true", "True amplification ln A",
                                           "Estimated ln Â"),
                                          (axes[1], "angle_rad", "angle_true", "True angle (deg)",
                                           "Estimated angle (deg)")):
        allv = []
        for n in names:
            lab, col, mk = spec(n)
            f = (180 / math.pi) if key == "angle_rad" else 1.0
            xs = [r["indices_true"][tkey] * f for r in recs]
            ys = [r["geometry"][n][key] * f for r in recs]
            ax.plot(xs, ys, mk, color=col, mec=SURFACE, mew=1.0, ms=9, ls="none", alpha=0.85)
            out.setdefault(n, {})[key] = float(np.nanmean(np.array(ys) - np.array(xs)))
            allv += clean(xs + ys)
        if allv:
            lo, hi = min(allv), max(allv)
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, lw=1.2, ls="--")
        if key == "log_amp":
            ax.axhline(0, color=ORANGE, lw=1.6, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    handles = [Line2D([], [], marker=spec(n)[2], color=spec(n)[1], ls="none", ms=11, label=spec(n)[0]) for n in names]
    handles += [Line2D([], [], color=ORANGE, lw=1.6, ls="--", label="Naive subtraction"),
                Line2D([], [], color=INK, lw=1.2, ls="--", label="Perfect estimate")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False)
    save(fig, dest, "fig31_amplification", figs)
    notes["fig31"] = out


# ----------------------------------------------------------------------------- tables and captions
TABLE_METHODS = ["sparse10", "sparse5", "sparse3", "sparse2", "sparse1", "sparse_ft", "rule_cal", "server",
                 "server_ft", "nonexp", "federaser", "fedrecover", "naive", "naive_ft", "ft_only", "original",
                 "oracle", "oracle_long"]


def tables(recs, dest, main):
    comm = any("comm_rounds" in r["methods"].get(main, {}) for r in recs)
    header = ["Group", "Method", "Ref.", "Alignment (cos)", "ε", "Test acc.", "Acc. gap D_k", "MIA gap", "KL",
              "Time / retrain", "Client comp. / retrain"] + (["Rounds online"] if comm else [])
    rows = []
    for m in TABLE_METHODS:
        if not has(recs, m):
            continue
        ref = "T+R" if (m.endswith("_ft") or m in ("ft_only", "oracle_long")) else "T"
        c = mean_sd([cosT(r, m) for r in recs]) if f"cos_{m}" in recs[0]["trajectory"][-1] else (
            float("nan"), float("nan"), 0)
        v = {k: mean_sd([M(r, m, k) for r in recs]) for k in ("eps", "test_acc", "d_acc_target", "mia_gap", "kl",
                                                            "rel_seconds", "rel_client", "comm_rounds")}
        rows.append([group_of(m), spec(m)[0], ref, fmt(*c[:2]), fmt(*v["eps"][:2]), fmt(*v["test_acc"][:2]),
                     fmt(*v["d_acc_target"][:2]), fmt(*v["mia_gap"][:2]), fmt(*v["kl"][:2]),
                     fmt(*v["rel_seconds"][:2]), fmt(*v["rel_client"][:2])]
                    + ([f"{v['comm_rounds'][0]:.1f}"] if comm else []))
    write_table(dest, "table_methods", f"Every method against retraining (mean ± sd over {len(recs)} removals)",
                header, rows)

    sched = sorted({int(n[6:]) for r in recs for n in r["methods"] if is_sched(n)})
    rows = []
    for name in [f"sparse{m}" for m in sched] + [n for n in ("server", "naive") if has(recs, n)]:
        calls = f"{mean_sd([r['jvp_calls'][name] for r in recs])[0]:.0f}" if is_sched(name) else "0"
        rows.append([spec(name)[0], calls, fmt(*mean_sd([cosT(r, name) for r in recs])[:2]),
                     fmt(*mean_sd([errT(r, name) for r in recs])[:2]),
                     fmt(*mean_sd([absM(r, name, "d_acc_target") for r in recs])[:2]),
                     fmt(*mean_sd([absM(r, name, "mia_gap") for r in recs])[:2]),
                     fmt(*mean_sd([M(r, name, "rel_seconds") for r in recs])[:2])])
    write_table(dest, "table_schedules", "Exact transport every m rounds (mean ± sd)",
                ["Method", "Rounds with JVP", "Alignment (cos)", "Relative error", "Acc. gap D_k (abs.)",
                 "MIA gap (abs.)", "Time / retrain"], rows)

    rows = []
    for k in sorted({r["k"] for r in recs}):
        mem = [r for r in recs if r["k"] == k]
        cnt = {c: sum(r["decision_cal"] == c for r in mem) for c in STATUS}
        rows.append([f"{k}*" if any(r["calib"] for r in mem) else str(k), str(len(mem)),
                     fmt(*mean_sd([r["indices_true"]["P_true"] for r in mem])[:2]),
                     fmt(*mean_sd([r["indices"]["P_k"] for r in mem])[:2]),
                     fmt(*mean_sd([r["indices"]["nu"] for r in mem])[:2]),
                     fmt(*mean_sd([cosT(r, "naive") for r in mem])[:2]), fmt(*mean_sd([cosT(r, main) for r in mem])[:2]),
                     fmt(*mean_sd([absM(r, main, "d_acc_target") for r in mem])[:2]),
                     f"{cnt['direct']} / {cnt['direct_ft']}"])
    write_table(dest, "table_clients", "Every client as target (mean ± sd over runs; * = used to calibrate the rule)",
                ["Client", "n", "P_k (true)", "P̂_k", "ν", "Alignment, naive", "Alignment, ours",
                 "Acc. gap D_k, ours (abs.)", "Rule: direct / + FT"], rows)

    rows = []
    for gname, members in groups(recs):
        for m in [s[0] for s in strategies(main)] + ["fedrecover"]:
            if not has(members, m):
                continue
            g = [absM(r, m, "d_acc_target") for r in members]
            rows.append([gname, spec(m)[0], fmt(*mean_sd(g)[:2]), fmt(*mean_sd([absM(r, m, "mia_gap") for r in members])[:2]),
                         fmt(*mean_sd([M(r, m, "rel_seconds") for r in members])[:2]),
                         f"{100 * np.mean([x > FAIL for x in clean(g)]):.0f}%"])
        rows.append([gname, "Retrain", "0", "0", "1", "0%"])
    write_table(dest, "table_rule", f"Decision rule against fixed strategies (failure = accuracy gap > {FAIL:g})",
                ["Clients", "Method", "Acc. gap D_k (abs.)", "MIA gap (abs.)", "Time / retrain", "Failures"], rows)


def captions(recs, notes, dest, figs, main):
    """captions with the measured numbers."""
    n, runs = len(recs), len({r["run"] for r in recs})

    def mc(vals, d=3):
        m_, h_, k_ = mean_ci(vals)
        return f"{m_:.{d}f} ± {h_:.{d}f}" if k_ else "n/a"

    def avail(*names):
        return [x for x in names if has(recs, x)]

    lab = lambda x: spec(x)[0]  # noqa: E731
    cos_ = lambda x: mc([cosT(r, x) for r in recs])  # noqa: E731
    rel = lambda x, key="rel_seconds": mc([M(r, x, key) for r in recs], 2)  # noqa: E731
    dacc = lambda x: mc([absM(r, x, "d_acc_target") for r in recs])  # noqa: E731
    mia = lambda x: mc([absM(r, x, "mia_gap") for r in recs])  # noqa: E731
    cal = notes.get("calibration", {})
    tc = cal.get("thresholds", {})
    used = ", ".join(f"{s} ≤ {tc[key]:.3g}" for key, s in (("nu_green", "ν"), ("P_green", "P̂_k"),
                                                          ("amp_green", "ln Â")) if math.isfinite(tc.get(key, math.inf)))
    C = {}
    C["fig19_traceability"] = (f"Tracking the influence of the removed client over the rounds (mean and 95% CI over "
                               f"{n} removals, {runs} runs). Alignment = cos(Î(t), I(t)); relative error = "
                               f"‖Î(t) − I(t)‖ / ‖I(t)‖. At round T: " + "; ".join(
                                   f"{lab(x)} {cos_(x)}" for x in avail(main, "sparse1", "server", "naive")) + ".")
    sched = sorted({int(x[6:]) for x in recs[0]["methods"] if is_sched(x)})
    C["fig20_cost_quality_tradeoff"] = ("Ours with the exact transport requested every m rounds (identity in "
                                        "between): cost against alignment and against the accuracy gap on D_k. " +
                                        "; ".join(f"m = {m}: {rel(f'sparse{m}')}× retrain, alignment "
                                                  f"{cos_(f'sparse{m}')}, gap {dacc(f'sparse{m}')}" for m in sched) + ".")
    C["fig21_cost"] = ("Cost relative to retraining, in the same process: time, client computation (SGD-step "
                       "equivalents) and rounds with clients online. Time: " + "; ".join(
                           f"{lab(x)} {rel(x)}×" for x in avail(main, "sparse1", "sparse_ft", "rule_cal", "fedrecover",
                                                                "federaser", "naive_ft")) + ".")
    C["fig22_single_shot"] = ("Removal without fine-tuning, against retraining (absolute gaps). Accuracy gap on D_k: "
                              + "; ".join(f"{lab(x)} {dacc(x)}" for x in avail(main, "fedrecover", "federaser",
                                                                           "sparse1", "naive")) +
                              ". MIA gap: " + "; ".join(f"{lab(x)} {mia(x)}" for x in avail(main, "fedrecover",
                                                                                     "naive")) + ".")
    C["fig23_finetune"] = ("Removal followed by fine-tuning (R rounds without the removed client), against retraining "
                           "for T+R rounds. Accuracy gap on D_k: " + "; ".join(
                               f"{lab(x)} {dacc(x)}" for x in avail("sparse_ft", "naive_ft", "ft_only")) + ".")
    C["fig24_pareto"] = ("Cost against distance to retraining (log–log; lower-left is better). Dashed line: cost of "
                         "retraining.")
    C["fig25a_permeation_by_client"] = f"True permeation intensity of each client (mean and 95% CI over {runs} runs)."
    C["fig25b_alignment_by_client"] = "Alignment at round T for each removed client: ours against naive subtraction."
    cnt = notes.get("fig25", {}).get("counts", {})
    C["fig25c_decision_by_client"] = (f"Decision of the rule before removing, per client (direct "
                                      f"{cnt.get('direct', 0)}, with fine-tuning {cnt.get('direct_ft', 0)}).")
    f26 = notes.get("fig26", {})
    C["fig26_index_validation"] = (f"Indices against what retraining reveals: estimated against true permeation "
                                   f"(r = {f26.get('r_rho', float('nan')):.2f}); ν and P̂_k, computed before removal, "
                                   f"against the accuracy gap of the direct removal (r = {f26.get('r_nu', float('nan')):.2f}"
                                   f" and {f26.get('r_P', float('nan')):.2f}). Dashed: decision threshold ({used or 'none'}).")
    parts = []
    for gname, members in groups(recs):
        parts.append(f"{gname}: rule {mc([absM(r, 'rule_cal', 'd_acc_target') for r in members])} at "
                     f"{mc([M(r, 'rule_cal', 'rel_seconds') for r in members], 2)}× retrain, "
                     f"{100 * np.mean([absM(r, 'rule_cal', 'd_acc_target') > FAIL for r in members]):.0f}% failures; "
                     f"always direct {mc([absM(r, main, 'd_acc_target') for r in members])}, "
                     f"{100 * np.mean([absM(r, main, 'd_acc_target') > FAIL for r in members]):.0f}% failures")
    origin = ("comes from CIFAR-10 and is applied without recalibration"
              if cal.get("calib_clients") == "CIFAR-10" else
              f"was calibrated on clients {cal.get('calib_clients', '')}; held-out clients were never used to set it")
    C["fig27_decision_rule"] = (f"Decision rule against fixed strategies (failure = accuracy gap > {FAIL:g}). The "
                                f"threshold ({used or 'none'}) {origin}. " + "; ".join(parts) + ".")
    rows = notes.get("fig28", [])
    one = [r for r in rows if r[0] == 1.0]
    C["fig28_threshold_sensitivity"] = ("Decision threshold scaled by a common factor. "
                                        + (f"At ×1: accuracy gap {one[0][1][0]:.3f}, {one[0][2][0]:.2f}× retrain, "
                                           f"{100 * one[0][3]:.0f}% failures, {100 * one[0][4]:.0f}% removed directly."
                                           if one else ""))
    C["fig29_headline"] = ("Summary against retraining: accuracy gap on D_k, MIA gap and time (geometric mean). "
                           "Ours + FT and Naive + FT are compared with retraining for T+R rounds.")
    f30 = notes.get("fig30", {})
    if f30:
        vals = [m_[0] for ms in f30.values() for m_ in ms if finite(m_[0])]
        C["fig30_server_ablation"] = (f"Server-only transport (no client work): alignment between {min(vals):.3f} and "
                                      f"{max(vals):.3f} across secant windows; naive subtraction {cos_('naive')}; "
                                      f"ours (m = 3) {cos_(main)}.")
    f31 = notes.get("fig31", {})
    C["fig31_amplification"] = ("Amplification ln A = ln(‖I‖/‖S‖) and angle between I and S (S = naive sum), "
                                "estimated against true. Mean bias: " + "; ".join(
                                    f"{lab(x)} ln A {v.get('log_amp', float('nan')):+.2f}, "
                                    f"θ {v.get('angle_rad', float('nan')):+.1f}°" for x, v in f31.items()) + ".")
    lines = ["# Captions (numbers filled from the results)", "", f"Removals: {n} from {runs} runs.", ""]
    for f in figs:
        lines += [f"**{f}** — {C.get(f, '')}", ""]
    with open(os.path.join(dest, "captions.md"), "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--dest")
    ap.add_argument("--sub", default="phase4", help="subpasta dos resultados em cada execução (phase4 ou unlearn)")
    ap.add_argument("--fixed-nu", type=float, help="usa este limiar de nu na regra, sem calibrar (ex.: o do CIFAR)")
    a = ap.parse_args()
    recs = load(a.out, a.runs, a.sub)
    if not recs:
        raise SystemExit(f"nenhum {a.sub}/k*.json encontrado")
    dest = a.dest or os.path.join(a.out, "phase4_figs")
    os.makedirs(dest, exist_ok=True)
    for pat in STALE:
        for f in glob.glob(os.path.join(dest, pat)):
            os.remove(f)
    main_ = recs[0]["main"]
    schedules = sorted({int(n[6:]) for n in recs[0]["methods"] if is_sched(n)})
    figs, notes = [], {}
    if a.fixed_nu is not None:  # limiar trazido de outro conjunto de dados: todas as remoções ficam fora da amostra
        for r in recs:
            r["calib"] = False
        thr_cal = rule_thresholds(dict(nu_green=a.fixed_nu, P_green=math.inf, amp_green=math.inf))
        info = dict(calibrated_on=f"fixed threshold nu <= {a.fixed_nu:.3g} (from CIFAR-10)", calib_clients="CIFAR-10")
    else:
        calib = [r for r in recs if r["calib"]]
        thr_cal, info = calibrate(calib or recs, main_)
        info["calib_clients"] = " ".join(str(k) for k in sorted({r["k"] for r in (calib or recs)}))
    for r in recs:
        r["thresholds_cal"] = thr_cal
        r["decision_cal"] = add_rule(r, thr_cal, main_, "rule_cal")
    notes["calibration"] = dict(info, thresholds=thr_cal)
    with open(os.path.join(dest, "thresholds_calibrated.json"), "w") as fh:
        json.dump(dict(info, thresholds={k: (v if math.isfinite(v) else None) for k, v in thr_cal.items()}), fh,
                  indent=1)
    for fn in (fig19_traceability, fig21_cost, fig22_single, fig23_finetune, fig24_pareto, fig25_clients,
               fig26_indices, fig27_rule, fig28_sensitivity, fig29_headline, fig30_ablation, fig31_amplification):
        fn(recs, dest, figs, notes, main_)
        if fn is fig19_traceability:
            fig20_tradeoff(recs, dest, figs, notes, main_, schedules)
    figs.sort()
    tables(recs, dest, main_)
    captions(recs, notes, dest, figs, main_)
    print(f"[figures] {len(recs)} remoções de {len({r['run'] for r in recs})} execuções -> {dest}")
    for f in figs:
        print("  ", f)


if __name__ == "__main__":
    main()
