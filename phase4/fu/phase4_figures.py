"""
phase4_figures.py — Phase 4 figures (en-US, 16 pt axes), tables and captions, from <run>/phase4/k*.json.

Story: (19) where the cheap estimates track the true influence, (20) the cost–quality curve of the sparse exact
transport, (21) cost of every method against retraining, (22–23) functional unlearning without and with
fine-tuning, (24) Pareto front, (25) sweep over every client as target, (26) the indices that predict when the
direct removal is safe, (27–28) the decision rule and its threshold sensitivity, (29) headline, (30) server-only
ablation, (31) amplification: why sparse transport over-subtracts less.

Usage:
  python phase4_figures.py --out /mnt/d/ful_runs_p3                  # every run with phase4/k*.json
  python phase4_figures.py --out /mnt/d/ful_runs_p3 --runs p01 p02
Outputs (default <out>/phase4_figs/): figNN_*.pdf / .png, table_p4_*.{csv,md,tex}, captions_p4.md
"""
import argparse
import glob
import math
import os

import numpy as np

import paper_figures as pf  # same style (rcParams), statistics and table writer as the Phase 3 figures
from paper_figures import (AXIS, INK, INK2, MUTED, SURFACE, WIDE_FIG, clean, finite, fmt, jload, mean_ci,
                           mean_sd, pearson, save, write_table)

plt = pf.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# validated categorical palette, fixed order; sequential blue ramp (ordinal steps 250–650) for the schedule m
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                           "#008300", "#6250d6", "#e34948")
RAMP = {1: "#104281", 2: "#1c5cab", 3: "#2a78d6", 5: "#5598e7", 10: "#86b6ef"}
STATUS = {"direct": ("#0ca30c", "o", "Direct removal"), "direct_ft": ("#fab219", "^", "Removal + fine-tuning"),
          "fallback": ("#d03b3b", "X", "Fallback")}
FLOOR = 1e-3  # log-scale floor for costs that are ~0 (server arithmetic only)
LOGFLOOR = 1e-4  # floor of the log panels of the forest plots (geometric means)
FAIL = 0.05   # |Δ acc. on D_k| above this counts as a failed removal


def ramp(m):
    return RAMP.get(m, min(RAMP.items(), key=lambda kv: abs(math.log(kv[0]) - math.log(m)))[1])


def spec(name, main):
    """label, color, marker, hatch"""
    if name.startswith("sparse") and name[6:].isdigit():
        m = int(name[6:])
        if m == 1:
            return "Exact JVP every round", RAMP[1], "s", None
        lab = f"Sparse exact transport, m = {m}" + (" (ours)" if name == main else "")
        return lab, ramp(m), "o", None
    S = {"original": ("No unlearning", MUTED, "v", None), "naive": ("Naive subtraction", ORANGE, "D", None),
         "server": ("Server-only transport", VIOLET, "P", None),
         "nonexp": ("Exact JVP, rotation only", INK2, "s", None),
         "flower": ("Exact JVP, 3 directions (Phase 3)", INK2, "s", None),
         "sparse_ft": ("Sparse + FT (ours)", AQUA, "o", None), "naive_ft": ("Naive + FT", YELLOW, "D", None),
         "ft_only": ("Fine-tuning only", MAGENTA, "v", None), "server_ft": ("Server-only + FT", VIOLET, "P", "//"),
         "federaser": ("FedEraser", RED, "^", None), "fedrecover": ("FedRecover", GREEN, "h", None),
         "rule": ("Decision rule (ours)", BLUE, "*", "//"), "oracle": ("Retrain (oracle)", INK, "*", None),
         "oracle_long": ("Retrain T+R (oracle)", INK, "*", None)}
    return S[name]


# ----------------------------------------------------------------------------- loading
def dev_targets(out, run):
    for p in (os.path.join(out, run, "targets.txt"), os.path.join(out, "targets.txt")):
        if os.path.exists(p):
            return {int(x) for x in open(p).read().split()}
    return set()


def load(out, runs=None):
    recs = []
    for d in sorted(os.listdir(out)):
        if runs and d not in runs:
            continue
        files = sorted(glob.glob(os.path.join(out, d, "phase4", "k*.json")))
        dev = dev_targets(out, d)
        for f in files:
            r = jload(f)
            r["dev"] = r["k"] in dev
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
    dev = [r for r in recs if r["dev"]]
    new = [r for r in recs if not r["dev"]]
    g = []
    if dev and new:
        g = [("Phase-3 clients", dev), ("New clients", new)]
    return g + [("All removals", recs)]


def forest(axes, recs, methods, cols, main):
    """one row per method, one panel per metric (mean ± 95% CI over removals)."""
    y = np.arange(len(methods))[::-1]
    for ax, col_spec in zip(axes, cols):
        fn, title, log = col_spec[:3]
        lf = col_spec[3] if len(col_spec) > 3 else LOGFLOOR
        for yi, m in zip(y, methods):
            lab, col, mk, _ = spec(m, main)
            vals = clean([fn(r, m) for r in recs])
            if not vals:
                continue
            if log:  # razões e divergências: média geométrica, IC no espaço log
                if max(vals) <= lf:
                    ax.plot([lf], [yi], mk, color=col, ms=11, mfc=SURFACE, mew=2)
                    ax.annotate("≈ 0", (lf, yi), textcoords="offset points", xytext=(10, -5), fontsize=13,
                                color=INK2)
                    continue
                lm, lh, _ = mean_ci([math.log10(max(v, lf)) for v in vals])
                mm, lo, hi = 10 ** lm, 10 ** (lm - lh), 10 ** (lm + lh)
                ax.errorbar([mm], [yi], xerr=[[mm - lo], [hi - mm]], fmt=mk, color=col, ms=16 if mk == "*" else 11,
                            mec=SURFACE, mew=1.2, ecolor=col, elinewidth=2.2)
                continue
            mm, hh, _ = mean_ci(vals)
            ax.errorbar([mm], [yi], xerr=[[hh], [hh]], fmt=mk, color=col, ms=16 if mk == "*" else 11, mec=SURFACE,
                        mew=1.2, ecolor=col, elinewidth=2.2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        if log:
            ax.set_xscale("log")
        else:
            ax.axvline(0, color=INK, lw=1.2)
    axes[0].set_yticks(y, [spec(m, main)[0] for m in methods])


# ----------------------------------------------------------------------------- figures
def fig19_traceability(recs, dest, figs, notes, main):
    names = [n for n in ("naive", "server", main, "sparse1") if f"cos_{n}" in recs[0]["trajectory"][0]]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    for ax, key, ylabel in ((axes[0], "cos", "cos(Î(t), I(t))"), (axes[1], "err", "‖Î(t) − I(t)‖ / ‖I(t)‖")):
        for n in names:
            lab, col, _, _ = spec(n, main)
            b = pf.band([[row.get(f"{key}_{n}", float("nan")) for row in r["trajectory"]] for r in recs])
            if b is None:
                continue
            lo, hi = (np.clip(b[2], -1, 1), np.clip(b[3], -1, 1)) if key == "cos" else (b[2], b[3])
            ax.fill_between(b[0], lo, hi, color=col, alpha=0.14, lw=0)
            ax.plot(b[0], b[1], color=col, ls="--" if n == "naive" else "-", label=lab)
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].axhline(1, color=INK, lw=1, ls=":")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.14), ncol=len(names))
    save(fig, dest, "fig19_traceability", figs)
    notes["fig19"] = {n: mean_ci([cosT(r, n) for r in recs]) for n in names}


def fig20_tradeoff(recs, dest, figs, notes, main, schedules):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), sharex=True)
    panels = ((axes[0], lambda r, n: cosT(r, n), "cos(Î, I) at round T (higher is better)"),
              (axes[1], lambda r, n: absM(r, n, "d_acc_target"), "|Acc. on D_k − retrain| (lower is better)"))
    rows, handles = {}, []
    for ax, fn, ylabel in panels:
        pts = []
        for m in schedules:
            n = f"sparse{m}"
            x, _, nx = mean_ci([M(r, n, "rel_seconds") for r in recs])
            yv, yh, ny = mean_ci([fn(r, n) for r in recs])
            if nx and ny:
                pts.append((x, yv, yh, m))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=AXIS, lw=1.6, zorder=1)
        for x, yv, yh, m in sorted(pts, key=lambda p: p[3]):
            lab = "m = 1 (exact JVP every round)" if m == 1 else f"m = {m}" + (" (ours)" if f"sparse{m}" == main else "")
            h = ax.errorbar([x], [yv], yerr=[yh], fmt="s" if m == 1 else "o", color=ramp(m), ms=12, mec=SURFACE,
                            mew=1.2, ecolor=ramp(m), elinewidth=2, zorder=3, label=lab)
            if ax is axes[0]:
                handles.append(h)
        for n in ("server", "naive"):
            if not has(recs, n):
                continue
            lab, col, mk, _ = spec(n, main)
            x, _, _ = mean_ci([M(r, n, "rel_seconds") for r in recs])
            yv, yh, _ = mean_ci([fn(r, n) for r in recs])
            h = ax.errorbar([max(x, FLOOR)], [yv], yerr=[yh], fmt=mk, color=col, ms=11, mec=SURFACE, mew=1.2,
                            ecolor=col, elinewidth=2, zorder=3, label=lab + (" (≈ 0 s)" if n == "naive" else ""))
            if ax is axes[0]:
                handles.append(h)
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.text(1.06, 0.97, "retrain", transform=ax.get_xaxis_transform(), color=INK2, fontsize=13, va="top")
        ax.set_xscale("log")
        ax.set_xlabel("Wall-clock time relative to retraining")
        ax.set_ylabel(ylabel)
        rows[ylabel] = pts
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False,
               title="Sparse exact transport: exact JVP every m rounds", title_fontsize=13)
    save(fig, dest, "fig20_cost_quality_tradeoff", figs)
    notes["fig20"] = rows


COST_METHODS = ["naive", "server", "sparse10", "sparse5", "sparse3", "sparse2", "sparse1", "flower", "federaser",
                "fedrecover", "sparse_ft", "naive_ft", "ft_only", "rule", "oracle", "oracle_long"]


def fig21_cost(recs, dest, figs, notes, main):
    methods = [m for m in COST_METHODS if has(recs, m)]
    panels = [("rel_seconds", "Wall-clock time"), ("rel_client", "Client computation")]
    if any("rel_comm" in r["methods"].get("naive", {}) for r in recs):
        panels.append(("rel_comm", "Rounds with clients online"))
    fig, axes = plt.subplots(1, len(panels), figsize=(8.2 * len(panels), 0.55 * len(methods) + 2.5), sharey=True)
    y = np.arange(len(methods))[::-1]
    out = {}
    for ax, (key, title) in zip(axes, panels):
        for yi, m in zip(y, methods):
            lab, col, mk, _ = spec(m, main)
            mm, hh, n = mean_ci([M(r, m, key) for r in recs])
            if not n:
                continue
            out.setdefault(m, {})[key] = (mm, hh)
            if mm <= FLOOR:
                ax.plot([FLOOR], [yi], mk, color=col, ms=11, mfc=SURFACE, mew=2)
                ax.annotate("0" if key == "rel_comm" else "≈ 0", (FLOOR, yi), textcoords="offset points",
                            xytext=(10, -5), fontsize=13, color=INK2)
                continue
            ax.hlines(yi, FLOOR, mm, color=col, lw=5, alpha=0.35)
            ax.errorbar([mm], [yi], xerr=[[min(hh, mm - FLOOR)], [hh]], fmt=mk, color=col, ms=11, mec=SURFACE,
                        mew=1.2, ecolor=col, elinewidth=2)
            ax.annotate(f"{mm:.2f}×" if mm < 10 else f"{mm:.0f}×", (mm + hh, yi), textcoords="offset points",
                        xytext=(8, -5), fontsize=12, color=INK2)
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(FLOOR * 0.7, None)
        ax.set_title(title)
        ax.set_xlabel("Relative to retraining (log scale)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [spec(m, main)[0] for m in methods])
    save(fig, dest, "fig21_cost", figs)
    notes["fig21"] = out


def fig22_single(recs, dest, figs, notes, main):
    methods = [m for m in ("original", "naive", "server", main, "sparse1", "federaser", "fedrecover", "oracle")
               if has(recs, m)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.62 * len(methods) + 2.6), sharey=True)
    forest(axes, recs, methods, [(lambda r, m: absM(r, m, "mia_gap"), "|MIA AUC − retrain|", False),
                                 (lambda r, m: absM(r, m, "d_acc_target"), "|Acc. on D_k − retrain|", False),
                                 (lambda r, m: max(M(r, m, "kl"), 1e-6), "KL(retrain ‖ model)", True)], main)
    for ax in axes:
        ax.set_xlabel("Distance to retraining (lower is better)")
    save(fig, dest, "fig22_single_shot", figs)
    notes["fig22"] = {m: dict(mia=mean_ci([absM(r, m, "mia_gap") for r in recs]),
                              dacc=mean_ci([absM(r, m, "d_acc_target") for r in recs]),
                              test=mean_ci([M(r, m, "test_acc") for r in recs])) for m in methods}


def fig23_finetune(recs, dest, figs, notes, main):
    methods = [m for m in ("sparse_ft", "server_ft", "naive_ft", "ft_only", "oracle_long") if has(recs, m)]
    if len(methods) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.7 * len(methods) + 2.6), sharey=True)
    forest(axes, recs, methods, [(lambda r, m: absM(r, m, "mia_gap"), "|MIA AUC − retrain T+R|", False),
                                 (lambda r, m: absM(r, m, "d_acc_target"), "|Acc. on D_k − retrain T+R|", False),
                                 (lambda r, m: M(r, m, "eps"), "ε = ‖w − v_{T+R}‖ / ‖w_T − v_T‖", False)], main)
    for ax in axes:
        ax.set_xlabel("Distance to retraining T+R (lower is better)")
    save(fig, dest, "fig23_finetune", figs)
    notes["fig23"] = {m: dict(mia=mean_ci([absM(r, m, "mia_gap") for r in recs]),
                              dacc=mean_ci([absM(r, m, "d_acc_target") for r in recs]),
                              eps=mean_ci([M(r, m, "eps") for r in recs])) for m in methods}


def fig24_pareto(recs, dest, figs, notes, main):
    methods = [m for m in ("naive", "server", main, "sparse1", "federaser", "fedrecover", "sparse_ft", "naive_ft",
                           "ft_only", "rule") if has(recs, m)]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.6))
    handles = []
    for ax, key, ylabel in ((axes[0], "d_acc_target", "|Acc. on D_k − oracle|"),
                            (axes[1], "mia_gap", "|MIA AUC − oracle|")):
        for m in methods:
            lab, col, mk, _ = spec(m, main)
            xs = clean([M(r, m, "rel_seconds") for r in recs])
            ys = clean([absM(r, m, key) for r in recs])
            if not xs or not ys:
                continue
            x = max(float(np.mean(xs)), FLOOR)
            yv, yh, _ = mean_ci(ys)
            yv = max(yv, FLOOR)
            lo = max(yv - yh, FLOOR)
            h = ax.errorbar([x], [yv], yerr=[[yv - lo], [yh]], fmt=mk, color=col, ms=14 if m in (main, "rule") else 11,
                            mec=SURFACE, mew=1.2, ecolor=col, elinewidth=1.8, zorder=3, label=lab)
            if ax is axes[0]:
                handles.append(h)
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.text(1.06, 0.97, "retrain", transform=ax.get_xaxis_transform(), color=INK2, fontsize=13, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Wall-clock time relative to retraining (log)")
        ax.set_ylabel(ylabel + " (log, lower is better)")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False)
    save(fig, dest, "fig24_pareto", figs)


def fig25_sweep(recs, dest, figs, notes, main):
    ks = sorted({r["k"] for r in recs})
    if len(ks) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    by = {k: [r for r in recs if r["k"] == k] for k in ks}
    devk = {r["k"] for r in recs if r["dev"]}
    ax = axes[0]
    ms = [mean_ci([r["indices_true"]["P_true"] for r in by[k]]) for k in ks]
    ax.bar(ks, [m[0] for m in ms], yerr=[m[1] for m in ms], color=[INK2 if k in devk else AXIS for k in ks],
           edgecolor=SURFACE, lw=1.5, error_kw=dict(ecolor=INK2, lw=1.2))
    ax.set_ylabel("True permeation intensity P_k")
    ax.set_title("How much each client shaped the model")
    ax = axes[1]
    for n, dx in (("naive", -0.15), (main, 0.15)):
        lab, col, mk, _ = spec(n, main)
        ms = [mean_ci([cosT(r, n) for r in by[k]]) for k in ks]
        ax.errorbar(np.array(ks) + dx, [m[0] for m in ms], yerr=[m[1] for m in ms], fmt=mk, color=col, ms=10,
                    mec=SURFACE, mew=1.2, ecolor=col, elinewidth=2, label=lab, ls="none")
    ax.set_ylabel("cos(Î, I) at round T")
    ax.set_title("Traceability for every target")
    ax.legend(loc="best")
    ax = axes[2]
    bottom = np.zeros(len(ks))
    for cat in ("direct", "direct_ft", "fallback"):
        col, _, lab = STATUS[cat]
        cnt = np.array([sum(r["decision"] == cat for r in by[k]) for k in ks], dtype=float)
        ax.bar(ks, cnt, bottom=bottom, color=col, edgecolor=SURFACE, lw=2, label=lab)
        bottom += cnt
    ax.set_ylabel("Number of removals")
    ax.set_title("Decision before removing")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for ax in axes:
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Removed client" + (" (dark = Phase-3 targets)" if ax is axes[0] and devk else ""))
        ax.grid(axis="x", visible=False)
    save(fig, dest, "fig25_sweep_clients", figs)
    notes["fig25"] = dict(n_clients=len(ks), n=len(recs),
                          counts={c: sum(r["decision"] == c for r in recs) for c in STATUS})


def _status_scatter(ax, recs, xfn, yfn):
    for cat, (col, mk, lab) in STATUS.items():
        for dev, fill in ((True, col), (False, SURFACE)):
            pts = [(xfn(r), yfn(r)) for r in recs if r["decision"] == cat and r["dev"] == dev]
            pts = [p for p in pts if finite(p[0]) and finite(p[1])]
            if pts:
                ax.plot(*zip(*pts), mk, color=col, mfc=fill, mec=col, mew=1.8, ms=10, ls="none", alpha=0.95)


def fig26_indices(recs, dest, figs, notes, main):
    thr = recs[0]["thresholds"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    dacc = lambda r: absM(r, main, "d_acc_target")  # noqa: E731
    ax = axes[0]
    xf, yf = (lambda r: r["indices_true"]["rho_true"]), (lambda r: r["geometry"][main]["rho"])
    _status_scatter(ax, recs, xf, yf)
    xs, ys = [xf(r) for r in recs], [yf(r) for r in recs]
    pts = clean(xs + ys)
    if pts:
        lo, hi = min(pts) * 0.9, max(pts) * 1.05
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls="--")
    r1, n1 = pearson(xs, ys)
    ax.set_title(f"r = {r1:.2f}, n = {n1}", fontweight="normal")
    ax.set_xlabel("True permeation ρ (with retraining)")
    ax.set_ylabel("Estimated ρ̂ (sparse transport)")
    ax = axes[1]
    _status_scatter(ax, recs, lambda r: max(r["indices"]["nu"], 1e-3), dacc)
    for v in (thr["nu_green"], thr["nu_red"]):
        ax.axvline(v, color=INK2, lw=1.2, ls=":")
    ax.set_xscale("log")
    r2, n2 = pearson([math.log(max(r["indices"]["nu"], 1e-3)) for r in recs], [dacc(r) for r in recs])
    ax.set_title(f"r(log ν, gap) = {r2:.2f}", fontweight="normal")
    ax.set_xlabel("Non-linearity index ν (before removing)")
    ax.set_ylabel("|Acc. on D_k − retrain|, direct removal")
    ax = axes[2]
    _status_scatter(ax, recs, lambda r: r["indices"]["P_k"], dacc)
    for v in (thr["P_green"], thr["P_red"]):
        ax.axvline(v, color=INK2, lw=1.2, ls=":")
    r3, n3 = pearson([r["indices"]["P_k"] for r in recs], [dacc(r) for r in recs])
    ax.set_title(f"r = {r3:.2f}", fontweight="normal")
    ax.set_xlabel("Estimated intensity P̂_k (before removing)")
    ax.set_ylabel("|Acc. on D_k − retrain|, direct removal")
    handles = [Line2D([], [], marker=mk, color=col, ls="none", ms=10, label=lab) for col, mk, lab in STATUS.values()]
    handles += [Line2D([], [], marker="o", color=INK2, ls="none", ms=10, label="Phase-3 client (filled)"),
                Line2D([], [], marker="o", color=INK2, mfc=SURFACE, ls="none", ms=10, label="New client (hollow)")]
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5)
    save(fig, dest, "fig26_index_validation", figs)
    notes["fig26"] = dict(r_rho=r1, n=n1, r_nu=r2, r_P=r3)


def strategies(main):
    return [("Always direct", lambda r: main, BLUE, None), ("Always sparse + FT", lambda r: "sparse_ft", AQUA, None),
            ("Always naive + FT", lambda r: "naive_ft", YELLOW, None), ("Decision rule", lambda r: "rule", BLUE, "//")]


def fig27_rule(recs, dest, figs, notes, main):
    if not has(recs, "rule"):
        return
    G = groups(recs)
    S = [s for s in strategies(main) if has(recs, s[1](recs[0]))]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    width = 0.8 / len(S)
    res = {}
    for ax, (key, ylabel, log) in zip(axes, (("d_acc_target", "|Acc. on D_k − oracle|", False),
                                             ("mia_gap", "|MIA AUC − oracle|", False),
                                             ("rel_seconds", "Wall-clock relative to retraining", True))):
        for j, (lab, pick, col, hatch) in enumerate(S):
            xs, ms, hs = [], [], []
            for g, (gname, members) in enumerate(G):
                fn = (lambda r: M(r, pick(r), key)) if key == "rel_seconds" else (lambda r: absM(r, pick(r), key))
                mm, hh, n = mean_ci([fn(r) for r in members])
                if n:
                    xs.append(g - 0.4 + width * (j + 0.5))
                    ms.append(mm)
                    hs.append(hh)
                    res.setdefault(lab, {}).setdefault(gname, {})[key] = (mm, hh)
            ax.bar(xs, ms, width=width, color=col if hatch is None else SURFACE, edgecolor=col if hatch else SURFACE,
                   hatch=hatch, lw=1.8, label=lab, yerr=hs, error_kw=dict(ecolor=INK2, lw=1.2))
        ax.set_xticks(range(len(G)), [g.replace(" ", "\n", 1) for g, _ in G])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        if log:
            ax.axhline(1, color=INK, lw=1.2, ls="--")
            ax.text(0.98, 1.0, "retrain", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=INK2,
                    fontsize=13)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(S))
    save(fig, dest, "fig27_decision_rule", figs)
    notes["fig27"] = res


def rule_outcome(r, scale, main):
    """re-decide with thresholds x scale using the stored indices and candidate outcomes."""
    from phase4 import decide  # same rule as the experiment
    thr = {k: v * scale for k, v in r["thresholds"].items()}
    cat = decide(r["indices"], thr)
    pick = {"direct": main, "direct_ft": "sparse_ft", "fallback": r.get("fallback", "naive_ft")}[cat]
    if pick not in r["methods"]:
        pick = main
    ref = r["cost_reference"]["retrain_seconds"]
    sec = M(r, pick, "seconds") + r["indices"]["probe_seconds"]
    if pick not in (main, "sparse_ft"):
        sec += M(r, main, "seconds")
    return absM(r, pick, "d_acc_target"), sec / ref, cat


def fig28_sensitivity(recs, dest, figs, notes, main):
    if not has(recs, "sparse_ft"):
        return
    scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    rows = []
    for s in scales:
        out = [rule_outcome(r, s, main) for r in recs]
        gap = mean_ci([o[0] for o in out])
        cost = mean_ci([o[1] for o in out])
        fail = float(np.mean([o[0] > FAIL for o in out]))
        direct = float(np.mean([o[2] == "direct" for o in out]))
        rows.append((s, gap, cost, fail, direct))
    ax = axes[0]
    ax.plot([r[2][0] for r in rows], [r[1][0] for r in rows], color=AXIS, lw=1.6, zorder=1)
    merged = {}
    for s_, gap, cost, fail, direct in rows:
        merged.setdefault((round(cost[0], 4), round(gap[0], 5)), []).append((s_, gap, cost))
    for q, ((cx, gy), items) in enumerate(sorted(merged.items())):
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
    ax.set_xlabel("Mean wall-clock relative to retraining")
    ax.set_ylabel("Mean |Acc. on D_k − oracle|")
    ax.set_title("Thresholds scaled by a common factor")
    ax = axes[1]
    xs = np.arange(len(scales))
    ax.bar(xs - 0.2, [r[3] for r in rows], width=0.4, color=STATUS["fallback"][0], edgecolor=SURFACE, lw=1.5,
           label=f"Failed removals (gap > {FAIL:g})")
    ax.bar(xs + 0.2, [r[4] for r in rows], width=0.4, color=STATUS["direct"][0], edgecolor=SURFACE, lw=1.5,
           label="Removed directly (cheapest)")
    ax.set_xticks(xs, [f"×{s:g}" for s in scales])
    ax.set_xlabel("Threshold scale")
    ax.set_ylabel("Fraction of removals")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, dest, "fig28_threshold_sensitivity", figs)
    notes["fig28"] = rows


def fig29_headline(recs, dest, figs, notes, main):
    methods = [m for m in (main, "sparse_ft", "rule", "sparse1", "server", "naive", "naive_ft", "ft_only",
                           "federaser", "fedrecover") if has(recs, m)]
    fig, axes = plt.subplots(1, 3, figsize=(19, 0.62 * len(methods) + 2.8), sharey=True)
    forest(axes, recs, methods, [(lambda r, m: absM(r, m, "d_acc_target"), "|Acc. on D_k − oracle|", False),
                                 (lambda r, m: absM(r, m, "mia_gap"), "|MIA AUC − oracle|", False),
                                 (lambda r, m: M(r, m, "rel_seconds"), "Wall-clock / retraining", True, FLOOR)], main)
    axes[2].axvline(1, color=INK, lw=1.2, ls="--")
    for ax in axes[:2]:
        ax.set_xlabel("Distance to the oracle (lower is better)")
    axes[2].set_xlabel("Relative cost (log, lower is better)")
    save(fig, dest, "fig29_headline", figs)


def fig30_ablation(recs, dest, figs, notes, main):
    if not recs[0].get("ablation"):
        return
    wins = sorted({a["window"] for a in recs[0]["ablation"]})
    fig, ax = plt.subplots(figsize=(10, 6.2))
    xs = np.arange(len(wins))
    res = {}
    for j, (comp, hatch, lab) in enumerate((("hutch", None, "Residual curvature (Hutchinson)"),
                                            ("identity", "//", "No curvature outside the subspace"))):
        ms = [mean_ci([a["cos_T"] for r in recs for a in r["ablation"] if a["window"] == w and a["complement"] == comp])
              for w in wins]
        res[comp] = ms
        ax.bar(xs + (j - 0.5) * 0.39, [m[0] for m in ms], width=0.37, yerr=[m[1] for m in ms],
               color=VIOLET if hatch is None else SURFACE, edgecolor=VIOLET, hatch=hatch, lw=1.8, label=lab,
               error_kw=dict(ecolor=INK2, lw=1.2))
    for n, ls in (("naive", "--"), (main, "-"), ("sparse1", ":")):
        if not has(recs, n):
            continue
        lab, col, _, _ = spec(n, main)
        mm, _, _ = mean_ci([cosT(r, n) for r in recs])
        ax.axhline(mm, color=col, lw=2, ls=ls, label=lab)
    ax.set_xticks(xs, ["isotropic" if w == 0 else f"{w} pairs" for w in wins])
    ax.set_xlabel("Secant window of the server-only model")
    ax.set_ylabel("cos(Î, I) at round T")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, dest, "fig30_server_ablation", figs)
    notes["fig30"] = res


def fig31_amplification(recs, dest, figs, notes, main):
    names = [n for n in ("sparse1", main) if n in recs[0]["geometry"]]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    out = {}
    for ax, key, tkey, xlabel, ylabel in ((axes[0], "log_amp", "log_amp_true", "True amplification ln A",
                                           "Estimated ln Â"),
                                          (axes[1], "angle_rad", "angle_true", "True angle θ (deg)",
                                           "Estimated θ̂ (deg)")):
        allv = []
        for n in names:
            lab, col, mk, _ = spec(n, main)
            f = (180 / math.pi) if key == "angle_rad" else 1.0
            xs = [r["indices_true"][tkey] * f for r in recs]
            ys = [r["geometry"][n][key] * f for r in recs]
            bias = float(np.nanmean(np.array(ys) - np.array(xs)))
            out.setdefault(n, {})[key] = bias
            unit = "°" if key == "angle_rad" else ""
            ax.plot(xs, ys, mk, color=col, mec=SURFACE, mew=1.2, ms=10, ls="none", alpha=0.9,
                    label=f"{lab.split(',')[0]} (bias {bias:+.2f}{unit})")
            allv += clean(xs + ys)
        if allv:
            lo, hi = min(allv), max(allv)
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, lw=1.2, ls="--")
        if key == "log_amp":
            ax.axhline(0, color=ORANGE, lw=1.6, ls="--", label="Naive subtraction (ln A = 0)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="lower right")
    save(fig, dest, "fig31_amplification", figs)
    notes["fig31"] = out


# ----------------------------------------------------------------------------- tables and captions
TABLE_METHODS = ["original", "naive", "server", "sparse10", "sparse5", "sparse3", "sparse2", "sparse1", "nonexp",
                 "flower", "federaser", "fedrecover", "sparse_ft", "naive_ft", "ft_only", "server_ft", "rule",
                 "oracle", "oracle_long"]


def tables(recs, dest, main):
    header = ["Group", "Method", "Ref.", "cos(Î, I) at T", "ε", "Test acc.", "Δ acc. on D_k", "MIA gap", "KL",
              "Time / retrain", "Client comp. / retrain"]
    rows = []
    for gname, members in groups(recs):
        for m in TABLE_METHODS:
            if not has(members, m):
                continue
            ref = "T+R" if (m.endswith("_ft") or m in ("ft_only", "oracle_long")) else "T"
            c = mean_sd([cosT(r, m) for r in members]) if f"cos_{m}" in members[0]["trajectory"][-1] else (
                float("nan"), float("nan"), 0)
            v = {k: mean_sd([M(r, m, k) for r in members]) for k in ("eps", "test_acc", "d_acc_target", "mia_gap", "kl",
                                                                       "rel_seconds", "rel_client")}
            rows.append([gname, spec(m, main)[0], ref, fmt(*c[:2]), fmt(*v["eps"][:2]), fmt(*v["test_acc"][:2]),
                         fmt(*v["d_acc_target"][:2]), fmt(*v["mia_gap"][:2]), fmt(*v["kl"][:2]),
                         fmt(*v["rel_seconds"][:2], digits=3), fmt(*v["rel_client"][:2], digits=3)])
    write_table(dest, "table_p4_methods", "Phase 4: every method against retraining (mean ± sd over removals)",
                header, rows)

    sched = sorted({int(n[6:]) for r in recs for n in r["methods"] if n.startswith("sparse") and n[6:].isdigit()})
    rows = []
    for m in sched:
        n = f"sparse{m}"
        rows.append([f"m = {m}" + (" (main)" if n == main else ""), f"{mean_sd([r['jvp_calls'][n] for r in recs])[0]:.1f}",
                     fmt(*mean_sd([cosT(r, n) for r in recs])[:2]), fmt(*mean_sd([errT(r, n) for r in recs])[:2]),
                     fmt(*mean_sd([absM(r, n, "d_acc_target") for r in recs])[:2]),
                     fmt(*mean_sd([absM(r, n, "mia_gap") for r in recs])[:2]),
                     fmt(*mean_sd([M(r, n, "rel_seconds") for r in recs])[:2]),
                     fmt(*mean_sd([M(r, n, "rel_client") for r in recs])[:2])])
    for n in ("naive", "server"):
        if has(recs, n):
            rows.append([spec(n, main)[0], "0", fmt(*mean_sd([cosT(r, n) for r in recs])[:2]),
                         fmt(*mean_sd([errT(r, n) for r in recs])[:2]),
                         fmt(*mean_sd([absM(r, n, "d_acc_target") for r in recs])[:2]),
                         fmt(*mean_sd([absM(r, n, "mia_gap") for r in recs])[:2]),
                         fmt(*mean_sd([M(r, n, "rel_seconds") for r in recs])[:2]), "0"])
    write_table(dest, "table_p4_schedules", "Sparse exact transport: JVP every m rounds (mean ± sd)",
                ["Schedule", "JVP rounds", "cos(Î, I) at T", "Rel. error at T", "|Δ acc. on D_k|", "|MIA gap|",
                 "Time / retrain", "Client comp. / retrain"], rows)

    rows = []
    for k in sorted({r["k"] for r in recs}):
        mem = [r for r in recs if r["k"] == k]
        cnt = {c: sum(r["decision"] == c for r in mem) for c in STATUS}
        rows.append([str(k) + (" (Phase 3)" if any(r["dev"] for r in mem) else ""), str(len(mem)),
                     fmt(*mean_sd([r["indices_true"]["P_true"] for r in mem])[:2]),
                     fmt(*mean_sd([r["indices"]["P_k"] for r in mem])[:2]),
                     fmt(*mean_sd([r["indices"]["nu"] for r in mem])[:2]),
                     fmt(*mean_sd([cosT(r, "naive") for r in mem])[:2]), fmt(*mean_sd([cosT(r, main) for r in mem])[:2]),
                     fmt(*mean_sd([absM(r, main, "d_acc_target") for r in mem])[:2]),
                     f"{cnt['direct']} / {cnt['direct_ft']} / {cnt['fallback']}"])
    write_table(dest, "table_p4_sweep", "Every client as target (mean ± sd over runs)",
                ["Client", "n", "P_k (true)", "P̂_k", "ν", "cos naive", "cos sparse", "|Δ acc. D_k| sparse",
                 "Decisions (direct / +FT / fallback)"], rows)

    rows = []
    for gname, members in groups(recs):
        for lab, pick, _, _ in strategies(main):
            if not has(members, pick(members[0])):
                continue
            g = [absM(r, pick(r), "d_acc_target") for r in members]
            rows.append([gname, lab, fmt(*mean_sd(g)[:2]), fmt(*mean_sd([absM(r, pick(r), "mia_gap") for r in members])[:2]),
                         fmt(*mean_sd([M(r, pick(r), "rel_seconds") for r in members])[:2]),
                         f"{100 * np.mean([x > FAIL for x in clean(g)]):.0f}%"])
        rows.append([gname, "Retrain", "0", "0", "1", "0%"])
    write_table(dest, "table_p4_rule", f"Decision rule against fixed strategies (failure = gap > {FAIL:g})",
                ["Group", "Strategy", "|Δ acc. on D_k|", "|MIA gap|", "Time / retrain", "Failures"], rows)


def captions(recs, notes, dest, figs, main):
    """legendas com os números medidos (nenhuma afirmação escrita de antemão)."""
    n, runs = len(recs), len({r["run"] for r in recs})
    mm = int(main[6:])

    def mc(vals, d=3):
        m_, h_, k_ = mean_ci(vals)
        return f"{m_:.{d}f} ± {h_:.{d}f}" if k_ else "n/a"

    def avail(*names):
        return [x for x in names if has(recs, x)]

    lab = lambda x: spec(x, main)[0]  # noqa: E731
    cos_ = lambda x: mc([cosT(r, x) for r in recs])  # noqa: E731
    rel = lambda x, key="rel_seconds": mc([M(r, x, key) for r in recs], 2)  # noqa: E731
    dacc = lambda x: mc([absM(r, x, "d_acc_target") for r in recs])  # noqa: E731
    mia = lambda x: mc([absM(r, x, "mia_gap") for r in recs])  # noqa: E731
    C = {}
    C["fig19_traceability"] = (f"Traceability of the influence state over the rounds (mean and 95% CI over {n} removals, "
                               f"{runs} runs). cos(Î, I) at round T: " + "; ".join(
                                   f"{lab(x)} {cos_(x)}" for x in avail(main, "sparse1", "server", "naive")) + ".")
    sched = sorted({int(x[6:]) for x in recs[0]["methods"] if x.startswith("sparse") and x[6:].isdigit()})
    C["fig20_cost_quality_tradeoff"] = ("Cost–quality curve of the sparse exact transport (exact JVP of the local SGD "
                                        "only every m rounds, identity in between). " + "; ".join(
                                            f"m = {m}: {rel(f'sparse{m}')}× retrain, cos {cos_(f'sparse{m}')}, "
                                            f"|Δ acc. on D_k| {dacc(f'sparse{m}')}" for m in sched) + ".")
    comm = any("rel_comm" in r["methods"].get(main, {}) for r in recs)
    C["fig21_cost"] = ("Cost relative to retraining, measured in the same process (wall-clock), in SGD-step "
                       "equivalents on the clients" + (", and in rounds with clients online" if comm else "") + ". "
                       + "; ".join(f"{lab(x)}: {rel(x)}× time" + (f", {rel(x, 'rel_comm')}× rounds" if comm else "")
                                   for x in avail(main, "sparse1", "flower", "fedrecover", "federaser")) + ".")
    C["fig22_single_shot"] = ("Single-shot unlearning (no fine-tuning) against the retrained oracle. |Δ acc. on D_k|: "
                              + "; ".join(f"{lab(x)} {dacc(x)}" for x in avail(main, "sparse1", "naive", "server",
                                                                           "federaser", "fedrecover"))
                              + ". |MIA gap|: " + "; ".join(f"{lab(x)} {mia(x)}" for x in avail(main, "naive",
                                                                                       "fedrecover")) + ".")
    C["fig23_finetune"] = ("With fine-tuning (R rounds without the removed client), against the oracle retrained for "
                           "T+R rounds. |Δ acc. on D_k|: " + "; ".join(f"{lab(x)} {dacc(x)}" for x in
                                                                       avail("sparse_ft", "naive_ft", "ft_only")) + ".")
    C["fig24_pareto"] = ("Cost against distance to the oracle (log–log; lower-left is better). The dashed line is the "
                         "cost of retraining, whose distance is zero.")
    cnt = notes.get("fig25", {}).get("counts", {})
    C["fig25_sweep_clients"] = (f"Every client as target ({len({r['k'] for r in recs})} clients, {n} removals): true "
                                f"permeation intensity, traceability of the sparse transport against the naive sum, and "
                                f"the decision taken before removing (direct {cnt.get('direct', 0)}, with fine-tuning "
                                f"{cnt.get('direct_ft', 0)}, fallback {cnt.get('fallback', 0)}).")
    f26 = notes.get("fig26", {})
    C["fig26_index_validation"] = (f"Indices computed before removing, against what retraining reveals: ρ̂ against ρ "
                                   f"(r = {f26.get('r_rho', float('nan')):.2f}); ν and P̂_k against the accuracy gap of "
                                   f"the direct removal (r = {f26.get('r_nu', float('nan')):.2f} and "
                                   f"{f26.get('r_P', float('nan')):.2f}). Dotted lines: thresholds fixed on the Phase-3 "
                                   f"targets; hollow markers: clients never used to set them.")
    if has(recs, "rule"):
        C["fig27_decision_rule"] = ("Decision rule against fixed strategies (all removals). Rule: |Δ acc. on D_k| "
                                    f"{dacc('rule')}, {rel('rule')}× retrain; always direct: {dacc(main)}, {rel(main)}×"
                                    + (f"; always sparse + FT: {dacc('sparse_ft')}, {rel('sparse_ft')}×"
                                       if has(recs, "sparse_ft") else "")
                                    + (f"; always naive + FT: {dacc('naive_ft')}, {rel('naive_ft')}×"
                                       if has(recs, "naive_ft") else "") + ".")
    rows = notes.get("fig28", [])
    one = [r for r in rows if r[0] == 1.0]
    C["fig28_threshold_sensitivity"] = ("Thresholds of the rule scaled by a common factor. "
                                        + (f"At ×1: |Δ acc. on D_k| {one[0][1][0]:.3f}, {one[0][2][0]:.2f}× retrain, "
                                           f"{100 * one[0][3]:.0f}% failures (gap > {FAIL:g}), "
                                           f"{100 * one[0][4]:.0f}% removed directly." if one else ""))
    C["fig29_headline"] = ("Summary: distance to the oracle and cost relative to retraining (cost panel: geometric mean "
                           "and 95% CI).")
    f30 = notes.get("fig30", {})
    if f30:
        vals = [m_[0] for ms in f30.values() for m_ in ms if finite(m_[0])]
        C["fig30_server_ablation"] = (f"Server-only transport (no client work): cos(Î, I) at T between {min(vals):.3f} "
                                      f"and {max(vals):.3f} across secant windows and curvature models; naive sum "
                                      f"{cos_('naive')}; sparse exact transport {cos_(main)}.")
    f31 = notes.get("fig31", {})
    C["fig31_amplification"] = ("Amplification ln A = ln(‖I‖/‖S‖) and angle between I and S: estimated against true. "
                                "Mean bias: " + "; ".join(
                                    f"{lab(x).split(',')[0]} ln A {v.get('log_amp', float('nan')):+.2f}, "
                                    f"θ {v.get('angle_rad', float('nan')):+.1f}°"
                                    for x, v in f31.items()) + ".")
    lines = ["# Phase 4 — captions (numbers filled from the results)", "",
             f"Main schedule: m = {mm}. Removals: {n} from {runs} runs.", ""]
    for f in figs:
        lines += [f"**{f}** — {C.get(f, '')}", ""]
    with open(os.path.join(dest, "captions_p4.md"), "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--dest")
    a = ap.parse_args()
    recs = load(a.out, a.runs)
    if not recs:
        raise SystemExit("nenhum phase4/k*.json encontrado")
    dest = a.dest or os.path.join(a.out, "phase4_figs")
    os.makedirs(dest, exist_ok=True)
    main_ = recs[0]["main"]
    schedules = sorted({int(n[6:]) for n in recs[0]["methods"] if n.startswith("sparse") and n[6:].isdigit()})
    figs, notes = [], {}
    for fn in (fig19_traceability, fig21_cost, fig22_single, fig23_finetune, fig24_pareto, fig25_sweep, fig26_indices,
               fig27_rule, fig28_sensitivity, fig29_headline, fig30_ablation, fig31_amplification):
        fn(recs, dest, figs, notes, main_)
        if fn is fig19_traceability:
            fig20_tradeoff(recs, dest, figs, notes, main_, schedules)
    figs.sort()
    tables(recs, dest, main_)
    captions(recs, notes, dest, figs, main_)
    print(f"[phase4_figures] {len(recs)} remoções de {len({r['run'] for r in recs})} execuções -> {dest}")
    for f in figs:
        print("  ", f)


if __name__ == "__main__":
    main()
