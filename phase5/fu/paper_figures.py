"""
paper_figures.py — publication figures (en-US, 16 pt axis labels and ticks) that tell the story phase by phase,
aggregated over all runs (mean and 95% confidence interval), plus tables (CSV / Markdown / LaTeX) and captions.

Usage:
  python paper_figures.py --out /mnt/d/ful_runs                       # every run with unlearn + summary.json
  python paper_figures.py --out /mnt/d/ful_runs --runs p01 p02 p03    # only some runs
Outputs (default <out>/paper_figs/):
  figNN_*.pdf (vector) and figNN_*.png (300 dpi)
  table_main.{csv,md,tex}, table_indices.{csv,md,tex}, table_cost.{csv,md,tex}
  captions.md   — one suggested caption per figure, in narrative order, with the key numbers filled in
Reads only small files (cfg.json, metrics.jsonl, summary.json, targets.txt). Requires numpy and matplotlib.
"""
import argparse
import csv
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# ----------------------------------------------------------------------------- style (validated palette)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
COLOR = {"propagated": "#2a78d6", "naive": "#eb6834", "corrected_propagated": "#1baf7a",
         "corrected_naive": "#eda100", "corrected_original": "#e87ba4", "ga": "#008300",
         "original": MUTED, "retrain": INK, "retrain_long": INK}
LABEL = {"propagated": "Propagated (ours)", "naive": "Naive subtraction", "ga": "Gradient ascent",
         "original": "No unlearning", "corrected_propagated": "Propagated + FT (ours)",
         "corrected_naive": "Naive + FT", "corrected_original": "Fine-tuning only",
         "retrain": "Retrain (oracle)", "retrain_long": "Retrain T+R (oracle)"}
SINGLE = ["propagated", "naive", "ga", "original"]                       # vs retrain after T rounds
FINETUNE = ["corrected_propagated", "corrected_naive", "corrected_original"]  # vs retrain after T+R rounds
SRC = {"propagated": "corrected_propagated", "naive": "corrected_naive", "original": "corrected_original"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
SINGLE_FIG, WIDE_FIG = (8.5, 6), (16, 6)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 14, "axes.labelsize": 16, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "axes.titlesize": 16, "axes.titleweight": "bold", "legend.fontsize": 13, "legend.frameon": False,
    "lines.linewidth": 2.4, "lines.markersize": 7, "errorbar.capsize": 4,
})

# two-sided 95% Student-t quantiles, df = 1..30
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


# ----------------------------------------------------------------------------- statistics
def finite(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def clean(vals):
    return [float(v) for v in vals if finite(v)]


def mean_ci(vals):
    v = clean(vals)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = float(np.mean(v))
    if n == 1:
        return m, 0.0, 1
    sd = float(np.std(v, ddof=1))
    t = T95[n - 2] if n - 1 <= 30 else 1.96
    return m, t * sd / math.sqrt(n), n


def mean_sd(vals):
    v = clean(vals)
    if not v:
        return float("nan"), float("nan"), 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def pearson(x, y):
    pts = [(a, b) for a, b in zip(x, y) if finite(a) and finite(b)]
    if len(pts) < 3:
        return float("nan"), len(pts)
    a, b = np.array(pts).T
    if a.std() == 0 or b.std() == 0:
        return float("nan"), len(pts)
    return float(np.corrcoef(a, b)[0, 1]), len(pts)


def band(values_by_run):
    """list of per-run sequences -> (x, mean, lo, hi) over the common length."""
    seqs = [list(s) for s in values_by_run if s]
    if not seqs:
        return None
    L = min(len(s) for s in seqs)
    M = np.array([[float(s[i]) if finite(s[i]) else np.nan for i in range(L)] for s in seqs])
    out_m, out_h = [], []
    for i in range(L):
        m, h, _ = mean_ci(M[:, i].tolist())
        out_m.append(m)
        out_h.append(h)
    m, h = np.array(out_m), np.array(out_h)
    return np.arange(1, L + 1), m, m - h, m + h


# ----------------------------------------------------------------------------- loading
def jload(p):
    with open(p) as f:
        return json.load(f)


def jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def per_round_seconds(steps, kind):
    """median duration of one step of a kind (robust to start-up time), from the elapsed_s stamps."""
    durs, prev = [], None
    for m in steps:
        if prev is not None and m.get("kind") == kind:
            durs.append(m["elapsed_s"] - prev)
        prev = m["elapsed_s"]
    return float(np.median(durs)) if durs else float("nan"), sum(1 for m in steps if m.get("kind") == kind)


def load_run(path):
    run = dict(name=os.path.basename(path.rstrip("/")), path=path, cfg=jload(os.path.join(path, "cfg.json")))
    run["train"] = [m for m in jsonl(os.path.join(path, "metrics.jsonl")) if m.get("kind") == "train"]
    run["U"] = {}
    for d in sorted(glob.glob(os.path.join(path, "unlearn_k*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        k = int(jload(os.path.join(d, "cfg.json"))["target"])
        s = jload(os.path.join(d, "summary.json"))
        u = dict(k=k, summary=s, steps=jsonl(os.path.join(d, "metrics.jsonl")),
                 M={m["model"]: {kk: num(v) for kk, v in m.items() if kk not in ("model", "reference")}
                    for m in s["methods"]})
        rt = os.path.join(path, f"retrain_k{k}", "metrics.jsonl")
        u["retrain_steps"] = jsonl(rt)
        run["U"][k] = u
    return run


# ----------------------------------------------------------------------------- figure helpers
def save(fig, dest, name, figs):
    fig.savefig(os.path.join(dest, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(dest, name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    figs.append(name)


def groups_of(runs):
    ks = sorted({k for r in runs for k in r["U"]})
    return [(f"k = {k}", [(r, r["U"][k]) for r in runs if k in r["U"]]) for k in ks] + \
        [("All", [(r, u) for r in runs for u in r["U"].values()])]


def metric(u, method, key):
    return u["M"].get(method, {}).get(key, float("nan"))


def grouped_bars(ax, groups, methods, value_fn, ylabel, log=False):
    nm = len(methods)
    width = 0.8 / nm
    for j, m in enumerate(methods):
        xs, ms, hs = [], [], []
        for g, (_, members) in enumerate(groups):
            mm, hh, n = mean_ci([value_fn(u, m) for _, u in members])
            if n == 0:
                continue
            xs.append(g - 0.4 + width * (j + 0.5))
            ms.append(mm)
            hs.append(hh)
        if xs:
            ax.bar(xs, ms, width=width, color=COLOR[m], edgecolor=SURFACE, lw=1.5, label=LABEL[m],
                   yerr=hs, error_kw=dict(ecolor=INK2, lw=1.2))
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")


def legend_below(ax, ncol=4):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=ncol)


def target_panels(n):
    fig, axes = plt.subplots(1, n, figsize=(max(5.2 * n, 8.5), 5.8), squeeze=False, sharey=True)
    return fig, axes[0]


# ----------------------------------------------------------------------------- figures (narrative order)
def fig_training(runs, dest, figs, notes):
    fig, ax = plt.subplots(figsize=SINGLE_FIG)
    b = band([[m["test_acc"] for m in r["train"]] for r in runs])
    ax.fill_between(b[0], b[2], b[3], color=INK, alpha=0.12, lw=0)
    ax.plot(b[0], b[1], color=INK, label="Baseline (all clients)")
    styles = ["--", ":", "-."]
    for i, (g, members) in enumerate(groups_of(runs)[:-1]):
        rb = band([[m["test_acc"] for m in u["retrain_steps"] if m.get("kind") == "train" and not m.get("extra")]
                   for _, u in members])
        if rb is not None:
            ax.plot(rb[0], rb[1], color=MUTED, ls=styles[i % 3], label=f"Retrain without client {g.split('= ')[1]}")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="lower right")
    save(fig, dest, "fig01_training", figs)
    notes["fig01"] = dict(final_acc=b[1][-1], n=len(runs))


def fig_injection(runs, dest, figs, notes):
    targets = sorted({k for r in runs for k in r["U"]})
    per = {}
    for r in runs:
        acc = {}
        for m in r["train"]:
            for i, c in m["clients"].items():
                a = acc.setdefault(int(i), dict(u=[], ratio=[]))
                a["u"].append(c["u_norm"])
                raw = c["p"] * c["delta_norm"]
                a["ratio"].append(c["u_norm"] / raw if raw > 0 else float("nan"))
        for i, a in acc.items():
            per.setdefault(i, dict(u=[], ratio=[]))
            per[i]["u"].append(float(np.nanmean(a["u"])))
            per[i]["ratio"].append(float(np.nanmean(a["ratio"])))
    ids = sorted(per)
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    for ax, key, ylabel in ((axes[0], "u", "Renormalized injection ‖u_i‖"),
                            (axes[1], "ratio", "‖u_i‖ / ‖p_i Δ_i‖")):
        ms = [mean_ci(per[i][key]) for i in ids]
        cols = [COLOR["propagated"] if i in targets else AXIS for i in ids]
        ax.bar(ids, [m[0] for m in ms], yerr=[m[1] for m in ms], color=cols, edgecolor=SURFACE, lw=1.5,
               error_kw=dict(ecolor=INK2, lw=1.2))
        ax.set_xticks(ids, [str(i) for i in ids])
        ax.set_xlabel("Client (blue = removed in the experiments)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[1].axhline(1, color=INK, lw=1.2, ls="--")
    save(fig, dest, "fig02_injection", figs)
    notes["fig02"] = dict(ratio_mean=float(np.mean([np.mean(per[i]["ratio"]) for i in ids])),
                          ratio_targets={i: float(np.mean(per[i]["ratio"])) for i in targets if i in per})


def traj_series(u, key):
    return [d.get(key, float("nan")) for d in u["summary"]["trajectory"]]


def fig_influence_norm(runs, dest, figs, notes):
    G = groups_of(runs)[:-1]
    fig, axes = target_panels(len(G))
    for ax, (g, members) in zip(axes, G):
        for key, col, ls, lab in (("I_true_norm", INK, "-", "True influence ‖w_t − v_t‖"),
                                  ("I_hat_norm", COLOR["propagated"], "-", "Propagated ‖Î(t)‖ (ours)"),
                                  ("S_norm", COLOR["naive"], "--", "Naive sum ‖S(t)‖")):
            b = band([traj_series(u, key) for _, u in members])
            if b is None or np.all(np.isnan(b[1])):
                continue
            ax.fill_between(b[0], b[2], b[3], color=col, alpha=0.15, lw=0)
            ax.plot(b[0], b[1], color=col, ls=ls, label=lab)
        ax.set_title(f"Removed client {g.split('= ')[1]}")
        ax.set_xlabel("Communication round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Norm of the influence state")
    legend_below(axes[len(axes) // 2], ncol=3)
    save(fig, dest, "fig03_influence_state", figs)


def fig_traceability(runs, dest, figs, notes, key_hat, key_s, name, ylabel, ref=None):
    G = groups_of(runs)
    fig, axes = target_panels(len(G))
    for ax, (g, members) in zip(axes, G):
        for key, col, ls, lab in ((key_hat, COLOR["propagated"], "-", "Propagated Î(t) (ours)"),
                                  (key_s, COLOR["naive"], "--", "Naive sum S(t)")):
            b = band([traj_series(u, key) for _, u in members])
            if b is None or np.all(np.isnan(b[1])):
                continue
            lo, hi = (np.clip(b[2], -1, 1), np.clip(b[3], -1, 1)) if key.startswith("cos") else (b[2], b[3])
            ax.fill_between(b[0], lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(b[0], b[1], color=col, ls=ls, label=lab)
        if ref is not None:
            ax.axhline(ref, color=INK, lw=1, ls=":")
        ax.set_title("All removals" if g == "All" else f"Removed client {g.split('= ')[1]}")
        ax.set_xlabel("Communication round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel(ylabel)
    legend_below(axes[len(axes) // 2], ncol=2)
    save(fig, dest, name, figs)
    allm = G[-1][1]
    notes[name] = dict(hat_T=mean_ci([traj_series(u, key_hat)[-1] for _, u in allm]),
                       s_T=mean_ci([traj_series(u, key_s)[-1] for _, u in allm]),
                       hat_1=mean_ci([traj_series(u, key_hat)[0] for _, u in allm]))


def prop_series(u, key):
    return [num(m.get(key)) for m in u["steps"] if m.get("kind") == "propagate"]


def fig_transport(runs, dest, figs, notes):
    allm = groups_of(runs)[-1][1]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    for ax, key, ylabel, ref in ((axes[0], "transport_gain", "Transport gain ‖J Î‖ / ‖Î‖", 1.0),
                                 (axes[1], "lyap_log_growth", "Log growth ln‖J z‖ per round", 0.0)):
        seqs = [prop_series(u, key) for _, u in allm]
        b = band([s[1:] if key == "transport_gain" else s for s in seqs])
        if b is not None:
            x = b[0] + (1 if key == "transport_gain" else 0)
            ax.fill_between(x, b[2], b[3], color=COLOR["propagated"], alpha=0.15, lw=0)
            ax.plot(x, b[1], color=COLOR["propagated"])
        ax.axhline(ref, color=INK, lw=1.2, ls="--")
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    lam = mean_ci([u["summary"]["indices"].get("lyapunov") for _, u in allm])
    axes[1].text(0.98, 0.95, f"mean λ = {lam[0]:.3f} ± {lam[1]:.3f}", transform=axes[1].transAxes, ha="right",
                 va="top", fontsize=14, color=INK)
    gain = mean_ci([np.nanmean(prop_series(u, "transport_gain")[1:]) for _, u in allm])
    save(fig, dest, "fig06_transport_dynamics", figs)
    notes["fig06"] = dict(lam=lam, gain=gain)


def fig_polar(runs, dest, figs, notes):
    fig, ax = plt.subplots(figsize=SINGLE_FIG)
    G = groups_of(runs)[:-1]
    for i, (g, members) in enumerate(G):
        a = [num(u["summary"]["indices"].get("log_amp")) for _, u in members]
        th = [math.degrees(num(u["summary"]["indices"].get("angle_rad"))) for _, u in members]
        ax.plot(th, a, MARKERS[i % len(MARKERS)], color=COLOR["propagated"], mec=SURFACE, mew=1.2, ms=10,
                label=f"Removed client {g.split('= ')[1]}", alpha=0.9)
    ax.axhline(0, color=INK, lw=1.2, ls="--")
    ax.set_xlabel("Rotation θ between Î and S (degrees)")
    ax.set_ylabel("Log-amplification ln(‖Î‖ / ‖S‖)")
    ax.set_xlim(left=0)
    ax.text(0.02, 0.97, "amplification ↑", transform=ax.transAxes, va="top", fontsize=13, color=INK2)
    ax.text(0.02, 0.03, "dissipation ↓", transform=ax.transAxes, va="bottom", fontsize=13, color=INK2)
    ax.legend(loc="center right")
    save(fig, dest, "fig07_permeation_geometry", figs)
    allm = groups_of(runs)[-1][1]
    th = mean_ci([num(u["summary"]["indices"].get("angle_rad")) for _, u in allm])
    la = mean_ci([abs(num(u["summary"]["indices"].get("log_amp"))) for _, u in allm])
    notes["fig07"] = dict(theta=mean_ci([math.degrees(num(u["summary"]["indices"].get("angle_rad"))) for _, u in allm]),
                          amp=mean_ci([num(u["summary"]["indices"].get("amplification")) for _, u in allm]),
                          rotation_dominates=th[0] > la[0])


def fig_eps(runs, dest, figs, notes, methods, name, ref_label):
    G = groups_of(runs)
    fig, ax = plt.subplots(figsize=(13, 6.2))
    grouped_bars(ax, G, methods, lambda u, m: metric(u, m, "eps"), f"Parameter distance ε to {ref_label}")
    for g, (_, members) in enumerate(G):
        fl = mean_ci([num(u["summary"].get("floor")) for _, u in members])[0]
        if finite(fl):
            ax.plot([g - 0.42, g + 0.42], [fl, fl], color=INK2, lw=2, ls=":")
    ax.axhline(1, color=INK, lw=1.2, ls="--")
    ax.plot([], [], color=INK, lw=1.2, ls="--", label="No unlearning (ε = 1)")
    ax.plot([], [], color=INK2, lw=2, ls=":", label="Natural SGD variability")
    legend_below(ax, ncol=3)
    save(fig, dest, name, figs)
    notes[name] = {m: mean_ci([metric(u, m, "eps") for _, u in G[-1][1]]) for m in methods}


def fig_functional(runs, dest, figs, notes, methods, key, name, ylabel, ref, signed_gap=False, log=False):
    G = groups_of(runs)

    def val(u, m):
        v = metric(u, m, key)
        if signed_gap:
            return v - metric(u, ref, key)
        return v
    fig, ax = plt.subplots(figsize=(13, 6.2))
    grouped_bars(ax, G, methods, val, ylabel, log=log)
    if signed_gap or key == "mia_gap":
        ax.axhline(0, color=INK, lw=1.4)
        ax.plot([], [], color=INK, lw=1.4, label=LABEL[ref] + " (= 0)")
    elif not log:
        for g, (_, members) in enumerate(G):
            rv = mean_ci([metric(u, ref, key) for _, u in members])[0]
            if finite(rv):
                ax.plot([g - 0.42, g + 0.42], [rv, rv], color=INK, lw=2.2)
        ax.plot([], [], color=INK, lw=2.2, label=LABEL[ref])
    legend_below(ax, ncol=3)
    save(fig, dest, name, figs)
    notes[name] = {m: mean_ci([val(u, m) for _, u in G[-1][1]]) for m in methods}


def fig_corrections(runs, dest, figs, notes):
    G = groups_of(runs)
    fig, axes = target_panels(len(G))
    for ax, (g, members) in zip(axes, G):
        for src, m in SRC.items():
            b = band([u["summary"].get("corrections", {}).get(src, []) for _, u in members])
            if b is None:
                continue
            x = b[0] - 1
            ax.fill_between(x, b[2], b[3], color=COLOR[m], alpha=0.15, lw=0)
            ax.plot(x, b[1], color=COLOR[m], marker="o", ms=5, label=f"Start: {LABEL[src].split(' (')[0]}")
        ax.axhline(1, color=INK, lw=1.2, ls="--")
        ax.set_title("All removals" if g == "All" else f"Removed client {g.split('= ')[1]}")
        ax.set_xlabel("Fine-tuning round (remaining clients)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("ε to retrain continued in lockstep")
    legend_below(axes[len(axes) // 2], ncol=3)
    save(fig, dest, "fig14_finetuning_curves", figs)


def fig_indices(runs, dest, figs, notes):
    allm = groups_of(runs)[-1][1]
    G = groups_of(runs)[:-1]
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    ax = axes[0]
    xs, ys = [], []
    for i, (g, members) in enumerate(G):
        rt = [num(u["summary"].get("rho_true")) for _, u in members]
        rh = [num(u["summary"]["indices"].get("rho")) for _, u in members]
        xs += rt
        ys += rh
        ax.plot(rt, rh, MARKERS[i % len(MARKERS)], color=COLOR["propagated"], mec=SURFACE, mew=1.2, ms=10,
                label=f"Removed client {g.split('= ')[1]}", alpha=0.9)
    pts = clean(xs + ys)
    if pts:
        lo, hi = min(pts) * 0.95, max(pts) * 1.05
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    r1, n1 = pearson(xs, ys)
    mae = float(np.mean([abs(a - b) for a, b in zip(xs, ys) if finite(a) and finite(b)])) if pts else float("nan")
    ax.set_xlabel("True permeation ρ (with retraining)")
    ax.set_ylabel("Estimated permeation ρ̂ (no retraining)")
    ax.text(0.03, 0.97, f"r = {r1:.2f}, MAE = {mae:.3f}, n = {n1}", transform=ax.transAxes, va="top", fontsize=14,
            bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=AXIS, alpha=0.9))
    ax.legend(loc="lower right")
    ax = axes[1]
    nu_all, gap_all = [], []
    for i, (g, members) in enumerate(G):
        nu = [num(u["summary"]["indices"].get("nu")) for _, u in members]
        gap = [abs(metric(u, "propagated", "acc_target") - metric(u, "retrain", "acc_target")) for _, u in members]
        nu_all += nu
        gap_all += gap
        ax.plot(nu, gap, MARKERS[i % len(MARKERS)], color=COLOR["propagated"], mec=SURFACE, mew=1.2, ms=10, alpha=0.9)
    r2, n2 = pearson(nu_all, gap_all)
    ax.set_xlabel("Non-linearity index ν")
    ax.set_ylabel("|Acc. on D_k − retrain| (propagated)")
    ax.text(0.97, 0.97, f"r = {r2:.2f}, n = {n2}", transform=ax.transAxes, va="top", ha="right", fontsize=14,
            bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=AXIS, alpha=0.9))
    save(fig, dest, "fig15_index_validation", figs)
    notes["fig15"] = dict(r_rho=r1, mae_rho=mae, n=n1, r_nu=r2, n_nu=n2)


def fig_ga(runs, dest, figs, notes):
    allm = groups_of(runs)[-1][1]
    seq_acc = [[num(m.get("test_acc")) for m in u["steps"] if m.get("kind") == "ga"] for _, u in allm]
    seq_k = [[num(m.get("acc_k")) for m in u["steps"] if m.get("kind") == "ga"] for _, u in allm]
    if not any(seq_acc):
        return
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    for ax, seqs, ylabel, key in ((axes[0], seq_acc, "Test accuracy", "test_acc"),
                                  (axes[1], seq_k, "Accuracy on D_k (removed client)", "acc_target")):
        b = band(seqs)
        ax.fill_between(b[0], b[2], b[3], color=COLOR["ga"], alpha=0.15, lw=0)
        ax.plot(b[0], b[1], color=COLOR["ga"], label="Gradient ascent")
        rv = mean_ci([metric(u, "retrain", key) for _, u in allm])[0]
        ov = mean_ci([metric(u, "original", key) for _, u in allm])[0]
        ax.axhline(rv, color=INK, lw=2, label=LABEL["retrain"])
        ax.axhline(ov, color=MUTED, lw=2, ls="--", label=LABEL["original"])
        ax.set_xlabel("Gradient-ascent step")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(loc="upper right")
    save(fig, dest, "fig16_gradient_ascent", figs)


def cost_rows(runs):
    rows = []
    for r in runs:
        for k, u in r["U"].items():
            sp, npr = per_round_seconds(u["steps"], "propagate")
            sc, _ = per_round_seconds(u["steps"], "correct")
            sr, nr = per_round_seconds([m for m in u["retrain_steps"] if not m.get("extra")], "train")
            rows.append(dict(run=r["name"], k=k, retrain_s=sr * nr, propagation_s=sp * npr,
                             per_round_retrain_s=sr, per_round_propagation_s=sp, finetune_round_s=sc))
    return rows


def fig_cost(runs, dest, figs, notes):
    rows = cost_rows(runs)
    if not rows:
        return
    items = [("Retraining\n(T rounds)", "retrain_s", INK), ("Propagation\n(ours, research)", "propagation_s",
                                                              COLOR["propagated"])]
    fig, ax = plt.subplots(figsize=SINGLE_FIG)
    ms = [mean_ci([row[key] for row in rows]) for _, key, _ in items]
    ax.bar(range(len(items)), [m[0] for m in ms], yerr=[m[1] for m in ms], color=[c for _, _, c in items],
           edgecolor=SURFACE, lw=1.5, width=0.6, error_kw=dict(ecolor=INK2, lw=1.2))
    ax.set_xticks(range(len(items)), [lab for lab, _, _ in items])
    ax.set_ylabel("Wall-clock time per removal (s)")
    ax.grid(axis="x", visible=False)
    save(fig, dest, "fig17_cost", figs)
    notes["fig17"] = dict(retrain=ms[0], prop=ms[1], ratio=ms[1][0] / ms[0][0] if ms[0][0] else float("nan"))


def fig_headline(runs, dest, figs, notes):
    allm = groups_of(runs)[-1][1]
    cols = [("mia_gap", "|MIA gap| to oracle", True), ("acc_target", "|Acc. on D_k − oracle|", True),
            ("kl_vs_retrain", "KL(oracle ‖ model)", False)]
    methods = SINGLE + FINETUNE
    fig, axes = plt.subplots(1, 3, figsize=(17, 7.5), sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, (key, title, absolute) in zip(axes, cols):
        for yi, m in zip(y, methods):
            ref = "retrain_long" if m in FINETUNE else "retrain"
            if key == "mia_gap":
                vals = [abs(metric(u, m, key)) for _, u in allm]
            elif absolute:
                vals = [abs(metric(u, m, key) - metric(u, ref, key)) for _, u in allm]
            else:
                vals = [metric(u, m, key) for _, u in allm]
            mm, hh, n = mean_ci(vals)
            if n:
                ax.errorbar([mm], [yi], xerr=[[hh], [hh]], fmt="o", color=COLOR[m], ms=10, mec=SURFACE, mew=1.2,
                            ecolor=COLOR[m], elinewidth=2.2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        if key == "kl_vs_retrain":
            ax.set_xscale("log")
        else:
            ax.axvline(0, color=INK, lw=1.2)
    axes[0].set_yticks(y, [LABEL[m] for m in methods])
    for ax in axes:
        ax.set_xlabel("Distance to retraining (lower is better)")
    save(fig, dest, "fig18_headline_summary", figs)


# ----------------------------------------------------------------------------- tables
def fmt(m, s=None, digits=3):
    if not finite(m):
        return "NaN"
    f = f"{{:.{digits}f}}"
    return f.format(m) if s is None or not finite(s) else f"{f.format(m)} ± {f.format(s)}"


def write_table(dest, name, title, header, rows):
    with open(os.path.join(dest, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    def cell(t):  # "|" dentro da célula quebra a tabela no GitHub
        return str(t).replace("|", "\\|")
    md = [f"### {title}", "", "| " + " | ".join(cell(h) for h in header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    with open(os.path.join(dest, name + ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    def esc(t):
        t = t.replace("_", r"\_").replace("%", r"\%")
        for a, b in (("|", r"$|$"), ("ρ̂", r"$\hat\rho$"), ("ρ*", r"$\rho^{*}$"), ("cos(Î, I)", r"$\cos(\hat I, I)$"), ("±", r"$\pm$"),
                     ("ε", r"$\varepsilon$"), ("Δ", r"$\Delta$"), ("ρ", r"$\rho$"), ("θ", r"$\theta$"),
                     ("ν", r"$\nu$"), ("λ", r"$\lambda$"), ("‖", r"$\|$"), ("—", "--"), ("×", r"$\times$"),
                     ("≈", r"$\approx$"), ("≤", r"$\le$"), ("Î", r"$\hat I$"), ("P̂", r"$\hat P$")):
            t = t.replace(a, b)
        return t
    tex = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{esc(title)}}}",
           r"\begin{tabular}{" + "l" * 2 + "r" * (len(header) - 2) + "}", r"\toprule",
           " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(dest, name + ".tex"), "w") as f:
        f.write("\n".join(tex) + "\n")


def tables(runs, dest):
    G = groups_of(runs)
    header = ["Removed client", "Method", "Reference", "ε", "Test acc.", "Acc. on D_k", "Δ acc. on D_k",
              "MIA gap", "KL"]
    rows = []
    for g, members in G:
        for m in SINGLE + FINETUNE + ["retrain", "retrain_long"]:
            ref = "retrain_long" if m in FINETUNE or m == "retrain_long" else "retrain"
            vals = {key: mean_sd([metric(u, m, key) for _, u in members])
                    for key in ("eps", "test_acc", "acc_target", "mia_gap", "kl_vs_retrain")}
            if vals["test_acc"][2] == 0:
                continue
            dacc = mean_sd([metric(u, m, "acc_target") - metric(u, ref, "acc_target") for _, u in members])
            rows.append([g, LABEL[m], "T+R" if ref == "retrain_long" else "T",
                         fmt(*vals["eps"][:2]), fmt(*vals["test_acc"][:2]), fmt(*vals["acc_target"][:2]),
                         fmt(*dacc[:2]), fmt(*vals["mia_gap"][:2]), fmt(*vals["kl_vs_retrain"][:2])])
    n_runs = len(runs)
    write_table(dest, "table_main", f"Unlearning results (mean ± sd over {n_runs} runs; All pools every removal)",
                header, rows)
    header = ["Removed client", "n", "P_k", "ρ̂", "ρ (true)", "ρ*", "ln A", "θ (deg)", "ν", "λ", "cos(Î, I) at T",
              "rel. err. at T", "SGD variability"]
    rows = []
    for g, members in G:
        I = lambda key: mean_sd([num(u["summary"]["indices"].get(key)) for _, u in members])  # noqa: E731
        th = mean_sd([math.degrees(num(u["summary"]["indices"].get("angle_rad"))) for _, u in members])
        rows.append([g, str(len(members)), fmt(*I("P_k")[:2]), fmt(*I("rho")[:2]),
                     fmt(*mean_sd([num(u["summary"].get("rho_true")) for _, u in members])[:2]),
                     fmt(*I("rho_star")[:2]), fmt(*I("log_amp")[:2]), fmt(*th[:2], digits=1), fmt(*I("nu")[:2]),
                     fmt(*I("lyapunov")[:2], digits=4),
                     fmt(*mean_sd([traj_series(u, "cos")[-1] for _, u in members])[:2]),
                     fmt(*mean_sd([traj_series(u, "rel_err")[-1] for _, u in members])[:2]),
                     fmt(*mean_sd([num(u["summary"].get("floor")) for _, u in members])[:2])])
    write_table(dest, "table_indices", "Indices of traceability and permeation (mean ± sd)", header, rows)
    cr = cost_rows(runs)
    header = ["Phase", "Phase ", "Seconds per removal", "Seconds per round"]
    rows = [["Retraining", "T rounds", fmt(*mean_sd([c["retrain_s"] for c in cr])[:2], digits=1),
             fmt(*mean_sd([c["per_round_retrain_s"] for c in cr])[:2], digits=2)],
            ["Propagation", "research version", fmt(*mean_sd([c["propagation_s"] for c in cr])[:2], digits=1),
             fmt(*mean_sd([c["per_round_propagation_s"] for c in cr])[:2], digits=2)],
            ["Fine-tuning", "one round", "—", fmt(*mean_sd([c["finetune_round_s"] for c in cr])[:2], digits=2)]]
    write_table(dest, "table_cost", "Wall-clock cost (mean ± sd)", header, rows)


# ----------------------------------------------------------------------------- captions
def captions(runs, notes, dest, figs):
    n = len(runs)
    nrem = sum(len(r["U"]) for r in runs)
    ci = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}" if finite(t[0]) else "n/a"  # noqa: E731
    C = {}
    if "fig01" in notes:
        C["fig01_training"] = ("Phase 1 — Learning.", f"Test accuracy of FedAvg over communication rounds (mean and 95% CI "
                               f"over {n} runs) and of the oracle retraining without each removed client. The baseline "
                               f"reaches {notes['fig01']['final_acc']:.3f}.")
    if "fig02" in notes:
        C["fig02_injection"] = ("Phase 1 — What each client injects.", "Left: renormalized injection ‖u_i‖ averaged over "
                                "rounds. Right: ratio between the renormalized injection and the raw weighted update "
                                f"p_i‖Δ_i‖ (mean {notes['fig02']['ratio_mean']:.2f}). A ratio different from 1 shows that "
                                "the raw update is not the client's contribution: under weight renormalization, only the "
                                "deviation from the other clients' average is injected.")
    C["fig03_influence_state"] = ("Phase 2 — Influence as a dynamical state.", "Norm of the true influence w_t − v_t "
                                  "(retraining in lockstep, same batch order), of the propagated estimate Î(t) and of "
                                  "the naive sum S(t) of injections. The naive sum ignores transport by the other clients.")
    if "fig04_traceability_cos" in notes:
        t = notes["fig04_traceability_cos"]
        C["fig04_traceability_cos"] = ("Phase 2 — Traceability.", f"Cosine between the estimate and the true influence. "
                                       f"The propagated state starts exact (cos = {t['hat_1'][0]:.3f} at round 1) and "
                                       f"ends at {ci(t['hat_T'])}, against {ci(t['s_T'])} for the naive sum.")
    if "fig05_traceability_err" in notes:
        t = notes["fig05_traceability_err"]
        C["fig05_traceability_err"] = ("Phase 2 — Traceability error.", f"Relative error ‖estimate − I‖/‖I‖. At the last "
                                       f"round: propagated {ci(t['hat_T'])}, naive {ci(t['s_T'])}.")
    if "fig06" in notes:
        C["fig06_transport_dynamics"] = ("Phase 2 — Transport.", f"Left: per-round transport gain of the influence by "
                                         f"the remaining clients (mean {ci(notes['fig06']['gain'])}; > 1 amplifies). "
                                         f"Right: per-round log growth of a random perturbation; the mean Lyapunov "
                                         f"exponent is {ci(notes['fig06']['lam'])}.")
    if "fig07" in notes:
        C["fig07_permeation_geometry"] = ("Phase 2 — Geometry of permeation.", "Each point is one removal: rotation "
                                          "between the propagated influence and the naive sum versus log-amplification. "
                                          f"Mean rotation {ci(notes['fig07']['theta'])} degrees and amplification "
                                          f"{ci(notes['fig07']['amp'])}: permeation is mostly "
                                          + ("rotation (|ln A| < θ in radians)." if notes["fig07"]["rotation_dominates"]
                                             else "radial (|ln A| > θ in radians)."))
    for name, title in (("fig08_eps_single", "Phase 3 — Removal in parameter space."),
                        ("fig13_eps_finetune", "Phase 3 — Removal followed by fine-tuning.")):
        if name in notes:
            parts = ", ".join(f"{LABEL[m]} {ci(v)}" for m, v in notes[name].items())
            C[name] = (title, f"Distance to the oracle normalized by the distance of the original model (ε = 1 means no "
                       f"unlearning). Dotted: natural SGD variability (retraining with another batch order). Pooled: {parts}.")
    for name, title in (("fig09_mia_gap", "Phase 3 — Membership inference."),
                        ("fig10_acc_target", "Phase 3 — Accuracy on the removed data."),
                        ("fig11_kl", "Phase 3 — Functional distance."),
                        ("fig12_test_acc", "Phase 3 — Utility.")):
        if name in notes:
            parts = ", ".join(f"{LABEL[m]} {ci(v)}" for m, v in notes[name].items())
            C[name] = (title, f"Mean and 95% CI per removed client and pooled (All). Pooled values: {parts}.")
    if "fig09_mia_gap" in notes:
        o, p = notes["fig09_mia_gap"].get("original"), notes["fig09_mia_gap"].get("propagated")
        if o and p and finite(o[0]) and o[0] != 0:
            C["fig09_mia_gap"] = (C["fig09_mia_gap"][0], C["fig09_mia_gap"][1] +
                                  f" The propagated removal reduces the MIA gap by {100 * (1 - abs(p[0]) / abs(o[0])):.0f}%.")
    C["fig14_finetuning_curves"] = ("Phase 3 — Fine-tuning.", "Parameter distance to the oracle retraining continued for "
                                    "the same number of rounds, for each starting point.")
    if "fig15" in notes:
        t = notes["fig15"]
        C["fig15_index_validation"] = ("Phase 4 — Indices.", f"Left: estimated permeation ρ̂ (no retraining) versus the "
                                       f"true ρ (r = {t['r_rho']:.2f}, MAE = {t['mae_rho']:.3f}, n = {t['n']}). Right: "
                                       f"non-linearity index ν versus the functional error of the propagated removal "
                                       f"(r = {t['r_nu']:.2f}).")
    C["fig16_gradient_ascent"] = ("Phase 5 — Baseline: gradient ascent.", "Accuracy along clipped gradient-ascent steps "
                                  "that reverse the removed client's flow.")
    if "fig17" in notes:
        t = notes["fig17"]
        C["fig17_cost"] = ("Cost.", f"Wall-clock time per removal: retraining {ci(t['retrain'])} s, propagation "
                           f"{ci(t['prop'])} s (research version with diagnostics; ratio {t['ratio']:.2f}).")
    C["fig18_headline_summary"] = ("Summary.", f"Distance to the oracle for every method, pooled over {nrem} removals "
                                   f"from {n} runs (mean and 95% CI). Fine-tuned methods are compared with the oracle "
                                   "retrained for the same total number of rounds.")
    lines = ["# Figure captions (suggested)", "", f"Runs: {n} · removals: {nrem}", ""]
    for f in figs:
        if f in C:
            t, body = C[f]
            lines += [f"## {f}", "", f"**{t}** {body}", ""]
    with open(os.path.join(dest, "captions.md"), "w") as fh:
        fh.write("\n".join(lines))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--dest")
    a = ap.parse_args()
    dest = a.dest or os.path.join(a.out, "paper_figs")
    os.makedirs(dest, exist_ok=True)
    names = a.runs or sorted(d for d in os.listdir(a.out) if os.path.exists(os.path.join(a.out, d, "cfg.json"))
                             and jload(os.path.join(a.out, d, "cfg.json")).get("mode") == "train")
    runs = [r for r in (load_run(os.path.join(a.out, n)) for n in names) if r["U"]]
    if not runs:
        raise SystemExit("no run with unlearn + summary.json found")
    print("runs:", [f"{r['name']} (targets {sorted(r['U'])})" for r in runs])
    figs, notes = [], {}
    fig_training(runs, dest, figs, notes)
    fig_injection(runs, dest, figs, notes)
    fig_influence_norm(runs, dest, figs, notes)
    fig_traceability(runs, dest, figs, notes, "cos", "cos_S", "fig04_traceability_cos",
                     "cos(estimate, true influence)")
    fig_traceability(runs, dest, figs, notes, "rel_err", "rel_err_S", "fig05_traceability_err",
                     "Relative error to true influence", ref=1.0)
    fig_transport(runs, dest, figs, notes)
    fig_polar(runs, dest, figs, notes)
    fig_eps(runs, dest, figs, notes, SINGLE, "fig08_eps_single", "retraining")
    fig_functional(runs, dest, figs, notes, SINGLE, "mia_gap", "fig09_mia_gap", "MIA AUC gap to oracle", "retrain")
    fig_functional(runs, dest, figs, notes, SINGLE, "acc_target", "fig10_acc_target",
                   "Acc. on D_k minus oracle", "retrain", signed_gap=True)
    fig_functional(runs, dest, figs, notes, SINGLE, "kl_vs_retrain", "fig11_kl", "KL(oracle ‖ model)", "retrain",
                   log=True)
    fig_functional(runs, dest, figs, notes, SINGLE, "test_acc", "fig12_test_acc", "Test accuracy", "retrain")
    if any("retrain_long" in u["M"] for r in runs for u in r["U"].values()):
        fig_eps(runs, dest, figs, notes, FINETUNE, "fig13_eps_finetune", "retraining T+R")
    fig_corrections(runs, dest, figs, notes)
    fig_indices(runs, dest, figs, notes)
    fig_ga(runs, dest, figs, notes)
    fig_cost(runs, dest, figs, notes)
    fig_headline(runs, dest, figs, notes)
    tables(runs, dest)
    captions(runs, notes, dest, figs)
    print(f"done: {len(figs)} figures, tables and captions.md in {dest}")


if __name__ == "__main__":
    main()
