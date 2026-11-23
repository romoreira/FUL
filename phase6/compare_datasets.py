"""
compare_datasets.py — the same method, the same metrics, two datasets: CIFAR-10 and a medical dataset (PathMNIST).

Every number is relative to the retrained model of its own dataset, so the two datasets are compared on the same scale
(how close each method gets to its own retrain, and at what fraction of its own retraining cost). The decision rule
uses ONE threshold, calibrated on the CIFAR-10 calibration clients and applied unchanged to the medical dataset.

Usage:
  python compare_datasets.py --cifar /mnt/d/ful_runs_p3 --medical /mnt/d/ful_runs_p6 [--name PathMNIST --sub phase4]
Outputs (default <medical>/figs_compare/): figM*_*.pdf/.png, table_datasets.{csv,md,tex}, captions_datasets.md
"""
import argparse
import math
import os

import numpy as np

import phase4_figures as F
import paper_figures as pf
from paper_figures import AXIS, INK, INK2, MUTED, SURFACE, WIDE_FIG, clean, fmt, mean_ci, mean_sd, save, write_table

plt = pf.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

STYLES = ((INK2, "o", "-"), (MUTED, "s", "--"))  # CIFAR-10, base médica
DS_STYLE = {}
MED = {"name": "PathMNIST"}
QUALITY = ["sparse3", "rule_cal", "sparse_ft", "fedrecover", "federaser", "naive_ft"]
COST = ["sparse3", "rule_cal", "sparse1", "fedrecover", "federaser", "naive_ft"]


def patch_legend(target, names, **kw):
    """legend with one column per group (Ours | Published methods | Baselines), bold titles, bar patches."""
    by = {}
    for n in names:
        by.setdefault(F.group_of(n), []).append(n)
    order = [g for g in F.GROUP_ORDER if g in by]
    L = max(len(by[g]) for g in order)
    h, lab = [], []
    for g in order:
        h.append(Line2D([], [], ls="none"))
        lab.append(g)
        for n in by[g]:
            hatch = "//" if n == "rule_cal" else None
            col = F.spec(n)[1]
            h.append(Patch(facecolor=SURFACE if hatch else col, edgecolor=col, hatch=hatch, lw=1.6))
            lab.append(F.spec(n)[0])
        for _ in range(L - len(by[g])):
            h.append(Line2D([], [], ls="none"))
            lab.append("")
    leg = target.legend(h, lab, ncol=len(order), frameon=False, handlelength=1.4, columnspacing=2.2, **kw)
    for t in leg.get_texts():
        if t.get_text() in order:
            t.set_fontweight("bold")
    return leg


def grouped_bars(ax, D, methods, fn, log=False):
    """x = dataset, one bar per method (mean ± 95% CI)."""
    names = list(D)
    width = 0.84 / len(methods)
    out = {}
    for j, m in enumerate(methods):
        xs, ms, los, his = [], [], [], []
        for g, ds in enumerate(names):
            recs = D[ds]
            if not F.has(recs, m):
                continue
            vals = clean([fn(r, m) for r in recs])
            if not vals:
                continue
            if log:
                lm, lh, _ = mean_ci([math.log10(max(v, F.FLOOR)) for v in vals])
                mm, lo, hi = 10 ** lm, 10 ** (lm - lh), 10 ** (lm + lh)
            else:
                mm, hh, _ = mean_ci(vals)
                lo, hi = mm - hh, mm + hh
            xs.append(g - 0.42 + width * (j + 0.5))
            ms.append(mm)
            los.append(mm - lo)
            his.append(hi - mm)
            out.setdefault(m, {})[ds] = mm
        col = F.spec(m)[1]
        hatch = "//" if m == "rule_cal" else None
        ax.bar(xs, ms, width=width * 0.92, color=SURFACE if hatch else col, edgecolor=col if hatch else SURFACE,
               hatch=hatch, lw=1.6, yerr=[los, his], error_kw=dict(ecolor=INK2, lw=1.1))
    ax.set_xticks(range(len(names)), names)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
    return out


def figM1_alignment(D, dest, figs, notes):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    methods = [m for m in ("naive", "sparse1", "sparse3") if all(F.has(r, m) for r in D.values())]
    width = 0.8 / len(methods)
    res = {}
    for j, m in enumerate(methods):
        for g, (ds, recs) in enumerate(D.items()):
            mm, hh, _ = mean_ci([F.cosT(r, m) for r in recs])
            x = g - 0.4 + width * (j + 0.5)
            ax.bar([x], [mm], width=width * 0.92, color=F.spec(m)[1], edgecolor=SURFACE, lw=1.5, yerr=[hh],
                   error_kw=dict(ecolor=INK2, lw=1.1))
            ax.annotate(f"{mm:.2f}", (x, mm + hh), textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=13, color=INK2)
            res.setdefault(m, {})[ds] = mm
    ax.set_xticks(range(len(D)), list(D))
    ax.set_ylabel("Alignment (cosine)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, None)
    h = [Patch(facecolor=F.spec(m)[1], edgecolor=SURFACE, label=F.spec(m)[0]) for m in methods]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(h), frameon=False)
    save(fig, dest, "figM1_alignment", figs)
    notes["M1"] = res


def figM2_quality(D, dest, figs, notes):
    methods = [m for m in QUALITY if any(F.has(r, m) for r in D.values())]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.4))
    notes["M2"] = {}
    for ax, key, ylabel in ((axes[0], "d_acc_target", F.ACC_GAP), (axes[1], "mia_gap", F.MIA_GAP)):
        notes["M2"][key] = grouped_bars(ax, D, methods, lambda r, m, k=key: F.absM(r, m, k))
        ax.set_ylabel(ylabel + " (lower is better)")
    patch_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, dest, "figM2_unlearning_quality", figs)


def figM3_cost(D, dest, figs, notes):
    methods = [m for m in COST if any(F.has(r, m) for r in D.values())]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.4))
    notes["M3"] = {}
    for ax, key, ylabel, log in ((axes[0], "rel_seconds", "Time relative to retrain (log)", True),
                                 (axes[1], "rel_comm", "Rounds online relative to retrain", False)):
        notes["M3"][key] = grouped_bars(ax, D, methods, lambda r, m, k=key: F.M(r, m, k), log=log)
        ax.axhline(1, color=INK, lw=1.2, ls="--")
        ax.set_ylabel(ylabel)
    patch_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, dest, "figM3_cost", figs)


def figM4_permeation(D, dest, figs, notes):
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIG)
    notes["M4"] = {}
    rng = np.random.default_rng(0)
    for ax, key, f, ylabel in ((axes[0], "angle_true", 180 / math.pi, "Rotation of the influence (deg)"),
                               (axes[1], "log_amp_true", 1.0, "Amplification ln A")):
        for g, (ds, recs) in enumerate(D.items()):
            col, mk, _ = DS_STYLE[ds]
            vals = np.array(clean([r["indices_true"][key] * f for r in recs]))
            ax.boxplot([vals], positions=[g], widths=0.5, showfliers=False,
                       medianprops=dict(color=INK, lw=2), boxprops=dict(color=AXIS), whiskerprops=dict(color=AXIS),
                       capprops=dict(color=AXIS))
            ax.plot(g + rng.uniform(-0.15, 0.15, len(vals)), vals, mk, color=col, ms=6, alpha=0.6, ls="none")
            notes["M4"].setdefault(ds, {})[key] = mean_sd(vals.tolist())
        ax.set_xticks(range(len(D)), list(D))
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[1].axhline(0, color=INK, lw=1, ls=":")
    save(fig, dest, "figM4_permeation", figs)


def figM5_failures(D, dest, figs, notes):
    methods = [m for m in ("sparse3", "rule_cal", "fedrecover", "federaser", "naive_ft") if
               any(F.has(r, m) for r in D.values())]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    notes["M5"] = grouped_bars(ax, D, methods, lambda r, m: 100.0 * (F.absM(r, m, "d_acc_target") > F.FAIL))
    ax.set_ylabel(f"Failed removals, % (gap > {F.FAIL:g})")
    patch_legend(fig, methods, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, dest, "figM5_failures", figs)


def figM6_tradeoff(D, dest, figs, notes):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), sharex=True)
    notes["M6"] = {}
    for ax, fn, ylabel in ((axes[0], lambda r, n: F.cosT(r, n), "Alignment (cosine)"),
                           (axes[1], lambda r, n: F.absM(r, n, "d_acc_target"), F.ACC_GAP)):
        for ds, recs in D.items():
            col, mk, ls = DS_STYLE[ds]
            sched = sorted({int(n[6:]) for n in recs[0]["methods"] if F.is_sched(n)})
            pts = []
            for m in sched:
                n = f"sparse{m}"
                x, _, _ = mean_ci([F.M(r, n, "rel_seconds") for r in recs])
                y, yh, _ = mean_ci([fn(r, n) for r in recs])
                pts.append((x, y, yh, m))
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, ls=ls, zorder=1)
            for x, y, yh, m in pts:
                ax.errorbar([x], [y], yerr=[yh], fmt=mk, color=F.ramp(m), ms=11, mec=SURFACE, mew=1.2,
                            ecolor=F.ramp(m), elinewidth=1.8, zorder=3)
            notes["M6"].setdefault(ds, {})[ylabel] = pts
        ax.axvline(1, color=INK, lw=1.2, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Time relative to retrain")
        ax.set_ylabel(ylabel)
    sched_all = sorted({int(n[6:]) for recs in D.values() for n in recs[0]["methods"] if F.is_sched(n)})
    h = [Line2D([], [], color=DS_STYLE[ds][0], lw=2, ls=DS_STYLE[ds][2], marker=DS_STYLE[ds][1], label=ds) for ds in D]
    h += [Line2D([], [], color=F.ramp(m), marker="o", ls="none", ms=10, label=f"m = {m}") for m in sched_all]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(h), frameon=False)
    save(fig, dest, "figM6_schedule_tradeoff", figs)


def table(D, dest):
    rows = []
    for ds, recs in D.items():
        for m in ["sparse3", "sparse1", "rule_cal", "sparse_ft", "fedrecover", "federaser", "naive_ft", "naive",
                  "oracle"]:
            if not F.has(recs, m):
                continue
            g = [F.absM(r, m, "d_acc_target") for r in recs]
            cos = mean_sd([F.cosT(r, m) for r in recs]) if f"cos_{m}" in recs[0]["trajectory"][-1] else (
                float("nan"), float("nan"), 0)
            rows.append([ds, F.spec(m)[0], fmt(*cos[:2]), fmt(*mean_sd(g)[:2]),
                         fmt(*mean_sd([F.absM(r, m, "mia_gap") for r in recs])[:2]),
                         fmt(*mean_sd([F.M(r, m, "test_acc") for r in recs])[:2]),
                         fmt(*mean_sd([F.M(r, m, "rel_seconds") for r in recs])[:2]),
                         f"{np.mean([F.M(r, m, 'comm_rounds') for r in recs]):.1f}",
                         f"{100 * np.mean([x > F.FAIL for x in clean(g)]):.0f}%"])
    write_table(dest, "table_datasets", "Same method, two datasets (mean ± sd over removals; gaps are absolute)",
                ["Dataset", "Method", "Alignment (cos)", "Acc. gap D_k", "MIA gap", "Test acc.", "Time / retrain",
                 "Rounds online", "Failures"], rows)


def captions(D, notes, dest, figs, thr):
    def num(ds, m, key, d=3):
        recs = D[ds]
        if not F.has(recs, m):
            return "n/a"
        vals = [F.cosT(r, m) for r in recs] if key == "cos" else (
            [F.M(r, m, key) for r in recs] if key in ("rel_seconds", "rel_comm") else [F.absM(r, m, key) for r in recs])
        mm, hh, _ = mean_ci(vals)
        return f"{mm:.{d}f} ± {hh:.{d}f}"

    sizes = ", ".join(f"{ds}: {len(r)} removals from {len({x['run'] for x in r})} runs" for ds, r in D.items())
    C = {}
    C["figM1_alignment"] = ("Alignment between the estimated and the true influence at round T, per dataset. " +
                            "; ".join(f"{ds}: ours (m = 3) {num(ds, 'sparse3', 'cos')}, ours (m = 1) "
                                      f"{num(ds, 'sparse1', 'cos')}, naive subtraction {num(ds, 'naive', 'cos')}"
                                      for ds in D) + ".")
    C["figM2_unlearning_quality"] = ("Distance to each dataset's own retrained model (absolute gaps). Accuracy gap on "
                                     "D_k: " + "; ".join(f"{ds}: ours (m = 3) {num(ds, 'sparse3', 'd_acc_target')}, "
                                                         f"ours (rule) {num(ds, 'rule_cal', 'd_acc_target')}, ours + FT "
                                                         f"{num(ds, 'sparse_ft', 'd_acc_target')}, FedRecover "
                                                         f"{num(ds, 'fedrecover', 'd_acc_target')}" for ds in D) + ".")
    C["figM3_cost"] = ("Cost relative to each dataset's own retraining (time: geometric mean). " +
                       "; ".join(f"{ds}: ours (m = 3) {num(ds, 'sparse3', 'rel_seconds', 2)}× time, "
                                 f"{num(ds, 'sparse3', 'rel_comm', 2)}× rounds online; FedRecover "
                                 f"{num(ds, 'fedrecover', 'rel_seconds', 2)}× time" for ds in D) + ".")
    m4 = notes.get("M4", {})
    C["figM4_permeation"] = ("True permeation of the removed client's influence (from the exact retrain): rotation "
                             "between the true influence and the naive sum, and amplification. " + "; ".join(
                                 f"{ds}: rotation {v['angle_true'][0]:.1f}° ± {v['angle_true'][1]:.1f}°, ln A "
                                 f"{v['log_amp_true'][0]:+.2f} ± {v['log_amp_true'][1]:.2f}" for ds, v in m4.items())
                             + ".")
    C["figM5_failures"] = (f"Share of removals with an accuracy gap above {F.FAIL:g}. The rule uses one threshold "
                           f"(ν ≤ {thr:.3g}) calibrated on CIFAR-10 and applied unchanged to {MED['name']}.")
    C["figM6_schedule_tradeoff"] = ("The schedule m (exact JVP every m rounds) moves cost and quality the same way on "
                                    "both datasets.")
    lines = [f"# Captions — CIFAR-10 and {MED['name']}", "", sizes, ""]
    for f in figs:
        lines += [f"**{f}** — {C.get(f, '')}", ""]
    with open(os.path.join(dest, "captions_datasets.md"), "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", required=True, help="pasta das execuções do CIFAR-10 (com pNN/phase4/k*.json)")
    ap.add_argument("--medical", required=True, help="pasta das execuções da base médica (com pNN/<sub>/k*.json)")
    ap.add_argument("--name", default="PathMNIST", help="nome da base médica nas figuras")
    ap.add_argument("--sub", default="phase4", help="subpasta dos resultados da base médica (phase4 ou unlearn)")
    ap.add_argument("--dest")
    a = ap.parse_args()
    D = {}
    MED["name"] = a.name
    datasets = (("CIFAR-10", "phase4", a.cifar), (a.name, a.sub, a.medical))
    for (ds, _, _), st in zip(datasets, STYLES):
        DS_STYLE[ds] = st
    for ds, sub, out in datasets:
        recs = F.load(out, None, sub)
        if not recs:
            raise SystemExit(f"nenhum {sub}/k*.json em {out}")
        D[ds] = recs
    cifar = D["CIFAR-10"]
    thr, _ = F.calibrate([r for r in cifar if r["calib"]] or cifar, cifar[0]["main"])  # um limiar, do CIFAR-10
    for recs in D.values():
        for r in recs:
            r["thresholds_cal"] = thr
            r["decision_cal"] = F.add_rule(r, thr, r["main"], "rule_cal")
    dest = a.dest or os.path.join(a.medical, "figs_compare")
    os.makedirs(dest, exist_ok=True)
    figs, notes = [], {}
    for fn in (figM1_alignment, figM2_quality, figM3_cost, figM4_permeation, figM5_failures, figM6_tradeoff):
        fn(D, dest, figs, notes)
    table(D, dest)
    captions(D, notes, dest, figs, thr["nu_green"])
    print(f"[compare] limiar da regra (CIFAR-10): nu <= {thr['nu_green']:.3g}")
    for ds, recs in D.items():
        print(f"[compare] {ds}: {len(recs)} remoções de {len({r['run'] for r in recs})} execuções")
    print(f"[compare] -> {dest}")
    for f in figs:
        print("  ", f)


if __name__ == "__main__":
    main()
