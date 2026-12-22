"""figM6_split.py: schedule trade-off (CIFAR-10 vs PathMNIST) as panels a (alignment) and b (accuracy gap).
Data and statistics as in compare_datasets.figM6_tradeoff."""
import argparse, os
import phase4_figures as F
import paper_figures as pf
from paper_figures import INK, INK2, MUTED, SURFACE, mean_ci
from phase4_figures import Line2D, plt

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_runs(path, runs=None):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return F.load(path, runs, "phase4")
    except TypeError:
        return F.load(path, runs)
LABEL, TICK, LEGEND = 17, 15, 15
DS_STYLE = {"CIFAR-10": (INK2, "o", "-"), "PathMNIST": (MUTED, "s", "--")}

ap = argparse.ArgumentParser()
ap.add_argument("--cifar", required=True); ap.add_argument("--medical", required=True); ap.add_argument("--dest", default=".")
a = ap.parse_args()
D = {"CIFAR-10": load_runs(a.cifar), "PathMNIST": load_runs(a.medical)}
base = os.path.join(a.dest, "figM6_schedule_tradeoff")
for suffix, fn, ylabel, legend in (("-a", lambda r, n: F.cosT(r, n), "Alignment (cosine)", True),
                                   ("-b", lambda r, n: F.absM(r, n, "d_acc_target"), F.ACC_GAP, False)):
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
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
        print(suffix, ds, len(recs), [(m, round(x, 2), round(y, 3)) for x, y, _, m in pts])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, ls=ls, zorder=1)
        for x, y, yh, m in pts:
            ax.errorbar([x], [y], yerr=[yh], fmt=mk, color=F.ramp(m), ms=11, mec=SURFACE, mew=1.2,
                        ecolor=F.ramp(m), elinewidth=1.8, zorder=3)
    ax.axvline(1, color=INK, lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.085, 3.2)  # same visible range as the two-panel original
    ax.set_xlabel("Time relative to retrain", fontsize=LABEL); ax.set_ylabel(ylabel, fontsize=LABEL)
    ax.tick_params(labelsize=TICK)
    sched_all = sorted({int(n[6:]) for recs in D.values() for n in recs[0]["methods"] if F.is_sched(n)})
    if suffix == "-a":  # datasets above (a), schedules above (b): same height, side by side
        h = [Line2D([], [], color=DS_STYLE[ds][0], lw=2, ls=DS_STYLE[ds][2], marker=DS_STYLE[ds][1], ms=10, label=ds)
             for ds in D]
        ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
                  fontsize=LEGEND, handlelength=2.4, columnspacing=1.6, borderaxespad=0.2)
    else:
        h = [Line2D([], [], color=F.ramp(m), marker="o", ls="none", ms=11, label=f"m = {m}") for m in sched_all]
        ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5, frameon=False,
                  fontsize=LEGEND, handlelength=0.8, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.2)
    fig.savefig(base + suffix + ".pdf", bbox_inches="tight"); fig.savefig(base + suffix + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)
