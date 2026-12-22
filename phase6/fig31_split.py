"""fig31_split.py: Figure 31 as panels a (amplification) and b (rotation); data as in phase4_figures.fig31_amplification."""
import argparse, math, os
import numpy as np
import phase4_figures as p4
from phase4_figures import INK, ORANGE, SURFACE, Line2D, clean, load, plt, spec

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_runs(path, runs=None):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return p4.load(path, runs, "phase4")
    except TypeError:
        return p4.load(path, runs)
LABEL, TICK, LEGEND = 22, 20, 19

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--dest", default="."); ap.add_argument("--prefix", default="cifar_")
a = ap.parse_args()
recs = load_runs(a.out); main = recs[0]["main"]
names = [n for n in ("sparse1", main) if n in recs[0]["geometry"]]
base = os.path.join(a.dest, a.prefix + "fig31_amplification")
for suffix, key, tkey, xlabel, ylabel, legend in (
        ("-a", "log_amp", "log_amp_true", "True amplification ln A", "Estimated ln Â", True),
        ("-b", "angle_rad", "angle_true", "True angle (deg)", "Estimated angle (deg)", False)):
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    allv = []
    for n in names:
        lab, col, mk = spec(n)
        f = (180 / math.pi) if key == "angle_rad" else 1.0
        xs = [r["indices_true"][tkey] * f for r in recs]
        ys = [r["geometry"][n][key] * f for r in recs]
        ax.plot(xs, ys, mk, color=col, mec=SURFACE, mew=1.0, ms=9, ls="none", alpha=0.85)
        print(suffix, n, "bias", round(float(np.nanmean(np.array(ys) - np.array(xs))), 3))
        allv += clean(xs + ys)
    lo, hi = min(allv), max(allv)
    pad = 0.05 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, lw=1.2, ls="--")
    if key == "log_amp":
        ax.axhline(0, color=ORANGE, lw=1.6, ls="--")
    ax.set_xlabel(xlabel, fontsize=LABEL); ax.set_ylabel(ylabel, fontsize=LABEL)
    ax.tick_params(labelsize=TICK)
    if legend:
        h = [Line2D([], [], marker=spec(n)[2], color=spec(n)[1], ls="none", ms=12, label=spec(n)[0]) for n in names]
        h += [Line2D([], [], color=ORANGE, lw=2, ls="--", label="Naive subtraction"),
              Line2D([], [], color=INK, lw=1.6, ls="--", label="Perfect estimate")]
        ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=LEGEND,
                  handlelength=2.0, columnspacing=1.4, borderaxespad=0.2)
    fig.savefig(base + suffix + ".pdf", bbox_inches="tight"); fig.savefig(base + suffix + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)
