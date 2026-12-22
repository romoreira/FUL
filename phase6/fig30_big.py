"""fig30_big.py: Figure 30 (server-only ablation) with larger fonts; data and statistics as in phase4_figures.fig30_ablation."""
import argparse, os
import numpy as np
import phase4_figures as p4
from phase4_figures import INK2, SURFACE, VIOLET, Line2D, Patch, cosT, has, load, mean_ci, plt, spec

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_runs(path, runs=None):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return p4.load(path, runs, "phase4")
    except TypeError:
        return p4.load(path, runs)
LABEL, TICK, LEGEND = 22, 20, 18

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--dest", default="."); ap.add_argument("--prefix", default="cifar_")
a = ap.parse_args()
recs = load_runs(a.out); main = recs[0]["main"]
wins = sorted({x["window"] for x in recs[0]["ablation"]})
fig, ax = plt.subplots(figsize=(7.0, 5.6))
xs = np.arange(len(wins)); handles = []
for j, (comp, hatch, lab) in enumerate((("hutch", None, "Server-only, residual curvature"),
                                        ("identity", "//", "Server-only, no residual curvature"))):
    ms = [mean_ci([x["cos_T"] for r in recs for x in r["ablation"] if x["window"] == w and x["complement"] == comp]) for w in wins]
    print(comp, [round(m[0], 3) for m in ms])
    ax.bar(xs + (j - 0.5) * 0.39, [m[0] for m in ms], width=0.37, yerr=[m[1] for m in ms],
           color=VIOLET if hatch is None else SURFACE, edgecolor=VIOLET, hatch=hatch, lw=1.8,
           error_kw=dict(ecolor=INK2, lw=1.2))
    handles.append(Patch(facecolor=VIOLET if hatch is None else SURFACE, edgecolor=VIOLET, hatch=hatch, lw=1.8, label=lab))
for n, ls in ((main, "-"), ("sparse1", ":"), ("naive", "--")):
    if not has(recs, n):
        continue
    lab, col, _ = spec(n)
    mm, _, _ = mean_ci([cosT(r, n) for r in recs])
    print(n, round(mm, 3))
    ax.axhline(mm, color=col, lw=2, ls=ls)
    handles.append(Line2D([], [], color=col, lw=2.5, ls=ls, label=lab))
ax.set_xticks(xs, ["isotropic" if w == 0 else f"{w} pairs" for w in wins])
ax.set_xlabel("Secant window (server-only)", fontsize=LABEL)
ax.set_ylabel("Alignment (cosine)", fontsize=LABEL)
ax.tick_params(labelsize=TICK)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False,
          fontsize=LEGEND, handlelength=1.8, columnspacing=1.0, handletextpad=0.5)
ax.grid(axis="x", visible=False)
path = os.path.join(a.dest, a.prefix + "fig30_server_ablation")
fig.savefig(path + ".pdf", bbox_inches="tight"); fig.savefig(path + ".png", bbox_inches="tight", dpi=300)
