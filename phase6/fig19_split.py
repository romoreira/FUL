"""
fig19_split.py: Figure 19 (traceability) as two separate panels with larger fonts.

Data, statistics and curves are exactly those of phase4_figures.fig19_traceability (same records,
same pf.band mean and 95% CI, same clipping, colors and line styles). Only layout and font sizes change.

Usage:
  python fig19_split.py --out /mnt/d/ful_runs_p3 --dest <dir> [--prefix cifar_] [--stacked]
Outputs: <prefix>fig19_traceability-a.pdf/.png (alignment), <prefix>fig19_traceability-b.pdf/.png (relative error)
"""
import argparse
import os

import numpy as np

import paper_figures as pf
import phase4_figures as p4
from phase4_figures import INK, Line2D, MaxNLocator, load, plt, spec

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_runs(path, runs=None):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return p4.load(path, runs, "phase4")
    except TypeError:
        return p4.load(path, runs)
LABEL, TICK, LEGEND = 22, 20, 19
FIGSIZE = (7.0, 5.6)


def panel(recs, names, key, ylabel, path, legend=True):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for n in names:
        lab, col, _ = spec(n)
        b = pf.band([[row.get(f"{key}_{n}", float("nan")) for row in r["trajectory"]] for r in recs])
        if b is None:
            continue
        lo, hi = (np.clip(b[2], -1, 1), np.clip(b[3], -1, 1)) if key == "cos" else (b[2], b[3])
        ax.fill_between(b[0], lo, hi, color=col, alpha=0.14, lw=0)
        ax.plot(b[0], b[1], color=col, ls="--" if n == "naive" else "-")
    if key == "err":
        ax.axhline(1, color=INK, lw=1, ls=":")
    ax.set_xlabel("Communication round", fontsize=LABEL)
    ax.set_ylabel(ylabel, fontsize=LABEL)
    ax.tick_params(labelsize=TICK)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [Line2D([], [], color=spec(n)[1], lw=3, ls="--" if n == "naive" else "-") for n in names]
    if legend:
        ax.legend(handles, [spec(n)[0] for n in names], loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                  frameon=False, fontsize=LEGEND, handlelength=2.0, columnspacing=1.4, borderaxespad=0.2)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--dest", default=".")
    ap.add_argument("--prefix", default="cifar_")
    ap.add_argument("--stacked", action="store_true", help="panel (b) without legend, for one panel above the other")
    a = ap.parse_args()
    recs = load_runs(a.out, a.runs)
    main_ = recs[0]["main"]
    names = [n for n in (main_, "sparse1", "server", "naive") if f"cos_{n}" in recs[0]["trajectory"][0]]
    os.makedirs(a.dest, exist_ok=True)
    base = os.path.join(a.dest, a.prefix + "fig19_traceability")
    panel(recs, names, "cos", "Alignment (cosine)", base + "-a")
    panel(recs, names, "err", "Relative error", base + "-b", legend=not a.stacked)
    print(f"{len(recs)} removals -> {base}-a.pdf, {base}-b.pdf")
    for n in names:
        m, h, _ = pf.mean_ci([p4.cosT(r, n) for r in recs])
        print(f"  final alignment {spec(n)[0]}: {m:.3f} ± {h:.3f}")


if __name__ == "__main__":
    main()
