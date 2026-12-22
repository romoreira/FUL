"""fig26_split.py: Figure 26 (pre-removal indices) as panels a, b, c plus a legend file.
Data, calibration and statistics as in phase4_figures (calibrate on the calibration clients, add_rule, fig26_indices)."""
import argparse, math, os
import phase4_figures as p4
from phase4_figures import (ACC_GAP, INK, STATUS, Line2D, _decision_scatter, absM, calibrate, add_rule, clean, load,
                            pearson, plt)

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_runs(path, runs=None):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return p4.load(path, runs, "phase4")
    except TypeError:
        return p4.load(path, runs)
LABEL, TICK, LEGEND, TITLE = 22, 20, 19, 22

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--dest", default="."); ap.add_argument("--prefix", default="cifar_")
a = ap.parse_args()
recs = load_runs(a.out); main = recs[0]["main"]
calib = [r for r in recs if r["calib"]]
thr, info = calibrate(calib or recs, main)
print("threshold nu <=", thr["nu_green"], "P <=", thr["P_green"], "| calibration removals:", len(calib))
for r in recs:
    r["thresholds_cal"] = thr
    r["decision_cal"] = add_rule(r, thr, main, "rule_cal")
dacc = lambda r: absM(r, main, "d_acc_target")  # noqa: E731
base = os.path.join(a.dest, a.prefix + "fig26_index_validation")


def finish(ax, title, xlabel, ylabel, path):
    ax.set_title(title, fontweight="normal", fontsize=TITLE)
    ax.set_xlabel(xlabel, fontsize=LABEL); ax.set_ylabel(ylabel, fontsize=LABEL)
    ax.tick_params(labelsize=TICK)
    ax.figure.savefig(path + ".pdf", bbox_inches="tight"); ax.figure.savefig(path + ".png", bbox_inches="tight", dpi=300)
    plt.close(ax.figure)


# (a) estimated vs true permeation
fig, ax = plt.subplots(figsize=(6.0, 4.8))
xf, yf = (lambda r: r["indices_true"]["rho_true"]), (lambda r: r["geometry"][main]["rho"])
_decision_scatter(ax, recs, xf, yf)
xs, ys = [xf(r) for r in recs], [yf(r) for r in recs]
pts = clean(xs + ys)
lo, hi = min(pts) * 0.97, max(pts) * 1.03
ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls="--")
r1, _ = pearson(xs, ys)
finish(ax, f"r = {r1:.2f}", "True permeation ρ", "Estimated permeation ρ̂", base + "-a")

# (b) nu vs accuracy gap of a direct removal
fig, ax = plt.subplots(figsize=(6.0, 4.8))
_decision_scatter(ax, recs, lambda r: max(r["indices"]["nu"], 1e-3), dacc)
if math.isfinite(thr["nu_green"]):
    ax.axvline(thr["nu_green"], color=INK, lw=1.6, ls="--")
ax.set_xscale("log")
from matplotlib.ticker import NullFormatter
ax.xaxis.set_minor_formatter(NullFormatter())  # label only the decades, as in the original
r2, _ = pearson([math.log(max(r["indices"]["nu"], 1e-3)) for r in recs], [dacc(r) for r in recs])
finish(ax, f"r = {r2:.2f}", "Index ν (before removal)", ACC_GAP + ", direct", base + "-b")

# (c) P_k vs accuracy gap of a direct removal
fig, ax = plt.subplots(figsize=(6.0, 4.8))
_decision_scatter(ax, recs, lambda r: r["indices"]["P_k"], dacc)
if math.isfinite(thr["P_green"]):
    ax.axvline(thr["P_green"], color=INK, lw=1.6, ls="--")
r3, _ = pearson([r["indices"]["P_k"] for r in recs], [dacc(r) for r in recs])
used = {r["decision_cal"] for r in recs}
handles = [Line2D([], [], marker=mk, color=col, ls="none", ms=13, label=lab) for c, (col, mk, lab) in STATUS.items() if c in used]
handles.append(Line2D([], [], color=INK, lw=1.8, ls="--", label="Decision threshold"))
ax.legend(handles=handles, loc="upper left", ncol=1, frameon=False, fontsize=LEGEND - 1, handlelength=1.6,
          borderaxespad=0.3, labelspacing=0.3)
finish(ax, f"r = {r3:.2f}", "Index P_k (before removal)", ACC_GAP + ", direct", base + "-c")
print("r:", round(r1, 2), round(r2, 2), round(r3, 2))

