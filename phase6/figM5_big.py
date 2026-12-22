"""figM5_big.py: failed removals per dataset with larger fonts; data, rule and statistics as in compare_datasets.figM5_failures
(one threshold calibrated on the CIFAR-10 calibration clients, applied unchanged to PathMNIST)."""
import argparse, os
import phase4_figures as F
from compare_datasets import grouped_bars
from paper_figures import SURFACE
from phase4_figures import Line2D, Patch, plt

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_runs(path, runs=None):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return F.load(path, runs, "phase4")
    except TypeError:
        return F.load(path, runs)
LABEL, TICK, LEGEND = 22, 20, 17

ap = argparse.ArgumentParser()
ap.add_argument("--cifar", required=True); ap.add_argument("--medical", required=True); ap.add_argument("--dest", default=".")
a = ap.parse_args()
D = {"CIFAR-10": load_runs(a.cifar), "PathMNIST": load_runs(a.medical)}
cifar = D["CIFAR-10"]
thr, _ = F.calibrate([r for r in cifar if r["calib"]] or cifar, cifar[0]["main"])
print("threshold nu <=", thr["nu_green"])
for recs in D.values():
    for r in recs:
        r["thresholds_cal"] = thr
        r["decision_cal"] = F.add_rule(r, thr, r["main"], "rule_cal")
methods = [m for m in ("sparse3", "rule_cal", "fedrecover", "federaser", "naive_ft") if any(F.has(r, m) for r in D.values())]
fig, ax = plt.subplots(figsize=(7.0, 5.6))
out = grouped_bars(ax, D, methods, lambda r, m: 100.0 * (F.absM(r, m, "d_acc_target") > F.FAIL))
for m, v in out.items():
    print(m, {k: round(x, 1) for k, x in v.items()})
ax.set_ylabel(f"Failed removals, % (gap > {F.FAIL:g})", fontsize=LABEL)
ax.tick_params(labelsize=TICK)

# grouped legend (Ours | Published methods | Baselines), as compare_datasets.patch_legend
by = {}
for n in methods:
    by.setdefault(F.group_of(n), []).append(n)
order = [g for g in F.GROUP_ORDER if g in by]
L = max(len(by[g]) for g in order)
h, lab = [], []
for g in order:
    h.append(Line2D([], [], ls="none")); lab.append(g)
    for n in by[g]:
        hatch = "//" if n == "rule_cal" else None
        col = F.spec(n)[1]
        h.append(Patch(facecolor=SURFACE if hatch else col, edgecolor=col, hatch=hatch, lw=1.6)); lab.append(F.spec(n)[0])
    for _ in range(L - len(by[g])):
        h.append(Line2D([], [], ls="none")); lab.append("")
leg = ax.legend(h, lab, ncol=len(order), frameon=False, handlelength=1.1, handletextpad=0.4, columnspacing=0.7, fontsize=LEGEND,
                loc="upper center", bbox_to_anchor=(0.5, -0.12))
for t in leg.get_texts():
    if t.get_text() in order:
        t.set_fontweight("bold")
path = os.path.join(a.dest, "figM5_failures")
fig.savefig(path + ".pdf", bbox_inches="tight"); fig.savefig(path + ".png", bbox_inches="tight", dpi=300)
