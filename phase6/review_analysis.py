#!/usr/bin/env python
"""
review_analysis.py: numbers, tables and figures requested in the co-author review, computed only from the
per-removal results already on disk (pNN/phase4/k*.json and, for PathMNIST, pNN/done.json). No training, no GPU.

  M01      communication, computation and storage (analytic, FP32, point to point) + measured client computation
  M02-C    error decomposition (direction vs magnitude) for every schedule m, at T and per round
  M02-D    stability diagnostic stored by phase6.py (largest client, rounds 0, T/2, T-1)
  M04-A/B  reference model of each method; parameter distance and predictive KL to the reference
  M05-A    oracle scalar correction (best possible rescaling, knowing the retrain)
  M06-A/E  failures of the rule with numerators, denominators and confidence intervals
  M06-B    non-finite indices (fallback cases)
  M06-C    threshold robustness: other calibration clients, whole federations held out, reverse transfer
  M06-D    nu against simpler indices (P_k, ln A): missed and unnecessary fine-tuning, failures, cost, AUC, sweep
  M07-A/B/C federation-level bootstrap CIs, paired differences between methods, Fig. 4 with cluster bands

Usage (from phase6/, with the torch environment):
  python review_analysis.py --cifar /mnt/d/ful_runs_p3 --medical /mnt/d/ful_runs_p6 --dest /mnt/d/fedriver_review

Outputs in --dest: summary.md (every number, grouped by review item), tables/*.tex and *.csv, figs/*.pdf|png.
Options: --boot (bootstrap resamples, default 10000), --seed, --no-full (skip the 3-index calibration in M06-C,
the slowest part), --params-cifar / --params-medical (trainable parameters of the CNN).
"""
import argparse
import csv
import itertools
import json
import math
import os
from collections import Counter

import numpy as np

import paper_figures as pf
import phase4_figures as F
from phase4 import decide
from phase4_figures import Line2D, plt

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
INF = math.inf
KEY2THR = {"nu": "nu_green", "P_k": "P_green", "log_amp": "amp_green"}
METHODS = ["sparse3", "rule_cal", "sparse_ft", "fedrecover", "federaser", "naive_ft", "ft_only", "naive", "original"]
PAIRS = [("rule_cal", "fedrecover"), ("rule_cal", "naive_ft"), ("rule_cal", "ft_only"),
         ("sparse_ft", "fedrecover"), ("sparse_ft", "naive_ft"), ("sparse3", "fedrecover")]
SCHED = ["naive", "server", "sparse1", "sparse2", "sparse3", "sparse5", "sparse10"]


# ----------------------------------------------------------------------------- basics
def load_runs(path):
    """phase4_figures.load, with or without its `sub` argument (both versions of that script)."""
    try:
        return F.load(path, None, "phase4")
    except TypeError:
        return F.load(path)


def label(n):
    try:
        return F.spec(n)[0]
    except Exception:  # noqa: BLE001
        return n


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


class Report:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, s=""):
        print(s)
        self.f.write(s + "\n")
        self.f.flush()


class Boot:
    """bootstrap over federations (clusters): resample the federations with replacement and pool their removals."""

    def __init__(self, recs, B, seed):
        runs = sorted({r["run"] for r in recs})
        self.g = np.array([runs.index(r["run"]) for r in recs])
        self.G = len(runs)
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, self.G, size=(B, self.G))
        self.C = np.stack([np.bincount(d, minlength=self.G) for d in self.draws]).astype(float)  # B x G
        self.members = [np.flatnonzero(self.g == j) for j in range(self.G)]

    def mean(self, v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        if not ok.any():
            return (float("nan"),) * 3
        S = np.bincount(self.g[ok], weights=v[ok], minlength=self.G)
        N = np.bincount(self.g[ok], minlength=self.G).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            st = (self.C @ S) / (self.C @ N)
        lo, hi = np.nanpercentile(st, [2.5, 97.5])
        return float(S.sum() / N.sum()), float(lo), float(hi)

    def curve(self, V):
        """V: removals x rounds -> mean and pointwise 95% band per round."""
        V = np.asarray(V, float)
        ok = np.isfinite(V)
        S = np.zeros((self.G, V.shape[1]))
        N = np.zeros((self.G, V.shape[1]))
        np.add.at(S, self.g, np.where(ok, V, 0.0))
        np.add.at(N, self.g, ok.astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            st = (self.C @ S) / (self.C @ N)
            m = S.sum(0) / N.sum(0)
        lo, hi = np.nanpercentile(st, [2.5, 97.5], axis=0)
        return m, lo, hi

    def index_sets(self, n):
        for d in self.draws[:n]:
            yield np.concatenate([self.members[j] for j in d])


def ci(t, d=3):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def pct(t, d=1):
    return f"{100 * t[0]:.{d}f}% [{100 * t[1]:.{d}f}, {100 * t[2]:.{d}f}]"


def binom_cdf(x, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))


def bisect(g, lo=0.0, hi=1.0, it=80):
    """root of an increasing function g on [lo, hi]."""
    for _ in range(it):
        mid = (lo + hi) / 2
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(x, n, a=0.05):
    lo = 0.0 if x == 0 else bisect(lambda p: (1 - binom_cdf(x - 1, n, p)) - a / 2)
    hi = 1.0 if x == n else bisect(lambda p: a / 2 - binom_cdf(x, n, p))
    return lo, hi


def count_str(k, n):
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% (Clopper-Pearson 95% CI {100 * lo:.1f}-{100 * hi:.1f}%)"


def auc(scores, labels):
    """P(score of a failing removal > score of a non-failing one), ties count 1/2 (Mann-Whitney)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_tex(path, header, rows, align):
    esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")  # noqa: E731
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"\\begin{{tabular}}{{{align}}}\n\\toprule\n")
        f.write(" & ".join(esc(h) for h in header) + r" \\" + "\n\\midrule\n")
        for row in rows:
            if row == "MIDRULE":
                f.write("\\midrule\n")
            else:
                f.write(" & ".join(esc(c) for c in row) + r" \\" + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


# ----------------------------------------------------------------------------- rule helpers
def thr_for(key, c):
    g = dict(nu_green=INF, P_green=INF, amp_green=INF)
    g[KEY2THR[key]] = c
    return F.rule_thresholds(g)


def calib_single(recs, key, main):
    """same objective as phase4_figures.calibrate, with one index: fewest failures sent to direct removal,
    then fewest successful removals sent to fine-tuning; ties -> larger threshold."""
    fail = [F.absM(r, main, "d_acc_target") > F.FAIL for r in recs]
    v = sorted({r["indices"][key] for r in recs if finite(r["indices"][key])})
    cands = [INF] + sorted(((a + b) / 2 for a, b in zip(v[:-1], v[1:])), reverse=True)
    best = None
    for c in cands:
        thr = thr_for(key, c)
        cats = [decide(r["indices"], thr) for r in recs]
        missed = sum(f and k == "direct" for f, k in zip(fail, cats))
        extra = sum((not f) and k != "direct" for f, k in zip(fail, cats))
        if best is None or (missed, extra) < best[0]:
            best = ((missed, extra), c)
    return best[1], thr_for(key, best[1])


def evaluate(recs, thr, main, name="_eval"):
    cats = [F.add_rule(r, thr, main, name) for r in recs]
    fail_direct = [F.absM(r, main, "d_acc_target") > F.FAIL for r in recs]
    return dict(
        n=len(recs),
        failures=int(sum(F.absM(r, name, "d_acc_target") > F.FAIL for r in recs)),
        direct=int(sum(c == "direct" for c in cats)),
        fallback=int(sum(c == "fallback" for c in cats)),
        missed=int(sum(f and c == "direct" for f, c in zip(fail_direct, cats))),
        unnecessary=int(sum((not f) and c != "direct" for f, c in zip(fail_direct, cats))),
        rel_seconds=float(np.nanmean([F.M(r, name, "rel_seconds") for r in recs])),
        rounds=float(np.nanmean([F.M(r, name, "comm_rounds") for r in recs])),
        acc_gap=float(np.nanmean([F.absM(r, name, "d_acc_target") for r in recs])),
    )


def thr_str(thr):
    parts = [f"{k}<={thr[g]:.4g}" for k, g in KEY2THR.items() if math.isfinite(thr[g])]
    return ", ".join(parts) if parts else "no index (always direct)"


# ----------------------------------------------------------------------------- figures
def save(fig, path):
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig19_cluster(recs, boot, main, dest, rep):
    """Fig. 4 again, with 95% bands from the federation bootstrap (same style as fig19_split.py --stacked)."""
    names = [n for n in (main, "sparse1", "server", "naive") if f"cos_{n}" in recs[0]["trajectory"][0]]
    T = min(len(r["trajectory"]) for r in recs)
    t = np.array([recs[0]["trajectory"][i]["t"] for i in range(T)])
    for suffix, key, ylabel in (("-a", "cos", "Alignment (cosine)"), ("-b", "err", "Relative error")):
        fig, ax = plt.subplots(figsize=(7.0, 5.6))
        for n in names:
            lab, col, _ = F.spec(n)
            V = [[row.get(f"{key}_{n}", float("nan")) for row in r["trajectory"][:T]] for r in recs]
            V = np.array([[x if finite(x) else np.nan for x in v] for v in V])
            m, lo, hi = boot.curve(V)
            if key == "cos":
                lo, hi = np.clip(lo, -1, 1), np.clip(hi, -1, 1)
            ax.fill_between(t, lo, hi, color=col, alpha=0.14, lw=0)
            ax.plot(t, m, color=col, ls="--" if n == "naive" else "-")
            old = pf.band([[row.get(f"{key}_{n}", float("nan")) for row in r["trajectory"]] for r in recs])
            if old is not None:
                rep(f"  {key} {label(n)} at T: mean {m[-1]:.3f}, cluster band [{lo[-1]:.3f}, {hi[-1]:.3f}], "
                    f"previous band [{old[2][-1]:.3f}, {old[3][-1]:.3f}]")
        if key == "err":
            ax.axhline(1, color=F.INK, lw=1, ls=":")
        ax.set_xlabel("Communication round", fontsize=22)
        ax.set_ylabel(ylabel, fontsize=22)
        ax.tick_params(labelsize=20)
        ax.xaxis.set_major_locator(F.MaxNLocator(integer=True))
        if suffix == "-a":
            h = [Line2D([], [], color=F.spec(n)[1], lw=3, ls="--" if n == "naive" else "-") for n in names]
            ax.legend(h, [label(n) for n in names], loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                      frameon=False, fontsize=19, handlelength=2.0, columnspacing=1.4, borderaxespad=0.2)
        save(fig, os.path.join(dest, "cifar_fig19_traceability_cluster" + suffix))


def fig_index_tradeoff(D, main, marks, dest, rep):
    """share of removals sent to fine-tuning against final failures, sweeping the threshold of each index."""
    fig, axes = plt.subplots(1, len(D), figsize=(7.0 * len(D), 5.6))
    axes = np.atleast_1d(axes)
    styles = {"nu": ("ν", F.INK, "-"), "P_k": ("P̂_k", F.ORANGE, "--"), "log_amp": ("ln Â", pf.MUTED, ":")}
    for ax, (ds, recs) in zip(axes, D.items()):
        for key, (lab, col, ls) in styles.items():
            v = sorted({r["indices"][key] for r in recs if finite(r["indices"][key])})
            cands = [-INF] + v + [INF]
            xs, ys = [], []
            for c in cands:
                e = evaluate(recs, thr_for(key, c), main)
                xs.append(100 * (e["n"] - e["direct"]) / e["n"])
                ys.append(100 * e["failures"] / e["n"])
            order = np.argsort(xs, kind="mergesort")
            ax.plot(np.array(xs)[order], np.array(ys)[order], color=col, ls=ls, lw=2.2, label=lab)
            for target in (0.0, 1.0, 2.0):
                ok = [x for x, y in zip(xs, ys) if y <= target + 1e-9]
                rep(f"  {ds}, {lab}: smallest share sent to FT with failures <= {target:.0f}%: "
                    f"{min(ok):.0f}%" if ok else f"  {ds}, {lab}: failures <= {target:.0f}% not reachable")
            if key in marks:
                e = evaluate(recs, marks[key], main)
                ax.plot([100 * (e["n"] - e["direct"]) / e["n"]], [100 * e["failures"] / e["n"]], "o", color=col,
                        ms=10, mec="white", mew=1.2)
        ax.set_title(ds, fontsize=19)
        ax.set_xlabel("Removals sent to fine-tuning (%)", fontsize=17)
        ax.set_ylabel("Failed removals (%)", fontsize=17)
        ax.tick_params(labelsize=15)
    axes[0].legend(fontsize=15, frameon=False, title="Index (dot: calibrated)", title_fontsize=13)
    save(fig, os.path.join(dest, "index_tradeoff"))


def fig_error_decomposition(D, boots, dest):
    """per round: magnitude ratio ||I_hat||/||I|| (a) and direction error sqrt(1 - cos^2) (b)."""
    names = [n for n in ("naive", "sparse1", "sparse3") if all(f"cos_{n}" in rs[0]["trajectory"][0] for rs in D.values())]
    ls = dict(zip(D, ("-", "--")))
    for suffix, ylabel in (("-a", "Magnitude ratio ‖Î‖ / ‖I‖"), ("-b", "Direction error √(1 − cos²)")):
        fig, ax = plt.subplots(figsize=(7.0, 5.6))
        for ds, recs in D.items():
            T = min(len(r["trajectory"]) for r in recs)
            t = np.array([recs[0]["trajectory"][i]["t"] for i in range(T)])
            for n in names:
                col = F.spec(n)[1]
                V = []
                for r in recs:
                    row = []
                    for x in r["trajectory"][:T]:
                        c, nn, it = x.get(f"cos_{n}"), x.get(f"norm_{n}"), x.get("I_true_norm")
                        if suffix == "-a":
                            row.append(nn / it if finite(nn) and finite(it) and it > 0 else np.nan)
                        else:
                            row.append(math.sqrt(max(0.0, 1 - c * c)) if finite(c) else np.nan)
                    V.append(row)
                m, lo, hi = boots[ds].curve(np.array(V, float))
                keep = t >= 1
                ax.fill_between(t[keep], lo[keep], hi[keep], color=col, alpha=0.12, lw=0)
                ax.plot(t[keep], m[keep], color=col, ls=ls[ds], lw=2.2)
        if suffix == "-a":
            ax.axhline(1, color=F.INK, lw=1, ls=":")
        ax.set_xlabel("Communication round", fontsize=17)
        ax.set_ylabel(ylabel, fontsize=17)
        ax.tick_params(labelsize=15)
        if suffix == "-a":
            h = [Line2D([], [], color=F.spec(n)[1], lw=3) for n in names]
            h += [Line2D([], [], color=F.INK, lw=2, ls=ls[ds]) for ds in D]
            ax.legend(h, [label(n) for n in names] + list(D), loc="lower center", bbox_to_anchor=(0.5, 1.01),
                      ncol=3, frameon=False, fontsize=14, handlelength=2.2, columnspacing=1.2)
        save(fig, os.path.join(dest, "error_decomposition" + suffix))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", required=True)
    ap.add_argument("--medical", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-full", action="store_true", help="skip the 3-index calibration in M06-C")
    ap.add_argument("--params-cifar", type=int, default=117866)
    ap.add_argument("--params-medical", type=int, default=80873)
    a = ap.parse_args()
    tabs, figs = os.path.join(a.dest, "tables"), os.path.join(a.dest, "figs")
    os.makedirs(tabs, exist_ok=True)
    os.makedirs(figs, exist_ok=True)
    rep = Report(os.path.join(a.dest, "summary.md"))

    cifar, path = load_runs(a.cifar), load_runs(a.medical)
    main_ = cifar[0]["main"]
    D = {"CIFAR-10": cifar, "PathMNIST": path}
    params = {"CIFAR-10": a.params_cifar, "PathMNIST": a.params_medical}
    calib = [r for r in cifar if r["calib"]]
    held = [r for r in cifar if not r["calib"]]

    rep("# Review analysis (computed from the per-removal JSONs)\n")
    for ds, recs in D.items():
        rep(f"- {ds}: {len(recs)} removals, {len({r['run'] for r in recs})} federations, "
            f"clients {sorted({r['k'] for r in recs})}")
    rep(f"- CIFAR-10 calibration removals: {len(calib)} (clients {sorted({r['k'] for r in calib})}, "
        f"federations {sorted({r['run'] for r in calib})}); held out: {len(held)}")

    # paper rule: calibrated on the CIFAR-10 calibration clients, applied unchanged to both datasets
    thr_paper, info = F.calibrate(calib, main_)
    for r in cifar + path:
        F.add_rule(r, thr_paper, main_, "rule_cal")
    rep(f"- paper rule: {thr_str(thr_paper)} ({info})\n")

    SETS = [("CIFAR-10 held-out", held), ("CIFAR-10 all", cifar), ("PathMNIST all", path)]
    boots = {name: Boot(recs, a.boot, a.seed) for name, recs in SETS}
    boots_ds = {"CIFAR-10": boots["CIFAR-10 all"], "PathMNIST": boots["PathMNIST all"]}

    # ------------------------------------------------------------------ M06-A / M06-E
    rep("## M06-A / M06-E: failures of FedRIVER-Rule (accuracy gap > 0.05)\n")
    for name, recs in SETS:
        k = sum(F.absM(r, "rule_cal", "d_acc_target") > F.FAIL for r in recs)
        fb = boots[name].mean([float(F.absM(r, "rule_cal", "d_acc_target") > F.FAIL) for r in recs])
        direct = sum(r["methods"]["rule_cal"].get("picked") == main_ for r in recs)
        rep(f"- {name}: {count_str(k, len(recs))}; federation bootstrap {pct(fb)}; "
            f"direct removals {direct}/{len(recs)} = {100 * direct / len(recs):.0f}%")
    rep("")

    # ------------------------------------------------------------------ M04-A
    rep("## M04-A: reference model of each method (oracle = retrain T rounds, oracle_long = retrain T+R)\n")
    for ds, recs in D.items():
        for n in METHODS:
            c = Counter(r["methods"][n].get("reference", "?") for r in recs if n in r["methods"])
            rep(f"- {ds}, {label(n)}: {dict(c)}")
    rep("")

    # ------------------------------------------------------------------ M04-B / M04-C / M07-A
    rep("## M04-B / M04-C / M07-A: fidelity to the reference retrain, mean [95% federation-bootstrap CI]\n")
    rep("eps = ||w - w_ref|| / ||w_T - v_T|| (distance to the reference retrain, normalized by the true influence at T); "
        "KL = KL(p_ref || p_method) on the test set, averaged over samples.\n")
    metrics = [("acc_gap", lambda r, n: F.absM(r, n, "d_acc_target"), 3),
               ("mia_gap", lambda r, n: F.absM(r, n, "mia_gap"), 3),
               ("eps", lambda r, n: F.M(r, n, "eps"), 3),
               ("kl", lambda r, n: F.M(r, n, "kl"), 4),
               ("fail", lambda r, n: float(F.absM(r, n, "d_acc_target") > F.FAIL)
                if finite(F.M(r, n, "d_acc_target")) else float("nan"), 3),
               ("test_acc", lambda r, n: F.M(r, n, "test_acc"), 3),
               ("rel_seconds", lambda r, n: F.M(r, n, "rel_seconds"), 2),
               ("rel_client", lambda r, n: F.M(r, n, "rel_client"), 2),
               ("comm_rounds", lambda r, n: F.M(r, n, "comm_rounds"), 1)]
    rows_csv, tex_rows = [], []
    for name, recs in SETS:
        rep(f"### {name}\n")
        rep("| Method | Ref. | " + " | ".join(m[0] for m in metrics) + " |")
        rep("|---" * (len(metrics) + 2) + "|")
        if name != "CIFAR-10 held-out":
            tex_rows.append([name] + [""] * 6)
        for n in METHODS:
            if not any(n in r["methods"] for r in recs):
                continue
            refs = Counter(r["methods"][n].get("reference", "?") for r in recs if n in r["methods"])
            ref = "T/T+R" if len(refs) > 1 else {"oracle": "T", "oracle_long": "T+R"}.get(next(iter(refs)), "?")
            vals = {}
            for mname, fn, d in metrics:
                t = boots[name].mean([fn(r, n) for r in recs])
                vals[mname] = t
                rows_csv.append([name, n, mname, *t])
            rep(f"| {label(n)} | {ref} | " + " | ".join(ci(vals[m], d) for m, _, d in metrics) + " |")
            if name != "CIFAR-10 held-out":
                kf = int(round(vals["fail"][0] * len(recs)))
                tex_rows.append([label(n), ref, f"{vals['acc_gap'][0]:.3f}", f"{vals['mia_gap'][0]:.3f}",
                                 f"{vals['eps'][0]:.2f}", f"{vals['kl'][0]:.4f}", f"{kf}/{len(recs)}"])
        rep("")
    write_csv(os.path.join(tabs, "fidelity.csv"), ["set", "method", "metric", "mean", "ci_lo", "ci_hi"], rows_csv)
    write_tex(os.path.join(tabs, "fidelity.tex"),
              ["Method", "Ref.", "Acc. gap", "MIA gap", "Param. dist.", "KL", "Fail."], tex_rows, "llrrrrr")

    # ------------------------------------------------------------------ M07-C
    rep("## M07-C: paired differences (A - B per removal; negative = A closer to its reference retrain)\n")
    rows_csv, tex_rows = [], []
    for name, recs in SETS:
        rep(f"### {name}\n")
        for A, Bm in PAIRS:
            if not (all(A in r["methods"] for r in recs) and all(Bm in r["methods"] for r in recs)):
                continue
            parts = []
            for mname, key in (("acc_gap", "d_acc_target"), ("mia_gap", "mia_gap"), ("eps", "eps"), ("kl", "kl")):
                if mname in ("acc_gap", "mia_gap"):
                    va = np.array([F.absM(r, A, key) for r in recs])
                    vb = np.array([F.absM(r, Bm, key) for r in recs])
                else:
                    va = np.array([F.M(r, A, key) for r in recs])
                    vb = np.array([F.M(r, Bm, key) for r in recs])
                diff = boots[name].mean(va - vb)
                closer = boots[name].mean(np.where(np.isfinite(va - vb), (va < vb).astype(float), np.nan))
                d = 4 if mname == "kl" else 3
                parts.append(f"{mname}: diff {ci(diff, d)}, A closer in {pct(closer, 0)}")
                rows_csv.append([name, A, Bm, mname, *diff, *closer])
                if mname == "acc_gap":
                    tex_rows.append([name, f"{label(A)} vs {label(Bm)}", f"{diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]",
                                     f"{100 * closer[0]:.0f}% [{100 * closer[1]:.0f}, {100 * closer[2]:.0f}]"])
            rep(f"- {label(A)} vs {label(Bm)}: " + "; ".join(parts))
        rep("")
    write_csv(os.path.join(tabs, "paired.csv"), ["set", "A", "B", "metric", "diff", "diff_lo", "diff_hi",
                                                 "A_closer", "closer_lo", "closer_hi"], rows_csv)
    write_tex(os.path.join(tabs, "paired.tex"), ["Set", "Comparison", "Acc. gap difference", "A closer"],
              tex_rows, "llrr")

    # ------------------------------------------------------------------ M07-B
    rep("## M07-B: Fig. 4 with federation-bootstrap bands (figs/cifar_fig19_traceability_cluster-a/b)\n")
    fig19_cluster(cifar, boots["CIFAR-10 all"], main_, figs, rep)
    for ds, recs in D.items():
        for n in (main_, "naive"):
            rep(f"- {ds}, final alignment {label(n)}: {ci(boots_ds[ds].mean([F.cosT(r, n) for r in recs]))}")
    rep("")

    # ------------------------------------------------------------------ M02-C / M05-A
    rep("## M02-C / M05-A: error of each estimate at T, decomposed as e^2 = (1 - c^2) + (a - c)^2\n")
    rep("c = cos(I_hat, I), a = ||I_hat|| / ||I||, e = ||I_hat - I|| / ||I||. sqrt(1 - c^2) is the error left after the "
        "best possible rescaling of I_hat (oracle scalar, knows the retrain); (a - c)^2 is the part due to magnitude.\n")
    rows_csv, tex_rows = [], []
    for ds, recs in D.items():
        rep(f"### {ds}\n")
        rep("| Estimate | cos c | magnitude ratio a | error e | oracle-scaled error sqrt(1-c^2) | direction share of e^2 |")
        rep("|---|---|---|---|---|---|")
        tex_rows.append([ds] + [""] * 5)
        worst = 0.0
        for n in [x for x in SCHED if f"cos_{x}" in recs[0]["trajectory"][-1]]:
            c = np.array([r["trajectory"][-1].get(f"cos_{n}", np.nan) for r in recs], float)
            e = np.array([r["trajectory"][-1].get(f"err_{n}", np.nan) for r in recs], float)
            nn = np.array([r["trajectory"][-1].get(f"norm_{n}", np.nan) for r in recs], float)
            it = np.array([r["trajectory"][-1].get("I_true_norm", np.nan) for r in recs], float)
            av = nn / it
            worst = max(worst, float(np.nanmax(np.abs(e ** 2 - (1 + av ** 2 - 2 * av * c)))))
            dvec = np.sqrt(np.clip(1 - c ** 2, 0, None))
            share = (1 - c ** 2) / e ** 2
            b = boots_ds[ds]
            vals = [b.mean(c), b.mean(av), b.mean(e), b.mean(dvec), b.mean(share)]
            rep(f"| {label(n)} | " + " | ".join(ci(v) for v in vals) + " |")
            rows_csv += [[ds, n, k, *v] for k, v in zip(("cos", "a", "err", "err_oracle_scalar", "dir_share"), vals)]
            tex_rows.append([label(n)] + [f"{v[0]:.3f}" for v in vals])
        rep(f"\nconsistency check max |e^2 - (1 + a^2 - 2ac)| = {worst:.2e} (should be ~0)\n")
        e3 = np.array([F.errT(r, main_) for r in recs])
        cn = np.array([F.cosT(r, "naive") for r in recs])
        orc = np.sqrt(np.clip(1 - cn ** 2, 0, None))
        rep(f"- M05-A: FedRIVER (m=3) error {ci(boots_ds[ds].mean(e3))} vs naive subtraction with the oracle scalar "
            f"{ci(boots_ds[ds].mean(orc))}; difference {ci(boots_ds[ds].mean(e3 - orc))}; FedRIVER lower in "
            f"{pct(boots_ds[ds].mean((e3 < orc).astype(float)), 0)} of removals")
        for n in ("sparse1", main_):
            if n not in recs[0]["geometry"]:
                continue
            g_, t_ = [r["geometry"][n] for r in recs], [r["indices_true"] for r in recs]
            dang = [math.degrees(g["angle_rad"] - t["angle_true"]) if finite(g["angle_rad"]) and finite(t["angle_true"])
                    else float("nan") for g, t in zip(g_, t_)]
            damp = [g["log_amp"] - t["log_amp_true"] if finite(g["log_amp"]) and finite(t["log_amp_true"])
                    else float("nan") for g, t in zip(g_, t_)]
            rep(f"- {label(n)}: angle bias {ci(boots_ds[ds].mean(dang), 1)} deg, ln A bias {ci(boots_ds[ds].mean(damp))}, "
                f"under-scaled (ln A bias < 0) in {sum(x < 0 for x in damp if finite(x))}/{len(recs)}")
        rep("")
    write_csv(os.path.join(tabs, "error_decomposition.csv"), ["dataset", "estimate", "quantity", "mean", "lo", "hi"],
              rows_csv)
    write_tex(os.path.join(tabs, "error_decomposition.tex"),
              ["Estimate", "cos", "Magnitude ratio", "Error", "Oracle-scaled error", "Direction share"],
              tex_rows, "lrrrrr")
    fig_error_decomposition(D, boots_ds, figs)
    rep("figures: figs/error_decomposition-a (magnitude ratio per round), -b (direction error per round)\n")

    # ------------------------------------------------------------------ M06-B
    rep("## M06-B: indices that are not finite (zero denominators -> fallback)\n")
    for ds, recs in D.items():
        bad = Counter(k for r in recs for k in ("nu", "P_k", "log_amp", "rho") if not finite(r["indices"][k]))
        smin = min((r["indices"]["S_norm"] for r in recs if finite(r["indices"]["S_norm"])), default=float("nan"))
        imin = min((r["indices"]["I_norm"] for r in recs if finite(r["indices"]["I_norm"])), default=float("nan"))
        rep(f"- {ds}: non-finite {dict(bad) or 'none'}; min ||S|| = {smin:.3g}, min ||I_hat|| = {imin:.3g}")
    rep("")

    # ------------------------------------------------------------------ M06-D
    rep("## M06-D: nu against simpler indices, all calibrated on the paper's calibration removals\n")
    cands = {"never FT": thr_for("nu", INF), "always FT": thr_for("nu", -INF)}
    marks = {}
    for key in ("nu", "P_k", "log_amp"):
        c, thr = calib_single(calib, key, main_)
        cands[f"{key} only"] = thr
        marks[key] = thr
        rep(f"- calibrated {key}: threshold {c:.4g}")
    cands["nu and P_k"] = F.rule_thresholds(dict(nu_green=marks["nu"]["nu_green"], P_green=marks["P_k"]["P_green"],
                                                 amp_green=INF))
    cands["paper procedure"] = thr_paper
    rows_csv, tex_rows = [], []
    for name, recs in (("CIFAR-10 held-out", held), ("PathMNIST all", path)):
        rep(f"\n### evaluated on {name}\n")
        rep("| Rule | missed FT | unnecessary FT | sent to FT | failures | mean acc gap | time | rounds online |")
        rep("|---|---|---|---|---|---|---|---|")
        tex_rows.append([name] + [""] * 6)
        for rname, thr in cands.items():
            e = evaluate(recs, thr, main_)
            ft = e["n"] - e["direct"]
            rep(f"| {rname} | {e['missed']} | {e['unnecessary']} | {ft}/{e['n']} | {e['failures']}/{e['n']} | "
                f"{e['acc_gap']:.3f} | {e['rel_seconds']:.2f} | {e['rounds']:.1f} |")
            rows_csv.append([name, rname, thr_str(thr), *e.values()])
            tex_rows.append([rname, e["missed"], e["unnecessary"], f"{100 * ft / e['n']:.0f}%",
                             f"{e['failures']}/{e['n']}", f"{e['rel_seconds']:.2f}", f"{e['rounds']:.1f}"])
    write_csv(os.path.join(tabs, "index_rules.csv"),
              ["set", "rule", "thresholds", "n", "failures", "direct", "fallback", "missed", "unnecessary",
               "rel_seconds", "rounds", "acc_gap"], rows_csv)
    write_tex(os.path.join(tabs, "index_rules.tex"),
              ["Rule", "Missed FT", "Unneeded FT", "Sent to FT", "Failures", "Time", "Rounds"], tex_rows, "lrrrrrr")
    rep("\nAUC of each index for predicting a failed direct removal (all removals, 95% federation-bootstrap CI):")
    for ds, recs in D.items():
        y = [F.absM(r, main_, "d_acc_target") > F.FAIL for r in recs]
        for key in ("nu", "P_k", "log_amp", "rho"):
            s = np.array([r["indices"][key] for r in recs], float)
            yy = np.array(y)
            bs = [auc(s[idx], yy[idx]) for idx in boots_ds[ds].index_sets(min(a.boot, 2000))]
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rep(f"- {ds}, {key}: AUC {auc(s, y):.3f} [{lo:.3f}, {hi:.3f}] ({sum(y)} failing direct removals)")
    rep("\nthreshold sweep (figs/index_tradeoff):")
    fig_index_tradeoff({"CIFAR-10": cifar, "PathMNIST": path}, main_, marks, figs, rep)
    rep("")

    # ------------------------------------------------------------------ M06-C
    rep("## M06-C: robustness of the threshold to the calibration set (all 3-element choices)\n")
    designs = [
        ("CIFAR-10 client triples", cifar, path, "PathMNIST", lambda r, s: r["k"] in s, sorted({r["k"] for r in cifar})),
        ("CIFAR-10 federation triples", cifar, path, "PathMNIST", lambda r, s: r["run"] in s,
         sorted({r["run"] for r in cifar})),
        ("PathMNIST federation triples (reverse transfer)", path, cifar, "CIFAR-10", lambda r, s: r["run"] in s,
         sorted({r["run"] for r in path})),
    ]
    rows_csv, tex_rows = [], []
    for dname, base, other, oname, member, units in designs:
        rules = ["nu only", "P_k only"] + ([] if a.no_full else ["paper procedure"])
        res = {(rn, ev): [] for rn in rules for ev in ("held-out", oname)}
        thrs = {rn: [] for rn in rules}
        for i, tri in enumerate(itertools.combinations(units, 3)):
            cal = [r for r in base if member(r, tri)]
            hold = [r for r in base if not member(r, tri)]
            for rn in rules:
                if rn == "nu only":
                    c, thr = calib_single(cal, "nu", main_)
                elif rn == "P_k only":
                    c, thr = calib_single(cal, "P_k", main_)
                else:
                    thr, _ = F.calibrate(cal, main_)
                    c = thr["nu_green"]
                thrs[rn].append(c)
                for ev, recs in (("held-out", hold), (oname, other)):
                    e = evaluate(recs, thr, main_)
                    res[(rn, ev)].append(e)
                    rows_csv.append([dname, "-".join(map(str, tri)), rn, thr_str(thr), ev, *e.values()])
            if (i + 1) % 20 == 0:
                print(f"  {dname}: {i + 1} splits", flush=True)
        rep(f"### {dname} ({len(thrs[rules[0]])} splits)\n")
        tex_rows.append([dname] + [""] * 6)
        for rn in rules:
            fin = [x for x in thrs[rn] if math.isfinite(x)]
            rep(f"- {rn}: threshold median {np.median(fin) if fin else float('nan'):.4g} "
                f"[{min(fin) if fin else float('nan'):.4g}, {max(fin) if fin else float('nan'):.4g}], "
                f"{len(thrs[rn]) - len(fin)} splits with no threshold (always direct)")
            for ev in ("held-out", oname):
                es = res[(rn, ev)]
                k = sum(e["failures"] for e in es)
                n = sum(e["n"] for e in es)
                le1 = sum(e["failures"] <= 1 for e in es)
                z = sum(e["failures"] == 0 for e in es)
                dsh = [100 * e["direct"] / e["n"] for e in es]
                tm = [e["rel_seconds"] for e in es]
                rep(f"  - on {ev}: pooled failures {k}/{n} = {100 * k / n:.2f}%; splits with 0 failures {z}/{len(es)}, "
                    f"with <= 1 failure {le1}/{len(es)}; direct removals median {np.median(dsh):.0f}% "
                    f"[{min(dsh):.0f}, {max(dsh):.0f}]; time median {np.median(tm):.2f}")
                tex_rows.append([rn, ev, f"{100 * k / n:.1f}%", f"{z}/{len(es)}", f"{le1}/{len(es)}",
                                 f"{np.median(dsh):.0f}%", f"{np.median(tm):.2f}"])
        rep("")
    write_csv(os.path.join(tabs, "calibration_splits.csv"),
              ["design", "split", "rule", "thresholds", "evaluated_on", "n", "failures", "direct", "fallback", "missed",
               "unnecessary", "rel_seconds", "rounds", "acc_gap"], rows_csv)
    write_tex(os.path.join(tabs, "calibration_splits.tex"),
              ["Rule", "Evaluated on", "Pooled failures", "Splits, 0 fail.", "Splits, <=1 fail.", "Direct", "Time"],
              tex_rows, "llrrrrr")

    # ------------------------------------------------------------------ M01
    rep("## M01: costs per removal (analytic communication: FP32, point to point, model-sized vectors)\n")
    rep("Vectors per remaining client: training or fine-tuning round 2 (model down, update up); transport round 3 "
        "(w_t and I_hat down, JVP up); curvature probe 4 (w_T and I_hat down, two HVPs up); FedRecover 2 per exact "
        "client update; FedEraser 2 per calibration round.\n")
    rows_csv, tex_rows = [], []
    for ds, recs in D.items():
        P = params[ds]
        N, T, R = recs[0]["N"], recs[0]["R"], recs[0]["ft_rounds"]
        nrem = N - 1
        J = float(np.nanmean([F.M(r, main_, "comm_rounds") for r in recs]))
        pft = float(np.mean([r["methods"]["rule_cal"].get("picked") != main_ for r in recs]))
        exact = [(r.get("fedrecover_counts") or {}).get("exact") for r in recs]
        exact = float(np.mean([x for x in exact if finite(x)])) if any(finite(x) for x in exact) else float("nan")
        fe_rounds = float(np.nanmean([F.M(r, "federaser", "comm_rounds") for r in recs]))
        per_client = {"naive": 0.0, "sparse3": 3 * J, "rule_cal": 3 * J + 4 + pft * 2 * R, "sparse_ft": 3 * J + 2 * R,
                      "naive_ft": 2 * R, "ft_only": 2 * R, "federaser": 2 * fe_rounds, "fedrecover": 2 * exact / nrem,
                      "oracle": 2 * T, "oracle_long": 2 * (T + R)}
        storage = (T + 1 + N * T) * P * 4 / 1e6
        rep(f"### {ds}: P = {P} parameters, N = {N}, T = {T}, R = {R}, transport rounds {J:.1f}, "
            f"rule sends {100 * pft:.0f}% to FT, FedRecover exact client updates {exact:.1f} per removal\n")
        rep(f"- server storage per training run: (T + 1 + N T) P x 4 bytes = {T + 1 + N * T} vectors = {storage:.1f} MB "
            f"(the same history FedEraser and FedRecover keep); clients keep only the seed of their batch order")
        rep(f"- curvature probe: {100 * float(np.nanmean([r['indices']['probe_units'] / r['cost_reference']['retrain_units'] for r in recs])):.2f}% "
            f"of the client computation of retraining\n")
        rep("| Method | vectors per client | total MB | x retrain (T) | measured client computation x retrain | rounds online |")
        rep("|---|---|---|---|---|---|")
        tex_rows.append([ds] + [""] * 5)
        b = boots_ds[ds]
        for n, v in per_client.items():
            mb = v * nrem * P * 4 / 1e6
            comp = b.mean([F.M(r, n, "rel_client") for r in recs]) if n in recs[0]["methods"] else (float("nan"),) * 3
            rnd = b.mean([F.M(r, n, "comm_rounds") for r in recs]) if n in recs[0]["methods"] else (float("nan"),) * 3
            rel = v / (2 * T)
            rep(f"| {label(n)} | {v:.1f} | {mb:.1f} | {rel:.2f} | {ci(comp, 2)} | {rnd[0]:.1f} |")
            rows_csv.append([ds, n, v, mb, rel, *comp, rnd[0]])
            tex_rows.append([label(n), f"{v:.1f}", f"{mb:.0f}", f"{rel:.2f}", f"{comp[0]:.2f}", f"{rnd[0]:.1f}"])
        rep("")
    write_csv(os.path.join(tabs, "costs.csv"), ["dataset", "method", "vectors_per_client", "MB", "x_retrain",
                                                "client_comp", "comp_lo", "comp_hi", "rounds_online"], rows_csv)
    write_tex(os.path.join(tabs, "costs.tex"),
              ["Method", "Vectors/client", "MB", "Comm. x retrain", "Comp. x retrain", "Rounds"], tex_rows, "lrrrrr")

    # ------------------------------------------------------------------ M02-D
    rep("## M02-D: stability diagnostic stored by phase6.py (largest client of each federation)\n")
    for ds, base in (("CIFAR-10", a.cifar), ("PathMNIST", a.medical)):
        rows = []
        for run in sorted({r["run"] for r in D[ds]}):
            p = os.path.join(base, run, "done.json")
            st = json.load(open(p)).get("stability") if os.path.exists(p) and os.path.getsize(p) > 0 else None
            if st:
                rows += [(run, st.get("client"), x["t"], x["lr_lam"], x["gain"]) for x in st["rounds"]]
        if not rows:
            rep(f"- {ds}: not measured")
            continue
        rep(f"- {ds}: {sum(x[3] < 2 for x in rows)}/{len(rows)} checkpoints with lr*lambda_max < 2; "
            f"{sum(x[4] < 1 for x in rows)}/{len(rows)} with local gain < 1")
        for t in sorted({x[2] for x in rows}):
            ll = [x[3] for x in rows if x[2] == t]
            gg = [x[4] for x in rows if x[2] == t]
            rep(f"  - round {t}: lr*lambda_max {np.mean(ll):.2f} +- {np.std(ll):.2f} (max {max(ll):.2f}); "
                f"gain {np.mean(gg):.2f} +- {np.std(gg):.2f} (max {max(gg):.2f})")
    rep(f"\ndone: {a.dest}")


if __name__ == "__main__":
    main()
