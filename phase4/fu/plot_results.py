"""
plot_results.py — gera os gráficos (PDF) e as tabelas (CSV + Markdown) do piloto / das execuções.

Lê só os arquivos pequenos de métricas (summary.json, metrics.jsonl, indices.json, targets.txt, cfg.json).
Não precisa de GPU nem dos .pt.

Uso:
  python plot_results.py --out /mnt/d/ful_runs                 # todas as execuções (p01, r01, ...)
  python plot_results.py --out /mnt/d/ful_runs --runs p01      # só algumas
Saída (padrão: <out>/plots/):
  relatorio.pdf                um PDF com todas as figuras e tabelas
  <run>_figN_*.pdf             cada figura separada
  tabelas.md, tab*.csv         as tabelas
Requer: numpy e matplotlib.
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
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter  # noqa: E402

# ----------------------------------------------------------------------------- estilo (paleta validada)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# cor segue a entidade (método), em ordem fixa
METHODS = ["propagated", "naive", "corrected_propagated", "corrected_naive", "corrected_original", "ga"]
COLOR = dict(zip(METHODS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
COLOR["original"] = MUTED          # referência: não fazer nada
COLOR["retrain"] = INK             # referência: gabarito
COLOR["retrain_long"] = INK        # referência dos métodos com correção: retrain com T+R rodadas
LABEL = {"propagated": "propagada", "naive": "ingênua", "corrected_propagated": "propagada + correção",
         "corrected_naive": "ingênua + correção", "corrected_original": "original + correção",
         "ga": "gradient ascent", "original": "original (nada)", "retrain": "retrain (gabarito)",
         "retrain_long": "retrain T+R (gabarito da correção)"}
ORDER = METHODS + ["original"]
SRC_LABEL = {"propagated": "propagada", "naive": "ingênua", "original": "original"}
SRC_METHOD = {"propagated": "corrected_propagated", "naive": "corrected_naive", "original": "corrected_original"}
PAGE = (11.69, 8.27)  # A4 paisagem

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 5, "figure.titlesize": 12, "figure.titleweight": "bold",
})


# ----------------------------------------------------------------------------- leitura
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


def finite(x):
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def load_run(path):
    run = dict(name=os.path.basename(path.rstrip("/")), path=path, cfg=jload(os.path.join(path, "cfg.json")))
    run["metrics"] = [m for m in jsonl(os.path.join(path, "metrics.jsonl")) if m.get("kind") == "train"]
    tpath = os.path.join(path, "targets.txt")
    run["targets_file"] = open(tpath).read().split() if os.path.exists(tpath) else []
    run["U"] = {}
    for d in sorted(glob.glob(os.path.join(path, "unlearn_k*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            print(f"[aviso] {d} sem summary.json (rode o analyze.py); ignorado")
            continue
        ucfg = jload(os.path.join(d, "cfg.json"))
        k = int(ucfg["target"])
        u = dict(dir=d, k=k, cfg=ucfg, summary=jload(os.path.join(d, "summary.json")),
                 steps=jsonl(os.path.join(d, "metrics.jsonl")))
        u["retrains"] = {}
        for rd in sorted(glob.glob(os.path.join(path, f"retrain_k{k}*"))):
            name = os.path.basename(rd)
            if name == f"retrain_k{k}" or name.startswith(f"retrain_k{k}_"):
                u["retrains"][name] = [m for m in jsonl(os.path.join(rd, "metrics.jsonl")) if m.get("kind") == "train"]
        run["U"][k] = u
    return run


# ----------------------------------------------------------------------------- utilidades de figura
def save(fig, pdf, dest, fname):
    fig.savefig(os.path.join(dest, fname), bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def methods_of(summary):
    return {m["model"]: {kk: num(v) for kk, v in m.items() if kk not in ("model", "reference")}
            for m in summary["methods"]}


def refs_of(summary):
    return {m["model"]: m.get("reference", "retrain") for m in summary["methods"]}


def band_floor(ax, floor, horizontal=False):
    if finite(floor):
        if horizontal:
            ax.axhspan(0, floor, color=GRID, alpha=0.6, lw=0, zorder=0)
        else:
            ax.axvspan(0, floor, color=GRID, alpha=0.6, lw=0, zorder=0)


def int_x(*axes):
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def note(ax, text):
    ax.text(0.99, 0.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MUTED)


def fmt(x):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NaN"
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, bool):
        return "sim" if x else "não"
    a = abs(x)
    if a != 0 and (a >= 1e4 or a < 1e-3):
        return f"{x:.2e}"
    return f"{x:.4f}"


# ----------------------------------------------------------------------------- figuras por execução
def fig_eps(run, pdf, dest):
    ks = sorted(run["U"])
    fig, axes = plt.subplots(1, len(ks), figsize=PAGE, squeeze=False)
    for ax, k in zip(axes[0], ks):
        s = run["U"][k]["summary"]
        M, RF = methods_of(s), refs_of(s)
        names = [m for m in ORDER if m in M]
        vals = [M[m]["eps"] for m in names]
        fin = [v for v in vals if finite(v)]
        xmax = min(max(fin + [1.0]) * 1.15, 10)
        band_floor(ax, num(s.get("floor")))
        y = np.arange(len(names))[::-1]
        for yi, m, v in zip(y, names, vals):
            if finite(v):
                ax.barh(yi, min(v, xmax), height=0.7, color=COLOR[m], edgecolor=SURFACE, lw=1.5)
                if v > xmax:
                    ax.text(xmax, yi, f" {fmt(v)} →", va="center", fontsize=7, color=INK2)
            else:
                ax.text(0.02, yi, "divergiu (NaN)", va="center", fontsize=7.5, color=INK2)
        ax.axvline(1, color=INK, lw=1, ls="--")
        ax.set_yticks(y, [LABEL[m] + (" *" if RF.get(m) == "retrain_long" else "") for m in names])
        ax.set_xlim(0, xmax)
        ax.set_xlabel("ε = ‖w − v_T‖ / ‖w_T − v_T‖")
        ax.set_title(f"cliente removido k = {k} · piso {fmt(num(s.get('floor')))}")
        ax.grid(axis="y", visible=False)
        if ax is not axes[0][0]:
            ax.set_yticklabels([])
        has_long = "retrain_long" in RF.values()
    fig.suptitle(f"{run['name']} · Erro em parâmetros em relação ao retrain (menor é melhor)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.01, "faixa cinza: variabilidade natural do SGD (retrain com outra ordem de batches)"
             " · tracejado: não fazer nada" + (" · * comparado ao retrain T+R" if has_long else ""),
             ha="center", fontsize=7.5, color=INK2)
    save(fig, pdf, dest, f"{run['name']}_fig1_erro_parametros.pdf")


def fig_functional(run, pdf, dest):
    ks = sorted(run["U"])
    rows = [("test_acc", "acurácia de teste"), ("acc_target", "acurácia nos dados de k (D_k)"),
            ("mia_gap", "gap de MIA (AUC − AUC do retrain)"), ("kl_vs_retrain", "KL(retrain ‖ modelo)")]
    fig, axes = plt.subplots(len(rows), len(ks), figsize=(PAGE[0], PAGE[1] * 1.25), squeeze=False)
    for c, k in enumerate(ks):
        M = methods_of(run["U"][k]["summary"])
        names = [m for m in ORDER if m in M]
        y = np.arange(len(names))[::-1]
        for r, (key, title) in enumerate(rows):
            ax = axes[r][c]
            ref = M.get("retrain", {}).get(key, float("nan"))
            for yi, m in zip(y, names):
                v = M[m].get(key, float("nan"))
                if key == "kl_vs_retrain" and finite(v) and v <= 0:
                    v = float("nan")
                if finite(v):
                    ax.plot([v], [yi], "o", color=COLOR[m], ms=6.5, mec=SURFACE, mew=1.2)
                else:
                    ax.text(0.02, yi, "NaN", transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=MUTED)
            if key == "kl_vs_retrain":
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(4))
            if key != "kl_vs_retrain" and finite(ref):
                ax.axvline(ref, color=INK, lw=1.2)
                ax.text(ref, y.max() + 0.6, " retrain", fontsize=7, color=INK, va="bottom")
            ref_l = M.get("retrain_long", {}).get(key, float("nan"))
            if key != "kl_vs_retrain" and finite(ref_l):
                ax.axvline(ref_l, color=INK, lw=1, ls="--")
                ax.text(ref_l, y.max() + 0.6, " T+R", fontsize=7, color=INK2, va="bottom", ha="left")
            ax.set_yticks(y, [LABEL[m] for m in names] if c == 0 else [""] * len(names))
            ax.set_ylim(-0.6, len(names) - 0.1)
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(f"k = {k}")
            if c == 0:
                ax.set_ylabel(title, fontsize=8, color=INK)
    fig.suptitle(f"{run['name']} · Métricas funcionais: o objetivo é ficar igual ao retrain "
                 "(linha cheia; tracejada = retrain T+R, alvo dos métodos com correção)")
    fig.tight_layout()
    save(fig, pdf, dest, f"{run['name']}_fig2_funcional.pdf")


def fig_trajectory(run, pdf, dest):
    ks = sorted(run["U"])
    fig, axes = plt.subplots(len(ks), 3, figsize=(PAGE[0], max(2.6 * len(ks), 4)), squeeze=False)
    for r, k in enumerate(ks):
        tr = run["U"][k]["summary"]["trajectory"]
        t = [d["t"] + 1 for d in tr]
        a0, a1, a2 = axes[r]
        a0.plot(t, [d["I_hat_norm"] for d in tr], color=COLOR["propagated"], label="‖Î(t)‖ propagado")
        a0.plot(t, [d["I_true_norm"] for d in tr], color=INK, ls="--", label="‖I(t)‖ verdadeiro (w_t − v_t)")
        a0.set_ylabel(f"k = {k}\nnorma", color=INK)
        a1.plot(t, [d["cos"] for d in tr], color=COLOR["propagated"])
        a1.axhline(0, color=AXIS, lw=1)
        a1.set_ylim(-1.05, 1.05)
        a2.plot(t, [d["rel_err"] for d in tr], color=COLOR["propagated"])
        a2.axhline(tr[0]["rel_err"], color=MUTED, lw=1, ls=":")
        a2.text(t[-1], tr[0]["rel_err"], " régua de ruído (t=1)", fontsize=7, color=MUTED, va="bottom", ha="right")
        a2.axhline(1, color=INK, lw=0.8, ls="--")
        if r == 0:
            a0.set_title("tamanho do saldo")
            a1.set_title("cos(Î, I verdadeiro)")
            a2.set_title("erro relativo ‖Î − I‖ / ‖I‖")
            a0.legend(loc="upper left", fontsize=7)
        int_x(a0, a1, a2)
        if r == len(ks) - 1:
            for a in (a0, a1, a2):
                a.set_xlabel("rodada")
    fig.suptitle(f"{run['name']} · Rastreabilidade: o saldo propagado acompanha o verdadeiro?")
    fig.tight_layout()
    save(fig, pdf, dest, f"{run['name']}_fig3_trajetoria.pdf")


def fig_dynamics(run, pdf, dest):
    ks = sorted(run["U"])
    rows = [("norms", "‖I‖ e ‖S‖"), ("rho_t", "ρ(t) = ‖I − S‖ / ‖I‖"),
            ("transport_gain", "ganho de transporte ‖J I‖ / ‖I‖"), ("lyap_log_growth", "Lyapunov: ln‖J z‖ por rodada"),
            ("bracket_theta", "θ do colchete (fração não-comutativa)")]
    fig, axes = plt.subplots(len(rows), len(ks), figsize=(PAGE[0], PAGE[1] * 1.3), squeeze=False, sharex="col")
    for c, k in enumerate(ks):
        P = [m for m in run["U"][k]["steps"] if m.get("kind") == "propagate"]
        t = [m["t"] + 1 for m in P]
        for r, (key, title) in enumerate(rows):
            ax = axes[r][c]
            if key == "norms":
                ax.plot(t, [m["I_norm"] for m in P], color=COLOR["propagated"], label="‖Î‖ (propagado)")
                ax.plot(t, [m["S_norm"] for m in P], color=COLOR["naive"], label="‖S‖ (soma simples)")
                if c == 0:
                    ax.legend(fontsize=7, loc="upper left")
            else:
                vals = [num(m.get(key)) for m in P]
                ax.plot(t, vals, color=COLOR["propagated"], marker="o" if len(t) < 15 else None, ms=3)
                if key == "transport_gain":
                    ax.axhline(1, color=INK, lw=0.8, ls="--")
                if key == "lyap_log_growth":
                    ax.axhline(0, color=INK, lw=0.8, ls="--")
            if r == 0:
                ax.set_title(f"k = {k}")
            if c == 0:
                ax.set_ylabel(title, fontsize=7.5, color=INK)
            int_x(ax)
            if r == len(rows) - 1:
                ax.set_xlabel("rodada")
    fig.suptitle(f"{run['name']} · Dinâmica da propagação (transporte > 1 amplifica; < 1 dissipa)")
    fig.tight_layout()
    save(fig, pdf, dest, f"{run['name']}_fig4_dinamica.pdf")


def fig_corrections(run, pdf, dest):
    ks = sorted(run["U"])
    fig, axes = plt.subplots(2, len(ks), figsize=PAGE, squeeze=False, sharex="col")
    for c, k in enumerate(ks):
        u = run["U"][k]
        s = u["summary"]
        M = methods_of(s)
        a0, a1 = axes[0][c], axes[1][c]
        band_floor(a0, num(s.get("floor")), horizontal=True)
        a0.axhline(1, color=INK, lw=0.8, ls="--")
        for src, curve in s.get("corrections", {}).items():
            m = SRC_METHOD.get(src, src)
            a0.plot(range(len(curve)), curve, color=COLOR.get(m, INK2), marker="o", ms=3, label=f"a partir da {SRC_LABEL.get(src, src)}")
        steps = [m for m in u["steps"] if m.get("kind") == "correct"]
        for src in s.get("corrections", {}):
            pts = [(m["j"] + 1, m["test_acc"]) for m in steps if m.get("src") == src]
            if pts:
                a1.plot(*zip(*pts), color=COLOR.get(SRC_METHOD.get(src, src), INK2), marker="o", ms=3)
        ref = M.get("retrain_long", M.get("retrain", {})).get("test_acc", float("nan"))
        if finite(ref):
            a1.axhline(ref, color=INK, lw=1.2)
            a1.text(0, ref, "retrain T+R" if "retrain_long" in M else "retrain", fontsize=7, va="bottom")
        a0.set_title(f"k = {k}" + (" (ε contra o retrain continuado)" if "retrain_long" in M else ""))
        a1.set_xlabel("rodadas de correção")
        int_x(a0, a1)
        if c == 0:
            a0.set_ylabel("ε em parâmetros", color=INK)
            a1.set_ylabel("acurácia de teste", color=INK)
            a0.legend(fontsize=7)
    fig.suptitle(f"{run['name']} · Rodadas de correção (só clientes restantes)")
    fig.tight_layout()
    save(fig, pdf, dest, f"{run['name']}_fig5_correcao.pdf")


def fig_ga(run, pdf, dest):
    ks = [k for k in sorted(run["U"]) if any(m.get("kind") == "ga" for m in run["U"][k]["steps"])]
    if not ks:
        return
    fig, axes = plt.subplots(2, len(ks), figsize=PAGE, squeeze=False, sharex="col")
    for c, k in enumerate(ks):
        G = [m for m in run["U"][k]["steps"] if m.get("kind") == "ga"]
        j = [m["j"] + 1 for m in G]
        acc = [num(m.get("test_acc")) for m in G]
        lk = [num(m.get("loss_k")) for m in G]
        axes[0][c].plot(j, acc, color=COLOR["ga"], marker="o", ms=3)
        good = [(a, b) for a, b in zip(j, lk) if finite(b) and b > 0]
        if good:
            axes[1][c].plot(*zip(*good), color=COLOR["ga"], marker="o", ms=3)
            axes[1][c].set_yscale("log")
        bad = [a for a, b in zip(j, acc) if not finite(b)]
        first_bad = next((a for a, b in zip(j, lk) if not finite(b)), None)
        if first_bad is not None:
            for ax in axes[:, c]:
                ax.axvline(first_bad, color=INK, lw=0.8, ls="--")
            axes[1][c].text(first_bad, 0.5, " NaN a partir daqui", transform=axes[1][c].get_xaxis_transform(),
                            fontsize=7, color=INK2)
        ref = methods_of(run["U"][k]["summary"]).get("retrain", {}).get("test_acc", float("nan"))
        if finite(ref):
            axes[0][c].axhline(ref, color=INK, lw=1.2)
            axes[0][c].text(1, ref, "retrain", fontsize=7, va="bottom")
        axes[0][c].set_title(f"k = {k}" + (f" ({len(bad)} passos NaN)" if bad else ""))
        axes[1][c].set_xlabel("passo de gradient ascent")
        int_x(axes[0][c], axes[1][c])
        if c == 0:
            axes[0][c].set_ylabel("acurácia de teste", color=INK)
            axes[1][c].set_ylabel("loss no cliente k (log)", color=INK)
    fig.suptitle(f"{run['name']} · Gradient ascent passo a passo (onde diverge)")
    fig.tight_layout()
    save(fig, pdf, dest, f"{run['name']}_fig6_gradient_ascent.pdf")


def client_stats(run):
    agg = {}
    for m in run["metrics"]:
        for i, cm in m["clients"].items():
            a = agg.setdefault(int(i), dict(u=[], cos=[], g=[], n=cm["n"], p=[]))
            a["u"].append(cm["u_norm"])
            a["cos"].append(cm["cos_global"])
            a["g"].append(cm["grad_norm"])
            a["p"].append(cm["p"])
    return {i: dict(n=a["n"], p=float(np.mean(a["p"])), u=float(np.mean(a["u"])), cos=float(np.mean(a["cos"])),
                    g=float(np.mean(a["g"]))) for i, a in sorted(agg.items())}


def fig_baseline(run, pdf, dest):
    cs = client_stats(run)
    targets = set(run["U"])
    fig = plt.figure(figsize=PAGE)
    gs = fig.add_gridspec(2, 2)
    a0 = fig.add_subplot(gs[0, :])
    t = [m["t"] + 1 for m in run["metrics"]]
    a0.plot(t, [m["test_acc"] for m in run["metrics"]], color=INK, lw=2, label="baseline (todos os clientes)")
    for k in sorted(run["U"]):
        for name, ms in run["U"][k]["retrains"].items():
            if ms and name == f"retrain_k{k}":
                tt = [m["t"] + 1 for m in ms]
                acc = [m["test_acc"] for m in ms]
                a0.plot(tt, acc, color=MUTED, lw=1)
                a0.text(tt[-1], acc[-1], f"  sem k={k}", fontsize=7, color=INK2, va="center")
    a0.set_xlabel("rodada")
    int_x(a0)
    a0.set_ylabel("acurácia de teste", color=INK)
    a0.set_title("Treino: baseline e retrains (gabaritos)")
    a0.legend(fontsize=7, loc="lower right")
    ids = list(cs)
    for ax, key, title in ((fig.add_subplot(gs[1, 0]), "u", "‖u‖ médio por cliente (injeção)"),
                           (fig.add_subplot(gs[1, 1]), "cos", "cos(Δ_i, Δ_g) médio por cliente")):
        cols = [COLOR["propagated"] if i in targets else AXIS for i in ids]
        ax.bar(ids, [cs[i][key] for i in ids], color=cols, edgecolor=SURFACE, lw=1.5)
        ax.set_xticks(ids, [str(i) for i in ids])
        ax.set_xlabel("cliente (azul = alvo removido)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{run['name']} · Baseline")
    fig.tight_layout()
    save(fig, pdf, dest, f"{run['name']}_fig0_baseline.pdf")


# ----------------------------------------------------------------------------- figuras entre execuções
def fig_rho(runs, pdf, dest):
    pts = [(r["name"], k, num(u["summary"]["indices"].get("rho")), num(u["summary"].get("rho_true")))
           for r in runs for k, u in r["U"].items()]
    pts = [p for p in pts if finite(p[2]) and finite(p[3])]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.5, 6))
    lo = min(min(p[2], p[3]) for p in pts) * 0.9
    hi = max(max(p[2], p[3]) for p in pts) * 1.1
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, ls="--")
    ax.text(hi, hi, "previsão perfeita ", ha="right", va="bottom", fontsize=7, color=MUTED, rotation=45,
            rotation_mode="anchor")
    ax.plot([p[3] for p in pts], [p[2] for p in pts], "o", color=COLOR["propagated"], ms=7, mec=SURFACE, mew=1.2)
    for name, k, rh, rt in pts:
        ax.annotate(f"{name} k={k}" if len(runs) > 1 else f"k={k}", (rt, rh), textcoords="offset points",
                    xytext=(5, 4), fontsize=7, color=INK2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("ρ verdadeiro (com o retrain)")
    ax.set_ylabel("ρ estimado (sem retrain)")
    ax.set_title("P2: o índice de permeação estimado acompanha o verdadeiro?")
    fig.tight_layout()
    save(fig, pdf, dest, "fig7_rho_estimado_vs_verdadeiro.pdf")


def fig_aggregate(runs, pdf, dest):
    if len(runs) < 2:
        return
    ks = sorted({k for r in runs for k in r["U"]})
    keys = [("eps", "ε em parâmetros"), ("mia_gap", "gap de MIA"), ("acc_target", "acurácia em D_k")]
    fig, axes = plt.subplots(len(keys), len(ks), figsize=(PAGE[0], PAGE[1] * 1.1), squeeze=False)
    for c, k in enumerate(ks):
        for r, (key, title) in enumerate(keys):
            ax = axes[r][c]
            names = [m for m in ORDER + ["retrain", "retrain_long"]]
            for xi, m in enumerate(names):
                vals = [methods_of(run["U"][k]["summary"]).get(m, {}).get(key, float("nan"))
                        for run in runs if k in run["U"]]
                vals = [v for v in vals if finite(v)]
                if vals:
                    jitter = np.linspace(-0.15, 0.15, len(vals))
                    ax.plot(xi + jitter, vals, "o", color=COLOR[m], ms=4, alpha=0.8)
                    ax.plot([xi - 0.25, xi + 0.25], [np.mean(vals)] * 2, color=INK, lw=1.5)
            ax.set_xticks(range(len(names)), [LABEL[m] for m in names] if r == len(keys) - 1 else [""] * len(names),
                          rotation=35, ha="right")
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(f"k = {k} ({sum(1 for run in runs if k in run['U'])} execuções)")
            if c == 0:
                ax.set_ylabel(title, color=INK)
    fig.suptitle("Todas as execuções: pontos = execuções, traço = média")
    fig.tight_layout()
    save(fig, pdf, dest, "fig8_agregado.pdf")


# ----------------------------------------------------------------------------- tabelas
def tables(runs):
    T = {}
    rows = []
    for r in runs:
        for k, u in sorted(r["U"].items()):
            M, RF = methods_of(u["summary"]), refs_of(u["summary"])
            for m in ORDER + ["retrain", "retrain_long"]:
                if m not in M:
                    continue
                v = M[m]
                ref = M.get(RF.get(m, "retrain"), M.get("retrain", {}))
                rows.append(dict(execucao=r["name"], k=k, metodo=LABEL[m],
                                 referencia="T+R" if RF.get(m) == "retrain_long" else "T",
                                 eps=v.get("eps"), piso=num(u["summary"].get("floor")),
                                 KL=v.get("kl_vs_retrain"), acc_teste=v.get("test_acc"), acc_Dk=v.get("acc_target"),
                                 delta_acc_Dk=v.get("acc_target", float("nan")) - ref.get("acc_target", float("nan")),
                                 MIA_AUC=v.get("mia_auc"), gap_MIA=v.get("mia_gap")))
    T["tab1_metodos"] = ("Métodos: erro em parâmetros e métricas funcionais", rows)

    rows = []
    for r in runs:
        for k, u in sorted(r["U"].items()):
            I, s = u["summary"]["indices"], u["summary"]
            tr = s["trajectory"]
            gs = s.get("ga_vs_scaled", {})
            rows.append(dict(execucao=r["name"], k=k, P_k=num(I.get("P_k")), rho=num(I.get("rho")),
                             rho_verdadeiro=num(s.get("rho_true")), rho_star=num(I.get("rho_star")),
                             rho_sym=num(I.get("rho_sym")), amplificacao=num(I.get("amplification")),
                             angulo_rad=num(I.get("angle_rad")), rho_magnus=num(I.get("rho_magnus")),
                             nu=num(I.get("nu")), C_k=num(I.get("C_k")), lyapunov=num(I.get("lyapunov")),
                             theta_colchete=num(I.get("bracket_theta_mean")), piso=num(s.get("floor")),
                             erro_I_t1=tr[0]["rel_err"], erro_I_T=tr[-1]["rel_err"], cos_I_T=tr[-1]["cos"],
                             GA_residuo=num(gs.get("resid_norm")), GA_previsto=num(gs.get("pred_norm"))))
    T["tab2_indices"] = ("Índices por cliente removido", rows)

    rows = []
    for r in runs:
        for k, u in sorted(r["U"].items()):
            M = methods_of(u["summary"])
            ref = M.get("retrain", {})
            p, n, o = M.get("propagated", {}), M.get("naive", {}), M.get("original", {})
            d = lambda a, key: abs(a.get(key, float("nan")) - ref.get(key, float("nan")))  # noqa: E731
            floor = num(u["summary"].get("floor"))
            rows.append(dict(
                execucao=r["name"], k=k,
                P1_prop_melhor_que_ingenua=p.get("eps", float("nan")) < n.get("eps", float("nan")),
                P1_prop_abaixo_de_1=p.get("eps", float("nan")) < 1,
                eps_prop_dentro_do_piso=p.get("eps", float("nan")) <= floor,
                MIA_prop_mais_perto_que_original=abs(p.get("mia_gap", float("nan"))) < abs(o.get("mia_gap", float("nan"))),
                accDk_prop_mais_perto_que_original=d(p, "acc_target") < d(o, "acc_target"),
                P2_erro_rho=abs(num(u["summary"]["indices"].get("rho")) - num(u["summary"].get("rho_true"))),
                sinal_acima_do_ruido=u["summary"]["trajectory"][-1]["cos"] > 0.5))
    T["tab3_previsoes"] = ("Checagem indicativa das previsões (poucas execuções: não é teste estatístico)", rows)

    rows = []
    for r in runs:
        cs = client_stats(r)
        for i, c in cs.items():
            rows.append(dict(execucao=r["name"], cliente=i, alvo=i in r["U"], n=c["n"], p_medio=c["p"],
                             u_medio=c["u"], cos_global_medio=c["cos"], grad_norm_medio=c["g"]))
    T["tab4_clientes"] = ("Clientes no baseline", rows)

    if len(runs) > 1:
        rows = []
        for k in sorted({k for r in runs for k in r["U"]}):
            for m in ORDER + ["retrain", "retrain_long"]:
                vals = {key: [methods_of(r["U"][k]["summary"]).get(m, {}).get(key, float("nan"))
                              for r in runs if k in r["U"]] for key in ("eps", "mia_gap", "acc_target", "kl_vs_retrain")}
                row = dict(k=k, metodo=LABEL[m], n=len(vals["eps"]))
                for key, vs in vals.items():
                    vs = [v for v in vs if finite(v)]
                    row[f"{key}_media"] = float(np.mean(vs)) if vs else float("nan")
                    row[f"{key}_dp"] = float(np.std(vs, ddof=1)) if len(vs) > 1 else float("nan")
                rows.append(row)
        T["tab5_agregado"] = ("Média e desvio-padrão entre execuções", rows)
    return T


def write_tables(T, dest):
    md = ["# Tabelas\n"]
    for name, (title, rows) in T.items():
        if not rows:
            continue
        cols = list(rows[0])
        with open(os.path.join(dest, f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({c: fmt(r[c]) for c in cols})
        md.append(f"## {title}\n")
        md.append("| " + " | ".join(cols) + " |")
        md.append("|" + "---|" * len(cols))
        for r in rows:
            md.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
        md.append("")
    with open(os.path.join(dest, "tabelas.md"), "w") as f:
        f.write("\n".join(md))


KEYS = {"tab1_metodos": 4, "tab2_indices": 2, "tab3_previsoes": 2, "tab4_clientes": 2, "tab5_agregado": 3}


def table_pages(T, pdf, per_page=22, max_cols=11):
    for name, (title, rows) in T.items():
        if not rows:
            continue
        cols = list(rows[0])
        nk = KEYS.get(name, 1)
        keys, rest = cols[:nk], cols[nk:]
        step = max(1, max_cols - nk)
        col_groups = [keys + rest[i:i + step] for i in range(0, len(rest), step)] or [keys]
        pages = [(cg, rows[s0:s0 + per_page]) for cg in col_groups for s0 in range(0, len(rows), per_page)]
        for n, (cg, chunk) in enumerate(pages, 1):
            fig, ax = plt.subplots(figsize=PAGE)
            ax.axis("off")
            tb = ax.table(cellText=[[fmt(r[c]) for c in cg] for r in chunk], colLabels=cg, loc="upper center",
                          cellLoc="right", colLoc="center")
            tb.auto_set_font_size(False)
            tb.set_fontsize(7.5)
            tb.auto_set_column_width(list(range(len(cg))))
            tb.scale(1, 1.4)
            for (ri, _), cell in tb.get_celld().items():
                cell.set_edgecolor(GRID)
                cell.set_facecolor(SURFACE)
                if ri == 0:
                    cell.set_text_props(weight="bold", color=INK)
            ax.set_title(title + (f" ({n}/{len(pages)})" if len(pages) > 1 else ""), loc="left")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="pasta raiz dos experimentos (ex.: /mnt/d/ful_runs)")
    ap.add_argument("--runs", nargs="*", help="nomes das execuções (padrão: todas com cfg.json de train)")
    ap.add_argument("--dest", help="pasta de saída (padrão: <out>/plots)")
    a = ap.parse_args()
    dest = a.dest or os.path.join(a.out, "plots")
    os.makedirs(dest, exist_ok=True)
    names = a.runs or sorted(d for d in os.listdir(a.out)
                             if os.path.exists(os.path.join(a.out, d, "cfg.json"))
                             and jload(os.path.join(a.out, d, "cfg.json")).get("mode") == "train")
    runs = [load_run(os.path.join(a.out, n)) for n in names]
    runs = [r for r in runs if r["U"]]
    if not runs:
        raise SystemExit("nenhuma execução com unlearn + summary.json encontrada")
    print("execuções:", [f"{r['name']} (alvos {sorted(r['U'])})" for r in runs])
    T = tables(runs)
    write_tables(T, dest)
    with PdfPages(os.path.join(dest, "relatorio.pdf")) as pdf:
        for r in runs:
            fig_baseline(r, pdf, dest)
            fig_eps(r, pdf, dest)
            fig_functional(r, pdf, dest)
            fig_trajectory(r, pdf, dest)
            fig_dynamics(r, pdf, dest)
            fig_corrections(r, pdf, dest)
            fig_ga(r, pdf, dest)
        fig_rho(runs, pdf, dest)
        fig_aggregate(runs, pdf, dest)
        table_pages(T, pdf)
    print(f"pronto: {os.path.join(dest, 'relatorio.pdf')} + figuras individuais e tabelas em {dest}")


if __name__ == "__main__":
    main()
