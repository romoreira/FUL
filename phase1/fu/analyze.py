"""
analyze.py — mede a hipótese a partir dos artefatos salvos (não plota; gera summary.json e CSV).

  python analyze.py --unlearn runs/r01/unlearn_k3_hvp \
                    --retrain runs/r01/retrain_k3 [runs/r01/retrain_k3_b ...] \
                    [--scaled runs/r01/retrain_k3_scaled] --csv runs/results.csv

O que sai:
  eps_m        = ||w_m - v_T|| / ||w_T - v_T||   (< 1: melhor que não fazer nada)
  floor        = ||v_a - v_b|| / ||w_T - v_a||   (piso de ruído entre retrains)
  I_true(t)    = w_t(baseline) - v_t(retrain)    vs Î(t) da propagação
  rho_true     = ||I_true(T) - S|| / ||I_true(T)|| (= eps da subtração ingênua)
  KL, acc teste, acc em D_k, MIA (AUC loss-threshold D_k vs teste) e gap de MIA vs retrain
  GA vs retrain escalado: resíduo real vs previsão pelo colchete (ga_pred_norm)
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


def jload(p):
    with open(p) as f:
        return json.load(f)


def rel(a, b, ref):
    d = (ref - b).norm().item()
    return (a - b).norm().item() / d if d > 0 else float("nan")


def auc_member(loss_mem, loss_non):
    """AUC de um atacante que diz 'membro' quando a loss é baixa (Mann-Whitney)."""
    s = np.concatenate([-loss_mem, -loss_non])
    r = np.empty(len(s))
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    nm, nn = len(loss_mem), len(loss_non)
    return float((r[:nm].sum() - nm * (nm + 1) / 2) / (nm * nn))


def kl(logits_p, logits_q):
    """KL(p || q) médio por amostra."""
    lp, lq = F.log_softmax(logits_p, 1), F.log_softmax(logits_q, 1)
    return float((lp.exp() * (lp - lq)).sum(1).mean())


def load_round_w(run, t):
    return torch.load(os.path.join(run, "rounds", f"round_{t:04d}.pt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlearn", required=True)
    ap.add_argument("--retrain", nargs="+", required=True)
    ap.add_argument("--scaled", nargs="*", default=[])
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    ucfg = jload(os.path.join(a.unlearn, "cfg.json"))
    base, k, R = ucfg["baseline"], ucfg["target"], ucfg["rounds"]
    wT = torch.load(os.path.join(base, "final.pt"))
    models = torch.load(os.path.join(a.unlearn, "models.pt"))
    ind = jload(os.path.join(a.unlearn, "indices.json"))
    prop = torch.load(os.path.join(a.unlearn, "propagation.pt"))
    ups = torch.load(os.path.join(a.unlearn, "persample.pt"))
    v = [torch.load(os.path.join(d, "final.pt")) for d in a.retrain]
    rps = torch.load(os.path.join(a.retrain[0], "persample.pt"))

    out = dict(baseline=base, target=k, unlearn=a.unlearn, retrain=a.retrain, indices=ind)

    # piso de ruído entre retrains
    pairs = [(i, j) for i in range(len(v)) for j in range(i + 1, len(v))]
    out["floor"] = float(np.mean([rel(v[i], v[j], wT) for i, j in pairs])) if pairs else None

    # trajetória verdadeira vs propagada (usa o primeiro retrain)
    I_hat = prop["I"]
    traj = []
    for t in range(R):
        I_true = load_round_w(base, t)["w_tp1"] - load_round_w(a.retrain[0], t)["w_tp1"]
        e = (I_hat[t] - I_true).norm().item() / max(I_true.norm().item(), 1e-30)
        traj.append(dict(t=t, I_true_norm=I_true.norm().item(), I_hat_norm=I_hat[t].norm().item(),
                         rel_err=e, cos=float(F.cosine_similarity(I_hat[t], I_true, 0))))
    out["trajectory"] = traj
    I_T = wT - v[0]
    S = prop["S"][-1]
    out["rho_true"] = (I_T - S).norm().item() / I_T.norm().item()
    out["P_true"] = I_T.norm().item() / (wT - torch.load(os.path.join(base, "w0.pt"))).norm().item()

    # métodos: erro em parâmetros e métricas funcionais
    r_test, r_k = rps["test"]["final"], rps["clients"][k]["final"]
    auc_retrain = auc_member(r_k["loss"].numpy(), r_test["loss"].numpy())
    rows = []
    for name, w in models.items():
        te, ck = ups["test"][name], ups["clients"][k][name]
        auc = auc_member(ck["loss"].numpy(), te["loss"].numpy())
        rows.append(dict(model=name,
                         eps=float(np.mean([rel(w, vv, wT) for vv in v])),
                         kl_vs_retrain=kl(r_test["logits"], te["logits"]),
                         test_acc=te["correct"].mean().item(), acc_target=ck["correct"].mean().item(),
                         mia_auc=auc, mia_gap=auc - auc_retrain))
    rows.append(dict(model="retrain", eps=0.0, kl_vs_retrain=0.0, test_acc=r_test["correct"].mean().item(),
                     acc_target=r_k["correct"].mean().item(), mia_auc=auc_retrain, mia_gap=0.0))
    out["methods"] = rows

    # curvas de correção: eps por rodada
    out["corrections"] = {}
    for f in os.listdir(a.unlearn):
        if f.startswith("corrections_") and f.endswith(".pt"):
            tr = torch.load(os.path.join(a.unlearn, f))
            out["corrections"][f[len("corrections_"):-3]] = [float(np.mean([rel(w, vv, wT) for vv in v])) for w in tr]

    # GA vs contrafactual escalado (termo de Lie isolado)
    if a.scaled and "ga" in models:
        vs = [torch.load(os.path.join(d, "final.pt")) for d in a.scaled]
        out["ga_vs_scaled"] = dict(
            resid_norm=float(np.mean([(models["ga"] - s).norm().item() for s in vs])),
            eps=float(np.mean([rel(models["ga"], s, wT) for s in vs])),
            pred_norm=ind["ga_pred_norm"])

    with open(os.path.join(a.unlearn, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"alvo k={k}  floor={out['floor']}  rho_hat={ind['rho']:.4f}  rho_true={out['rho_true']:.4f}  "
          f"erro_I(T)={traj[-1]['rel_err']:.4f}  cos_I(T)={traj[-1]['cos']:.4f}")
    for r in rows:
        print(f"  {r['model']:<22} eps={r['eps']:.4f}  KL={r['kl_vs_retrain']:.4f}  acc={r['test_acc']:.4f}  "
              f"acc_Dk={r['acc_target']:.4f}  MIA={r['mia_auc']:.4f} ({r['mia_gap']:+.4f})")
    if "ga_vs_scaled" in out:
        g = out["ga_vs_scaled"]
        print(f"  GA vs escalado: resíduo={g['resid_norm']:.4e}  previsto(colchete)={g['pred_norm']:.4e}")

    if a.csv:
        new = not os.path.exists(a.csv)
        keys = ["baseline", "target", "unlearn", "model", "eps", "floor", "kl_vs_retrain", "test_acc", "acc_target",
                "mia_auc", "mia_gap", "rho_true", "P_true", "prop_rel_err_T", "prop_cos_T"] + \
               [c for c in ind if c != "target"]
        with open(a.csv, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            if new:
                wr.writeheader()
            for r in rows:
                wr.writerow(dict(ind, **r, baseline=base, target=k, unlearn=a.unlearn, floor=out["floor"],
                                 rho_true=out["rho_true"], P_true=out["P_true"],
                                 prop_rel_err_T=traj[-1]["rel_err"], prop_cos_T=traj[-1]["cos"]))


if __name__ == "__main__":
    main()
