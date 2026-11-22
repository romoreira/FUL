"""
analyze.py — mede a hipótese a partir dos artefatos salvos (não plota; gera summary.json e CSV).

  python analyze.py --unlearn runs/r01/unlearn_k3_tangent \
                    --retrain runs/r01/retrain_k3 [runs/r01/retrain_k3_b ...] \
                    [--scaled runs/r01/retrain_k3_scaled] --csv runs/results.csv

O primeiro --retrain é o gabarito (mesma ordem de batches do baseline). Os demais medem o piso.
Se o gabarito tiver final_long.pt (retrain --extra-rounds R), os modelos com correção são comparados com v_{T+R}.

O que sai:
  eps_m        = ||w_m - v_ref|| / ||w_T - v_T||   (v_ref = v_T, ou v_{T+R} para os corrigidos; < 1: melhor que nada)
  floor        = ||v_b - v_a|| / ||w_T - v_a||   (piso: variabilidade natural do SGD, v_a = gabarito)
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
    long_path = os.path.join(a.retrain[0], "final_long.pt")
    v_long = torch.load(long_path) if os.path.exists(long_path) else None
    bcfg = jload(os.path.join(base, "cfg.json"))

    out = dict(baseline=base, target=k, unlearn=a.unlearn, retrain=a.retrain, indices=ind,
               fixed_order=bool(bcfg.get("fixed_order", False)), has_long=v_long is not None)

    # piso: distância entre o gabarito e os outros retrains (outra ordem de batches)
    out["floor"] = float(np.mean([rel(vv, v[0], wT) for vv in v[1:]])) if len(v) > 1 else None

    # trajetória verdadeira vs propagada (usa o primeiro retrain)
    I_hat, S_hist = prop["I"], prop["S"]
    traj = []
    for t in range(R):
        I_true = load_round_w(base, t)["w_tp1"] - load_round_w(a.retrain[0], t)["w_tp1"]
        nt = max(I_true.norm().item(), 1e-30)
        traj.append(dict(t=t, I_true_norm=I_true.norm().item(), I_hat_norm=I_hat[t].norm().item(),
                         S_norm=S_hist[t].norm().item(),
                         rel_err=(I_hat[t] - I_true).norm().item() / nt,
                         cos=float(F.cosine_similarity(I_hat[t], I_true, 0)),
                         rel_err_S=(S_hist[t] - I_true).norm().item() / nt,
                         cos_S=float(F.cosine_similarity(S_hist[t], I_true, 0))))
    out["trajectory"] = traj
    I_T = wT - v[0]
    S = prop["S"][-1]
    out["rho_true"] = (I_T - S).norm().item() / I_T.norm().item()
    out["P_true"] = I_T.norm().item() / (wT - torch.load(os.path.join(base, "w0.pt"))).norm().item()

    # métodos: erro em parâmetros e métricas funcionais
    gap = (wT - v[0]).norm().item()
    refs = {"retrain": (v[0], rps["test"]["final"], rps["clients"][k]["final"])}
    if v_long is not None:
        refs["retrain_long"] = (v_long, rps["test"]["final_long"], rps["clients"][k]["final_long"])
    aucs = {r: auc_member(ck["loss"].numpy(), te["loss"].numpy()) for r, (_, te, ck) in refs.items()}
    rows = []
    for name, w in models.items():
        ref = "retrain_long" if (name.startswith("corrected_") and v_long is not None) else "retrain"
        v_ref, r_test, _ = refs[ref]
        te, ck = ups["test"][name], ups["clients"][k][name]
        auc = auc_member(ck["loss"].numpy(), te["loss"].numpy())
        rows.append(dict(model=name, reference=ref, eps=(w - v_ref).norm().item() / gap,
                         kl_vs_retrain=kl(r_test["logits"], te["logits"]),
                         test_acc=te["correct"].mean().item(), acc_target=ck["correct"].mean().item(),
                         mia_auc=auc, mia_gap=auc - aucs[ref]))
    for ref, (v_ref, r_test, r_k) in refs.items():
        rows.append(dict(model=ref, reference=ref, eps=0.0, kl_vs_retrain=0.0, test_acc=r_test["correct"].mean().item(),
                         acc_target=r_k["correct"].mean().item(), mia_auc=aucs[ref], mia_gap=0.0))
    out["methods"] = rows

    # curvas de correção: rodada j comparada com o retrain continuado v_{T+j} (se existir; senão v_T)
    def v_at(j):
        if j == 0:
            return v[0]
        f = os.path.join(a.retrain[0], "rounds", f"round_{R + j - 1:04d}.pt")
        return torch.load(f)["w_tp1"] if os.path.exists(f) else v[0]
    out["corrections"] = {}
    for f in sorted(os.listdir(a.unlearn)):
        if f.startswith("corrections_") and f.endswith(".pt"):
            tr = torch.load(os.path.join(a.unlearn, f))
            out["corrections"][f[len("corrections_"):-3]] = [(w - v_at(j)).norm().item() / gap for j, w in enumerate(tr)]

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
        print(f"  {r['model']:<22} [{r['reference']:<12}] eps={r['eps']:.4f}  KL={r['kl_vs_retrain']:.4f}  acc={r['test_acc']:.4f}  "
              f"acc_Dk={r['acc_target']:.4f}  MIA={r['mia_auc']:.4f} ({r['mia_gap']:+.4f})")
    if "ga_vs_scaled" in out:
        g = out["ga_vs_scaled"]
        print(f"  GA vs escalado: resíduo={g['resid_norm']:.4e}  previsto(colchete)={g['pred_norm']:.4e}")

    if a.csv:
        new = not os.path.exists(a.csv)
        keys = ["baseline", "target", "unlearn", "model", "reference", "eps", "floor", "kl_vs_retrain", "test_acc", "acc_target",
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
