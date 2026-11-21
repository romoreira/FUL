"""
server.py — orquestrador Flower para testar a hipótese de rastreamento e unlearning por propagação.

Modos
  train    FedAvg normal salvando todo o histórico (baseline).
  retrain  gabarito: mesma init (w0), mesma participação e mesma ordem de batches do baseline, sem o cliente k.
           --scaled: contrafactual sem renormalização dos pesos, w += (1-p_k) * media_{-k}(Delta).
           Serve para isolar o termo de Lie (colchete) no erro do gradient ascent.
           --reshuffle: outra ordem de batches; mede a variabilidade natural do SGD (o "piso").
           --extra-rounds R: continua R rodadas sem k (v_{T+R}), referência justa para as rodadas de correção.
  unlearn  propaga I_k(t+1) = J_{-k}^t I_k(t) + u_k^t pelas rodadas salvas, remove w_u = w_T - Î_k(T),
           calcula os índices (P, rho, rho*, nu, C, lambda, colchete), roda rodadas de correção e o GA de comparação.

Exemplo (10 clientes, MNIST):
  python server.py --mode train   --run runs/r01 --dataset mnist --data-root ~/data --partition runs/partition_mnist.json
  python server.py --mode retrain --run runs/r01 --target 3 --extra-rounds 10
  python server.py --mode retrain --run runs/r01 --target 3 --tag b --reshuffle
  python server.py --mode retrain --run runs/r01 --target 3 --scaled
  python server.py --mode unlearn --run runs/r01 --target 3              (--jvp-mode tangent|fd|hvp)
  (em cada modo, suba também os 10 clientes: python client.py --cid i ...)

Artefatos
  runs/r01/                     cfg.json, w0.pt, final.pt, participation.json, metrics.jsonl, models.pt, persample.pt
    rounds/round_TTTT.pt        w_t, w_tp1, n, p, delta (s_i), g_in, g_out (y_i = g_out - g_in), Hr, probes
    retrain_k3[_scaled][_tag]/  mesma estrutura (trajetória contrafactual v_t, permite I_true(t) = w_t - v_t)
    unlearn_k3_<jvp>[_tag]/     propagation.pt (I(t), S(t), u_t, A_t, Sb_t, magnus), indices.json, indices_vectors.pt,
                                corrections_<src>/ + corrections_<src>.pt, ga_traj.pt, models.pt, persample.pt
  metrics.jsonl (por rodada): acc/loss de teste, por cliente n, p, loss/acc antes/depois, ||g||, ||Delta||,
                              cos(Delta_i, Delta_g), ||u_i||, s^T y, traço de Hutchinson, matriz cos(Delta_i, Delta_j)
"""
import argparse
import json
import math
import os
import time

import flwr as fl
import numpy as np
import torch
from flwr.common import FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import Strategy

from common import (GRPC_MAX, build_model, cos, dirichlet_partition, fmt_ids, get_vec, load_dataset,
                    load_partition, local_steps, num_classes, pack, param_shapes, per_sample, set_vec,
                    to_tensors, unpack)


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def jload(path):
    with open(path) as f:
        return json.load(f)


def wsum(weights, vecs):
    out = torch.zeros_like(vecs[0])
    for a, v in zip(weights, vecs):
        out += float(a) * v
    return out


class Orchestrator(Strategy):
    # ------------------------------------------------------------------ setup
    def __init__(self, args):
        super().__init__()
        self.a = args
        self.mode = args.mode
        self.device = torch.device(args.device)
        self.models = {}
        if self.mode == "train":
            self._setup_train()
        else:
            self._setup_from_baseline()
        self.ccfg = {"batch_size": self.cfg["batch_size"], "epochs": self.cfg["epochs"], "lr": self.cfg["lr"],
                     "order_seed": int(self.order_seed)}
        self.plan = self._build_plan()
        jdump([{k: v for k, v in s.items()} for s in self.plan], os.path.join(self.out, "plan.json"))
        self.log_f = open(os.path.join(self.out, "metrics.jsonl"), "a")
        self.t0 = time.time()
        print(f"[server] modo={self.mode} saída={self.out} passos={len(self.plan)} clientes={self.N} "
              f"parâmetros={self.n_params}")

    def _prepare_out(self, out):
        if os.path.exists(os.path.join(out, "cfg.json")) and not self.a.overwrite:
            raise SystemExit(f"{out} já tem um experimento. Use outro --run/--tag ou --overwrite.")
        os.makedirs(os.path.join(out, "rounds"), exist_ok=True)
        self.out = out

    def _load_eval(self, dataset, root, img_size):
        test = load_dataset(dataset, root, train=False, img_size=img_size)
        self.Xte, self.Yte = to_tensors(test, list(range(len(test))), self.device)
        self.C = num_classes(test)
        self.model = build_model(dataset, img_size, self.C).to(self.device)
        self.shapes = param_shapes(self.model)
        self.n_params = sum(int(np.prod(s)) for s in self.shapes)

    def _setup_train(self):
        a = self.a
        if not (a.dataset and a.data_root):
            raise SystemExit("--dataset e --data-root são obrigatórios no modo train")
        self._prepare_out(a.run)
        ppath = os.path.abspath(a.partition or os.path.join(a.run, "partition.json"))
        if os.path.exists(ppath):
            part = load_partition(ppath)
            assert part["dataset"] == a.dataset and part["num_clients"] == a.num_clients, \
                "partição existente não bate com --dataset/--num-clients"
            print(f"[server] reutilizando partição {ppath}")
        else:
            ds = load_dataset(a.dataset, a.data_root, train=True, img_size=a.img_size)
            idx = dirichlet_partition(ds.targets, a.num_clients, a.alpha)
            part = dict(dataset=a.dataset, num_clients=a.num_clients, alpha=a.alpha, img_size=a.img_size,
                        sizes=[len(p) for p in idx], indices=idx)
            os.makedirs(os.path.dirname(ppath), exist_ok=True)
            jdump(part, ppath)
            print(f"[server] nova partição salva em {ppath} tamanhos={part['sizes']}")
        self.N, self.sizes = part["num_clients"], part["sizes"]
        self._load_eval(a.dataset, a.data_root, part["img_size"])
        self.w = get_vec(self.model).cpu()
        torch.save(self.w, os.path.join(self.out, "w0.pt"))
        self.R, self.extra = a.rounds, 0
        # ordem dos batches: sorteada uma vez por execução e herdada pelos retrains/unlearn
        self.order_seed = -1 if a.free_order else int(np.random.randint(1, 2 ** 31 - 1))
        if a.fraction >= 1:
            self.participation = [list(range(self.N)) for _ in range(a.rounds)]
        else:
            m = max(1, round(a.fraction * self.N))
            self.participation = [sorted(np.random.choice(self.N, m, replace=False).tolist()) for _ in range(a.rounds)]
        jdump(self.participation, os.path.join(self.out, "participation.json"))
        self.cfg = dict(mode="train", dataset=a.dataset, data_root=os.path.abspath(os.path.expanduser(a.data_root)),
                        img_size=part["img_size"], num_clients=self.N, rounds=a.rounds, epochs=a.epochs, lr=a.lr,
                        batch_size=a.batch_size, alpha=a.alpha, fraction=a.fraction, partition=ppath,
                        hv_probes=a.hv_probes, hv_batches=a.hv_batches, n_params=self.n_params,
                        classes=self.C, shapes=self.shapes, sizes=self.sizes,
                        fixed_order=not a.free_order, order_seed=self.order_seed)
        jdump(self.cfg, os.path.join(self.out, "cfg.json"))

    def _setup_from_baseline(self):
        a = self.a
        if a.target is None:
            raise SystemExit("--target k é obrigatório em retrain/unlearn")
        self.base = os.path.abspath(a.run)
        b = jload(os.path.join(self.base, "cfg.json"))
        assert b["mode"] == "train", "--run deve apontar para um baseline (modo train)"
        self.k = a.target
        if self.mode == "retrain":
            name = f"retrain_k{self.k}" + ("_scaled" if a.scaled else "")
        else:
            name = f"unlearn_k{self.k}_{a.jvp_mode}"
        if a.tag:
            name += f"_{a.tag}"
        self._prepare_out(os.path.join(self.base, name))
        part = load_partition(b["partition"])
        self.N, self.sizes = part["num_clients"], part["sizes"]
        self._load_eval(b["dataset"], a.data_root or b["data_root"], b["img_size"])
        self.base_part = jload(os.path.join(self.base, "participation.json"))
        self.w0 = torch.load(os.path.join(self.base, "w0.pt"))
        self.wT = torch.load(os.path.join(self.base, "final.pt"))
        self.R = b["rounds"]
        self.extra = 0
        self.order_seed = int(b.get("order_seed", -1))
        self.cfg = dict(b, mode=self.mode, baseline=self.base, target=self.k, tag=a.tag)
        if self.mode == "retrain":
            if a.reshuffle:
                self.order_seed = int(np.random.randint(1, 2 ** 31 - 1))
            self.extra = a.extra_rounds
            self.cfg.update(scaled=a.scaled, reshuffle=a.reshuffle, extra_rounds=self.extra, order_seed=self.order_seed)
            self.w = self.w0.clone()
            self.participation = [sorted(set(P) - {self.k}) for P in self.base_part]
            self.participation += [self._rest(range(self.N))] * self.extra
            self.cfg["hv_probes"] = b["hv_probes"]
        else:
            self.cfg.update(jvp_mode=a.jvp_mode, fd_rel=a.fd_rel, hvp_batches=a.hvp_batches,
                            bracket=not a.no_bracket, ga=not a.no_ga, correction_rounds=a.correction_rounds,
                            correct_from=a.correct_from, ga_clip=a.ga_clip)
            self.ga_diverged = False
            self.w = self.wT.clone()
            L = self.n_params
            self.I = torch.zeros(L)
            self.S = torch.zeros(L)
            z = torch.randn(L)
            self.z = z / z.norm()
            self.hist = {k: [] for k in ["I", "S", "u", "A", "Sb", "magnus"]}
            self.scal = []
            self.lyap = []
            self.probe_res = {}
            self.magnus = torch.zeros(L)
        jdump(self.cfg, os.path.join(self.out, "cfg.json"))

    def _build_plan(self):
        if self.mode in ("train", "retrain"):
            models = ["final", "final_long"] if self.extra > 0 else ["final"]
            return [dict(kind="train", t=t) for t in range(self.R + self.extra)] + [dict(kind="persample", models=models)]
        plan = [dict(kind="propagate", t=t) for t in range(self.R)]
        plan += [dict(kind="probe", name=n) for n in ("original", "propagated", "naive")]
        names = ["original", "naive", "propagated"]
        for src in [s for s in self.a.correct_from.split(",") if s]:
            plan += [dict(kind="correct", src=src, j=j, last=(j == self.a.correction_rounds - 1))
                     for j in range(self.a.correction_rounds)]
            if self.a.correction_rounds > 0:
                names.append(f"corrected_{src}")
        if not self.a.no_ga:
            rounds_k = [t for t, P in enumerate(self.base_part) if self.k in P]
            ga = list(reversed(rounds_k))
            plan += [dict(kind="ga", t=t, j=j, last=(j == len(ga) - 1)) for j, t in enumerate(ga)]
            if ga:
                names.append("ga")
        plan.append(dict(kind="persample", models=names))
        return plan

    # ------------------------------------------------------------------ utilidades
    def _log(self, rec):
        rec = dict(rec, elapsed_s=round(time.time() - self.t0, 2))
        self.log_f.write(json.dumps(rec) + "\n")
        self.log_f.flush()

    @torch.no_grad()
    def _eval(self, vec):
        set_vec(self.model, vec.to(self.device))
        losses, correct = per_sample(self.model, self.Xte, self.Yte, 512)
        return losses.mean().item(), correct.mean().item()

    def _rest(self, P):
        return [i for i in P if i != self.k]

    def _cfg(self, **kw):
        return dict(self.ccfg, **kw)

    def _base_pk(self, t):
        P = self.base_part[t]
        return self.sizes[self.k] / sum(self.sizes[i] for i in P) if self.k in P else 0.0

    # ------------------------------------------------------------------ rodada FedAvg (train / retrain / correção)
    def _train_round(self, res, P, probes, scale=1.0):
        """agrega e devolve (w_novo, registro tensorial, métricas). Delta_i = w_out - w_in."""
        if set(res) != set(P):
            raise RuntimeError(f"esperava clientes {P}, recebi {sorted(res)}")
        w_in = self.w
        if not P:  # rodada sem participantes (ex.: só k participou no baseline): o modelo não anda
            tl, ta = self._eval(w_in)
            return w_in.clone(), dict(participants=[], w_t=w_in.clone(), w_tp1=w_in.clone(), scale=scale), \
                dict(participants=[], test_loss=tl, test_acc=ta)
        n = torch.tensor([res[i][1] for i in P], dtype=torch.float64)
        p = (n / n.sum()).float()
        parsed = {i: unpack(res[i][0], self.shapes) for i in P}
        delta = torch.stack([parsed[i][0] - w_in for i in P])
        g_in = torch.stack([parsed[i][1] for i in P])
        g_out = torch.stack([parsed[i][2] for i in P])
        Hr = torch.stack([torch.stack(parsed[i][3:]) for i in P]) if probes else None
        agg = (p[:, None] * delta).sum(0)
        w_new = w_in + scale * agg
        test_loss, test_acc = self._eval(w_new)

        dn = delta / delta.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cosm = (dn @ dn.T).tolist()
        clients = {}
        for j, i in enumerate(P):
            pi = p[j].item()
            dbar = (agg - pi * delta[j]) / (1 - pi) if pi < 1 else torch.zeros_like(agg)
            m = res[i][2]
            clients[str(i)] = dict(
                n=int(n[j]), p=pi, steps=int(m["steps"]),
                loss_before=float(m["loss_before"]), loss_after=float(m["loss_after"]),
                acc_before=float(m["acc_before"]), acc_after=float(m["acc_after"]),
                grad_norm=g_in[j].norm().item(), delta_norm=delta[j].norm().item(),
                cos_global=cos(delta[j], agg), u_norm=(pi * (delta[j] - dbar)).norm().item(),
                secant_sy=float(delta[j] @ (g_out[j] - g_in[j])),
                hutch_trace=(float(np.mean([probes[q] @ Hr[j, q] for q in range(len(probes))])) if probes else None))
        rec = dict(participants=list(P), n=n, p=p, w_t=w_in.clone(), w_tp1=w_new.clone(), delta=delta, g_in=g_in,
                   g_out=g_out, Hr=Hr, probes=torch.stack(probes) if probes else None, scale=scale)
        met = dict(participants=list(P), test_loss=test_loss, test_acc=test_acc,
                   global_delta_norm=(scale * agg).norm().item(), grad_retain_norm=(p[:, None] * g_in).sum(0).norm().item(),
                   clients=clients, cos_matrix=cosm)
        return w_new, rec, met

    def _build_train(self, step):
        P = self.participation[step["t"]]
        m = int(self.cfg.get("hv_probes", 0))
        probes = [(torch.randint(0, 2, (self.n_params,)) * 2 - 1).float() for _ in range(m)]
        self._cur = dict(P=P, probes=probes)
        return pack([self.w] + probes, self.shapes), self._cfg(op="train", participants=fmt_ids(P), order_round=step["t"],
                                                              hv_batches=int(self.cfg.get("hv_batches", 0)))

    def _handle_train(self, step, res):
        t, P = step["t"], self._cur["P"]
        scale = 1.0
        if self.mode == "retrain" and self.a.scaled and t < self.R:
            scale = 1.0 - self._base_pk(t)
        w_new, rec, met = self._train_round(res, P, self._cur["probes"], scale)
        rec["t"] = t
        torch.save(rec, os.path.join(self.out, "rounds", f"round_{t:04d}.pt"))
        self.w = w_new
        if t == self.R - 1:  # modelo após T rodadas (final.pt); as rodadas extras continuam a partir dele
            self.vT = self.w.clone()
            torch.save(self.vT, os.path.join(self.out, "final.pt"))
        self._log(dict(kind="train", t=t, extra=t >= self.R, **met))
        print(f"[{self.mode}] rodada {t + 1}/{self.R + self.extra} acc_teste={met.get('test_acc', float('nan')):.4f}")

    # ------------------------------------------------------------------ unlearn: propagação de I_k(t)
    def _build_propagate(self, step):
        t = step["t"]
        rf = torch.load(os.path.join(self.base, "rounds", f"round_{t:04d}.pt"))
        P = rf["participants"]
        idx = {c: j for j, c in enumerate(P)}
        rest = self._rest(P)
        in_k = self.k in P
        n = rf["n"].double()
        pr = (n[[idx[i] for i in rest]] / n[[idx[i] for i in rest]].sum()).float() if rest else None
        # injeção renormalizada: u = p_k (Delta_k - media_{-k} Delta) = p_k/(1-p_k) (Delta_k - Delta_g)
        u = torch.zeros(self.n_params)
        if in_k:
            pk = rf["p"][idx[self.k]].item()
            dbar = wsum(pr, [rf["delta"][idx[i]] for i in rest]) if rest else torch.zeros(self.n_params)
            u = pk * (rf["delta"][idx[self.k]] - dbar)
        else:
            pk = 0.0
        hdirs = []
        if self.cfg["bracket"] and in_k and rest:
            g_k = rf["g_in"][idx[self.k]]
            g_m = wsum(pr, [rf["g_in"][idx[i]] for i in rest])
            hdirs = [g_k, g_m]
        self._cur = dict(t=t, P=P, rest=rest, pr=pr, p=rf["p"], u=u, pk=pk, bracket=bool(hdirs),
                         tau=self.cfg["lr"] * float(np.mean([local_steps(self.sizes[i], self.cfg["epochs"],
                                                                         self.cfg["batch_size"]) for i in P])))
        jdirs = [self.I, self.z, u]
        cfg = self._cfg(op="probe", n_jvp=len(jdirs), jvp_mode=self.cfg["jvp_mode"], fd_rel=self.cfg["fd_rel"],
                        fd_seed=t, order_round=t, hvp_batches=self.cfg["hvp_batches"], participants=fmt_ids(P))
        return pack([rf["w_t"]] + jdirs + hdirs, self.shapes), cfg

    def _handle_propagate(self, step, res):
        c = self._cur
        P, rest, pr, u = c["P"], c["rest"], c["pr"], c["u"]
        if set(res) != set(P):
            raise RuntimeError(f"esperava {P}, recebi {sorted(res)}")
        v = {i: unpack(res[i][0], self.shapes) for i in P}  # [g, J I, J z, J u, (H g_k, H g_-k)]
        # transporte pelos demais: J_{-k} = sum_{i != k} p'_i J_i
        JI = wsum(pr, [v[i][1] for i in rest]) if rest else self.I.clone()
        Ju = wsum(pr, [v[i][3] for i in rest]) if rest else u.clone()
        I_new = JI + u
        gain = JI.norm().item() / self.I.norm().item() if self.I.norm() > 0 else float("nan")
        # Lyapunov do sistema completo (com k): z <- J z / ||J z||
        Jz = wsum(c["p"], [v[i][2] for i in P])
        gz = Jz.norm().item()
        self.lyap.append(math.log(gz) if gz > 0 else float("nan"))
        self.z = Jz / gz if gz > 0 else self.z
        # proxy de Magnus (1ª ordem, sem produto de Jacobianas): I - S ~ sum_t (T-t-1)(J_t - I) u_t
        self.magnus += (self.R - c["t"] - 1) * (Ju - u)
        # colchete de Lie: A = H_{-k} g_k - H_k g_{-k}; parte simétrica Sb = H_{-k} g_k + H_k g_{-k}
        A = torch.zeros(self.n_params)
        Sb = torch.zeros(self.n_params)
        theta = float("nan")
        if c["bracket"]:
            Hm_gk = wsum(pr, [v[i][4] for i in rest])
            Hk_gm = v[self.k][5]
            A, Sb = Hm_gk - Hk_gm, Hm_gk + Hk_gm
            theta = A.norm().item() / max(A.norm().item() + Sb.norm().item(), 1e-30)
        self.S = self.S + u
        self.I = I_new
        for key, val in (("I", self.I), ("S", self.S), ("u", u), ("A", A), ("Sb", Sb)):
            self.hist[key].append(val.clone())
        rho_t = (self.I - self.S).norm().item() / self.I.norm().item() if self.I.norm() > 0 else float("nan")
        rec = dict(kind="propagate", t=c["t"], participants=P, in_k=c["pk"] > 0, p_k=c["pk"], tau=c["tau"],
                   u_norm=u.norm().item(), I_norm=self.I.norm().item(), S_norm=self.S.norm().item(),
                   transport_gain=gain, rho_t=rho_t, lyap_log_growth=self.lyap[-1],
                   bracket_A_norm=A.norm().item(), bracket_S_norm=Sb.norm().item(), bracket_theta=theta)
        self.scal.append(rec)
        self._log(rec)
        print(f"[unlearn] propagação {c['t'] + 1}/{self.R} |I|={rec['I_norm']:.4e} |S|={rec['S_norm']:.4e} "
              f"rho_t={rho_t:.4f} theta={theta:.4f}")
        if c["t"] == self.R - 1:
            self.models["original"] = self.wT.clone()
            self.models["propagated"] = self.wT - self.I
            self.models["naive"] = self.wT - self.S
            torch.save(dict(I=torch.stack(self.hist["I"]), S=torch.stack(self.hist["S"]),
                            u=torch.stack(self.hist["u"]), A=torch.stack(self.hist["A"]),
                            Sb=torch.stack(self.hist["Sb"]), magnus=self.magnus, z_final=self.z,
                            scalars=self.scal), os.path.join(self.out, "propagation.pt"))

    # ------------------------------------------------------------------ unlearn: sondas em w_T, w_u, w_naive
    def _build_probe(self, step):
        name = step["name"]
        rest = self._rest(range(self.N))
        hdirs = [self.I] if name in ("original", "propagated") else []
        self._cur = dict(name=name, rest=rest, nh=len(hdirs))
        cfg = self._cfg(op="probe", n_jvp=0, jvp_mode=self.cfg["jvp_mode"], hvp_batches=self.cfg["hvp_batches"],
                        participants=fmt_ids(rest))
        return pack([self.models[name]] + hdirs, self.shapes), cfg

    def _handle_probe(self, step, res):
        c = self._cur
        rest = c["rest"]
        if set(res) != set(rest):
            raise RuntimeError(f"esperava {rest}, recebi {sorted(res)}")
        n = torch.tensor([res[i][1] for i in rest], dtype=torch.float64)
        pr = (n / n.sum()).float()
        v = {i: unpack(res[i][0], self.shapes) for i in rest}
        grad = wsum(pr, [v[i][0] for i in rest])  # grad F_{-k}(w)
        HI = wsum(pr, [v[i][1] for i in rest]) if c["nh"] else None
        loss = float(sum(pr[j].item() * float(res[i][2]["loss"]) for j, i in enumerate(rest)))
        self.probe_res[c["name"]] = dict(resid=grad.norm().item(), HI=HI, retain_loss=loss)
        tl, ta = self._eval(self.models[c["name"]])
        self._log(dict(kind="probe", name=c["name"], resid=grad.norm().item(), retain_loss=loss,
                       test_loss=tl, test_acc=ta))
        if c["name"] == "naive":
            self._finalize_indices()

    def _finalize_indices(self):
        I, S = self.I, self.S
        nI, nS = I.norm().item(), S.norm().item()
        pr = self.probe_res
        HI_T, HI_u = pr["original"]["HI"], pr["propagated"]["HI"]
        cIS = cos(I, S)
        amp = nI / nS if nS > 0 else float("nan")
        a = math.log(amp) if amp > 0 else float("nan")
        th = math.acos(max(-1.0, min(1.0, cIS))) if not math.isnan(cIS) else float("nan")
        mu_T = float(I @ HI_T) / nI ** 2 if nI > 0 else float("nan")
        mu_u = float(I @ HI_u) / nI ** 2 if nI > 0 else float("nan")
        mus = [m for m in (mu_T, mu_u) if m > 0]
        mu = min(mus) if mus else float("nan")
        resid_u = pr["propagated"]["resid"]
        A = torch.stack(self.hist["A"])
        coef = torch.tensor([s["tau"] ** 2 * s["p_k"] * (1 - s["p_k"]) * (self.R - s["t"] - 1) for s in self.scal])
        ga_pred = (coef[:, None] * A).sum(0)
        thetas = [s["bracket_theta"] for s in self.scal if not math.isnan(s["bracket_theta"])]
        mag = self.magnus
        ind = dict(
            target=self.k,
            I_norm=nI, S_norm=nS, model_disp_norm=(self.wT - self.w0).norm().item(),
            P_k=nI / (self.wT - self.w0).norm().item(),                       # intensidade
            rho=(I - S).norm().item() / nI if nI > 0 else float("nan"),       # permeation (forma original)
            rho_sym=(I - S).norm().item() / (nI + nS) if nI + nS > 0 else float("nan"),
            amplification=amp, log_amp=a, angle_rad=th, cos_I_S=cIS,
            rho_star=math.sqrt(a ** 2 + th ** 2) if not (math.isnan(a) or math.isnan(th)) else float("nan"),
            rho_magnus=mag.norm().item() / (S + mag).norm().item() if (S + mag).norm() > 0 else float("nan"),
            nu=(HI_T - HI_u).norm().item() / HI_T.norm().item() if HI_T.norm() > 0 else float("nan"),
            mu_dir_T=mu_T, mu_dir_u=mu_u,
            resid_original=pr["original"]["resid"], resid_propagated=resid_u, resid_naive=pr["naive"]["resid"],
            C_k=1 - min(1.0, resid_u / (mu * nI)) if (mu > 0 and nI > 0) else float("nan"),
            lyapunov=float(np.nanmean(self.lyap)),
            bracket_theta_mean=float(np.mean(thetas)) if thetas else float("nan"),
            bracket_A_sum_norm=A.sum(0).norm().item(),
            ga_pred_norm=ga_pred.norm().item(),
            rounds_with_k=sum(1 for s in self.scal if s["in_k"]),
        )
        jdump(ind, os.path.join(self.out, "indices.json"))
        torch.save(dict(ga_pred=ga_pred, HI_T=HI_T, HI_u=HI_u), os.path.join(self.out, "indices_vectors.pt"))
        print("[unlearn] índices:", json.dumps({k: (round(v, 5) if isinstance(v, float) else v)
                                                for k, v in ind.items()}))

    # ------------------------------------------------------------------ unlearn: rodadas de correção
    def _build_correct(self, step):
        src = step["src"]
        if step["j"] == 0:
            self.w = self.models[src].clone()
            self.traj = [self.w.clone()]
            os.makedirs(os.path.join(self.out, f"corrections_{src}"), exist_ok=True)
        P = self._rest(range(self.N))
        self._cur = dict(P=P, probes=[])
        return pack([self.w], self.shapes), self._cfg(op="train", participants=fmt_ids(P), hv_batches=0,
                                                      order_round=self.R + step["j"])

    def _handle_correct(self, step, res):
        src, j = step["src"], step["j"]
        w_new, rec, met = self._train_round(res, self._cur["P"], [])
        rec["j"] = j
        torch.save(rec, os.path.join(self.out, f"corrections_{src}", f"round_{j:04d}.pt"))
        self.w = w_new
        self.traj.append(w_new.clone())
        self._log(dict(kind="correct", src=src, j=j, **met))
        print(f"[unlearn] correção {src} {j + 1}/{self.a.correction_rounds} acc_teste={met['test_acc']:.4f}")
        if step["last"]:
            self.models[f"corrected_{src}"] = self.w.clone()
            torch.save(torch.stack(self.traj), os.path.join(self.out, f"corrections_{src}.pt"))

    # ------------------------------------------------------------------ unlearn: GA (fluxo reverso de k)
    def _build_ga(self, step):
        if step["j"] == 0:
            self.w = self.wT.clone()
            self.traj = [self.w.clone()]
        return pack([self.w], self.shapes), self._cfg(op="train", participants=fmt_ids([self.k]), hv_batches=0,
                                                      order_round=step["t"])

    def _handle_ga(self, step, res):
        if set(res) != {self.k}:
            raise RuntimeError(f"GA esperava só o cliente {self.k}")
        w_out = unpack(res[self.k][0], self.shapes)[0]
        pk = self._base_pk(step["t"])
        stepv = pk * (w_out - self.w)  # e^{-p_k tau X_k}: subtrai o passo de k avaliado no ponto atual
        ref, clipped = float("nan"), False
        clip = float(self.cfg.get("ga_clip", 0) or 0)
        if clip > 0:  # o passo reverso não pode ser maior que clip x o passo original de k nessa rodada
            rf = torch.load(os.path.join(self.base, "rounds", f"round_{step['t']:04d}.pt"))
            j = rf["participants"].index(self.k)
            ref = (rf["p"][j].item() * rf["delta"][j]).norm().item()
            nrm = stepv.norm().item()
            if math.isfinite(nrm) and nrm > clip * ref:
                stepv = stepv * (clip * ref / nrm)
                clipped = True
        w_new = self.w - stepv
        if torch.isfinite(w_new).all():
            self.w = w_new
        else:
            self.ga_diverged = True  # mantém o último ponto finito
        self.traj.append(self.w.clone())
        tl, ta = self._eval(self.w)
        m = res[self.k][2]
        self._log(dict(kind="ga", t=step["t"], j=step["j"], p_k=pk, test_loss=tl, test_acc=ta,
                       loss_k=float(m["loss_before"]), acc_k=float(m["acc_before"]), step_norm=stepv.norm().item(),
                       ref_norm=ref, clipped=clipped, diverged=self.ga_diverged))
        if step["last"]:
            self.models["ga"] = self.w.clone()
            torch.save(torch.stack(self.traj), os.path.join(self.out, "ga_traj.pt"))
            print(f"[unlearn] GA concluído acc_teste={ta:.4f}")

    # ------------------------------------------------------------------ todos os modos: avaliação por amostra
    def _build_persample(self, step):
        if self.mode in ("train", "retrain"):
            self.models = {"final": self.vT.clone()}
            if self.extra > 0:
                self.models["final_long"] = self.w.clone()
                torch.save(self.w, os.path.join(self.out, "final_long.pt"))
        names = step["models"]
        return pack([self.models[n] for n in names], self.shapes), self._cfg(op="persample", participants="all")

    def _handle_persample(self, step, res):
        names = step["models"]
        clients = {}
        for i, (arrs, _, _) in res.items():
            clients[i] = {nm: dict(loss=torch.as_tensor(arrs[2 * q]), correct=torch.as_tensor(arrs[2 * q + 1]))
                          for q, nm in enumerate(names)}
        test = {}
        for nm in names:
            set_vec(self.model, self.models[nm].to(self.device))
            l, c_, lg = per_sample(self.model, self.Xte, self.Yte, 512, return_logits=True)
            test[nm] = dict(loss=l, correct=c_, logits=lg)
        torch.save(dict(models=names, clients=clients, test=test), os.path.join(self.out, "persample.pt"))
        torch.save(self.models, os.path.join(self.out, "models.pt"))
        summary = {nm: dict(test_acc=test[nm]["correct"].mean().item(),
                            **({"acc_target": clients[self.k][nm]["correct"].mean().item()}
                               if self.mode != "train" else {})) for nm in names}
        self._log(dict(kind="persample", summary=summary))
        jdump(dict(done=True, elapsed_s=time.time() - self.t0, summary=summary), os.path.join(self.out, "done.json"))
        print("[server] concluído:", json.dumps(summary))

    # ------------------------------------------------------------------ interface Strategy (Flower)
    def initialize_parameters(self, client_manager):
        return ndarrays_to_parameters(pack([self.w], self.shapes))

    def configure_fit(self, server_round, parameters, client_manager):
        step = self.plan[server_round - 1]
        arrays, cfg = getattr(self, f"_build_{step['kind']}")(step)
        ins = FitIns(ndarrays_to_parameters(arrays), cfg)
        clients = client_manager.sample(num_clients=self.N, min_num_clients=self.N)
        return [(c, ins) for c in clients]

    def aggregate_fit(self, server_round, results, failures):
        if failures:
            raise RuntimeError(f"{len(failures)} falha(s) na rodada {server_round}: {failures[0]!r}")
        step = self.plan[server_round - 1]
        res = {}
        for _, fr in results:
            m = fr.metrics
            if bool(m.get("skipped", False)):
                continue
            res[int(m["cid"])] = (parameters_to_ndarrays(fr.parameters), fr.num_examples, m)
        getattr(self, f"_handle_{step['kind']}")(step, res)
        return ndarrays_to_parameters(pack([self.w], self.shapes)), {}

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "retrain", "unlearn"])
    ap.add_argument("--run", required=True, help="pasta do baseline (train cria; retrain/unlearn leem)")
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--tag", default="", help="sufixo da pasta de saída (ex.: execuções repetidas)")
    # train
    ap.add_argument("--dataset", choices=["mnist", "fmnist", "cifar10", "imagefolder"])
    ap.add_argument("--data-root")
    ap.add_argument("--img-size", type=int, default=32, help="só para imagefolder")
    ap.add_argument("--num-clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.5, help="Dirichlet non-IID; <=0 = IID")
    ap.add_argument("--fraction", type=float, default=1.0, help="fração de clientes por rodada")
    ap.add_argument("--partition", help="JSON de partição compartilhado entre execuções (criado se não existir)")
    ap.add_argument("--hv-probes", type=int, default=2, help="vetores Rademacher para Hv por cliente/rodada")
    ap.add_argument("--hv-batches", type=int, default=10, help="batches usados nos Hv do baseline (0 = todos)")
    ap.add_argument("--free-order", action="store_true", help="ordem de batches livre (sem semente por execução)")
    # retrain / unlearn
    ap.add_argument("--target", type=int, help="cliente k a remover")
    ap.add_argument("--scaled", action="store_true", help="retrain sem renormalização (gabarito do termo de Lie)")
    ap.add_argument("--reshuffle", action="store_true", help="retrain com outra ordem de batches (mede o piso de ruído)")
    ap.add_argument("--extra-rounds", type=int, default=0, help="retrain: rodadas extras sem k após T (v_{T+R})")
    ap.add_argument("--ga-clip", type=float, default=1.0,
                    help="GA: limita cada passo a clip x a norma do passo original de k (0 = sem limite)")
    ap.add_argument("--jvp-mode", default="tangent", choices=["tangent", "fd", "hvp"],
                    help="tangent = JVP exato do SGD local; fd = diferença finita (checagem); hvp = linearização barata")
    ap.add_argument("--fd-rel", type=float, default=1e-6, help="passo relativo da diferença finita (float64)")
    ap.add_argument("--hvp-batches", type=int, default=0, help="batches nos HVP/JVP do unlearning (0 = todos)")
    ap.add_argument("--no-bracket", action="store_true")
    ap.add_argument("--no-ga", action="store_true")
    ap.add_argument("--correction-rounds", type=int, default=10)
    ap.add_argument("--correct-from", default="propagated,naive,original",
                    help="pontos de partida das rodadas de correção (lista separada por vírgula)")
    args = ap.parse_args()

    orch = Orchestrator(args)
    fl.server.start_server(server_address=args.address,
                           config=fl.server.ServerConfig(num_rounds=len(orch.plan)),
                           strategy=orch, grpc_max_message_length=GRPC_MAX)


if __name__ == "__main__":
    main()
