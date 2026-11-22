"""
phase4.py — Fase 4 (offline, sobre execuções já concluídas; não usa Flower).

Objetivo: baixar o custo da remoção por propagação sem perder a rastreabilidade.

  1. Transporte só no servidor (zero trabalho dos clientes). J_t é modelado com o que o servidor guardou:
     pares secantes globais s_j = w_{j+1} - w_j, y_j = media_{-k}[g_i(w_{j+1}) - g_i(w_j)] ~ H_{-k} s_j
     (subespaço dos passos recentes) + curvatura média residual (Hutchinson); J v = exp(-tau H) v.
  2. Transporte exato esparso: o JVP exato do SGD local (o mesmo da Fase 3, só na direção de I) é pedido aos
     clientes apenas a cada m rodadas (alinhado ao fim); nas outras rodadas o transporte é a identidade.
     m = 1 é o JVP completo. O custo cai ~1/m e o JVP numa direção só já custa menos que as 3 direções da Fase 3.
  3. Índices antes de remover (P_k, ln A, rho, nu) e regra de decisão: remoção direta, remoção + fine-tuning
     ou alternativa segura.
  4. Varredura: qualquer conjunto de clientes como alvo (inclusive todos).
  5. Comparação com FedEraser (Liu et al., 2021) e FedRecover (Cao et al., 2023), reimplementados aqui.

Tudo roda num processo só, com os dados de cada cliente carregados como no client.py e a MESMA semente de
ordem de batches por (execução, rodada, cliente): o treino e o JVP simulados reproduzem os dos clientes Flower
(o replay da rodada 0 e o JVP completo contra o propagation.pt da Fase 3 conferem isso). O oráculo (retrain
exato) é lido do retrain Flower quando existe; senão é simulado aqui e guardado em cache.

Uso:
  python phase4.py --out /mnt/d/ful_runs_p3                     # alvos já usados, todas as execuções
  python phase4.py --out /mnt/d/ful_runs_p3 --targets all       # varredura com os 10 clientes
  python phase4.py --out /mnt/d/ful_runs_p3 --runs p01 --targets 0,3
Saída: <execução>/phase4/k<k>.json e oracle_k<k>.pt (cache do retrain). Retomável: pula alvos já feitos.
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # matmul determinístico na GPU (como no client.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import (batches, build_model, get_vec, hvp_multi, jvp_tangent, load_dataset,  # noqa: E402
                    load_partition, local_steps, num_classes, param_shapes, per_sample, set_vec, to_tensors)

# limiares da regra de decisão, fixados a partir da Fase 3 (clientes 2, 6 e 7) antes de ver os demais
THRESHOLDS = dict(nu_green=5.0, nu_red=20.0, P_green=0.3, P_red=0.5, amp_green=0.3, amp_red=0.5)
ABLATION_WINDOWS = (4, 8, 16)


def jload(p):
    with open(p) as f:
        return json.load(f)


def order_seed(s, rnd, cid):
    """idêntico ao client.py"""
    if s < 0:
        return None
    return (s * 1_000_003 + rnd * 10_007 + cid) % 2_147_483_647


def auc_member(loss_mem, loss_non):
    """AUC do ataque por limiar de loss (membros = D_k, não membros = teste); Mann-Whitney."""
    s = np.concatenate([-loss_mem, -loss_non])
    r = np.empty(len(s))
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    nm, nn = len(loss_mem), len(loss_non)
    return float((r[:nm].sum() - nm * (nm + 1) / 2) / (nm * nn))


def cosv(a, b):
    na, nb = a.norm().item(), b.norm().item()
    return float((a @ b).item() / (na * nb)) if na > 0 and nb > 0 else float("nan")


def decide(ind, thr):
    """regra de decisão com índices que não usam o retrain: direct | direct_ft | fallback."""
    nu, P, a = ind["nu"], ind["P_k"], ind["log_amp"]
    if any(not math.isfinite(v) for v in (nu, P, a)):
        return "fallback"
    if nu > thr["nu_red"] or P > thr["P_red"] or a > thr["amp_red"]:
        return "fallback"
    if nu <= thr["nu_green"] and P <= thr["P_green"] and a <= thr["amp_green"]:
        return "direct"
    return "direct_ft"


def lbfgs_mult(pairs, v):
    """B v pela representação compacta do L-BFGS (Byrd, Nocedal e Schnabel, 1994); usa só pares com s^T y > 0."""
    good = []
    for s, y in pairs:
        s, y = s.double(), y.double()
        if float(s @ y) > 1e-10 * s.norm().item() * y.norm().item():
            good.append((s, y))
    if not good:
        return torch.zeros_like(v)
    S = torch.stack([s for s, _ in good], 1)
    Y = torch.stack([y for _, y in good], 1)
    sl, yl = good[-1]
    sigma = float(yl @ yl / (sl @ yl))
    SY = S.T @ Y
    L = torch.tril(SY, -1)
    D = torch.diag(torch.diag(SY))
    M = torch.cat([torch.cat([sigma * S.T @ S, L], 1), torch.cat([L.T, -D], 1)], 0)
    W = torch.cat([sigma * S, Y], 1)
    vd = v.double()
    rhs = torch.cat([sigma * (S.T @ vd), Y.T @ vd])
    sol = torch.linalg.lstsq(M, rhs.unsqueeze(1)).solution.squeeze(1)
    return (sigma * vd - W @ sol).float()


def kl(lp, lq):
    """KL(p || q) média por amostra, p = oráculo."""
    a, b = F.log_softmax(lp, 1), F.log_softmax(lq, 1)
    return float((a.exp() * (a - b)).sum(1).mean())


_DATA = {}


class Run:
    def __init__(self, path, device, data_root=None):
        self.path, self.name, self.device = path, os.path.basename(path.rstrip("/")), torch.device(device)
        self.cfg = jload(os.path.join(path, "cfg.json"))
        c = self.cfg
        self.R, self.E, self.lr, self.bs = c["rounds"], c["epochs"], c["lr"], c["batch_size"]
        self.order = int(c.get("order_seed", -1))
        self.N, self.sizes = c["num_clients"], c["sizes"]
        self.participation = jload(os.path.join(path, "participation.json"))
        key = (c["partition"], c["dataset"])
        if key not in _DATA:
            t0 = time.perf_counter()
            part = load_partition(c["partition"])
            root = data_root or c["data_root"]
            ds = load_dataset(c["dataset"], root, True, part["img_size"])
            te = load_dataset(c["dataset"], root, False, part["img_size"])
            _DATA.clear()
            _DATA[key] = dict(clients=[to_tensors(ds, idx, self.device) for idx in part["indices"]],
                              test=to_tensors(te, list(range(len(te))), self.device), C=num_classes(te),
                              img=part["img_size"])
            print(f"[phase4] dados em {self.device} ({time.perf_counter() - t0:.0f}s)")
        D = _DATA[key]
        self.clients, (self.Xte, self.Yte) = D["clients"], D["test"]
        self.model = build_model(c["dataset"], D["img"], D["C"]).to(self.device)
        self.d = sum(int(np.prod(s)) for s in param_shapes(self.model))
        self.w0 = torch.load(os.path.join(path, "w0.pt")).float()
        self.wT = torch.load(os.path.join(path, "final.pt")).float()
        self.units = 0.0  # trabalho dos clientes, em passos de SGD equivalentes (1 passo = 1 forward+backward)
        self._ycache = {}
        self._load_history()

    def _load_history(self):
        t0 = time.perf_counter()
        R, d = self.R, self.d
        self.W = torch.zeros(R + 1, d)
        self.P, self.delta, self.gin, self.hutch = [], {}, {}, {}
        for t in range(R):
            rf = torch.load(os.path.join(self.path, "rounds", f"round_{t:04d}.pt"), map_location="cpu")
            self.W[t] = rf["w_t"]
            if t == R - 1:
                self.W[R] = rf["w_tp1"]
            P = list(rf["participants"])
            self.P.append(P)
            for j, i in enumerate(P):
                self.delta[(t, i)] = rf["delta"][j].float().clone()
                self.gin[(t, i)] = rf["g_in"][j].float().clone()
                if rf.get("Hr") is not None and rf.get("probes") is not None:
                    self.hutch[(t, i)] = float((rf["probes"] * rf["Hr"][j]).sum(1).mean())  # ~ tr(H_i)
            del rf
        self.load_seconds = time.perf_counter() - t0

    # ------------------------------------------------------------------ simulação dos clientes
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def local_update(self, cid, w, rnd, frac=1.0):
        """mesmo laço do local_train do client.py, com a mesma semente de ordem; devolve Delta = w_out - w_in."""
        X, Y = self.clients[cid]
        set_vec(self.model, w)
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        sd = order_seed(self.order, rnd, cid)
        gen = torch.Generator().manual_seed(sd) if sd is not None else None
        cap = max(1, math.ceil(frac * local_steps(len(Y), self.E, self.bs)))
        steps = 0
        for _ in range(self.E):
            for xb, yb in batches(X, Y, self.bs, True, gen):
                if steps >= cap:
                    break
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(self.model(xb), yb).backward()
                opt.step()
                steps += 1
        self.units += steps
        return get_vec(self.model).cpu() - w

    def weights(self, P):
        n = torch.tensor([self.sizes[i] for i in P], dtype=torch.float64)
        return (n / n.sum()).float()

    def fedavg_round(self, w, P, rnd):
        if not P:
            return w.clone()
        p = self.weights(P)
        upd = torch.zeros_like(w)
        for j, i in enumerate(P):
            upd += p[j] * self.local_update(i, w, rnd)
        return w + upd

    def rest_all(self, k):
        return [i for i in range(self.N) if i != k]

    def round_units(self, k):
        return float(sum(local_steps(self.sizes[i], self.E, self.bs) for i in self.rest_all(k)))

    def replay_check(self):
        """refaz o treino local de um cliente na rodada 0 e compara com o Delta salvo pelo Flower."""
        i = self.P[0][0]
        u = self.local_update(i, self.W[0], 0)
        ref = self.delta[(0, i)]
        return float((u - ref).norm() / max(ref.norm().item(), 1e-30))

    def time_costs(self, k, reps=3):
        """segundos de uma rodada de treino e de uma rodada de JVP (1 direção), sem k, neste mesmo processo.
        Intercaladas e com mediana de reps medidas, para que as duas sofram as mesmas condições da máquina."""
        u0 = self.units
        rest = self.rest_all(k)
        v = torch.randn(self.d) * 1e-3
        self.fedavg_round(self.W[0], rest, 0)  # aquecimento
        self.jvp_round(0, rest, [v])
        tr, jv = [], []
        for q in range(reps):
            t = min(q + 1, self.R - 1)
            self._sync()
            t0 = time.perf_counter()
            self.fedavg_round(self.W[t], rest, t)
            self._sync()
            tr.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            self.jvp_round(t, rest, [v])
            self._sync()
            jv.append(time.perf_counter() - t0)
        self.units = u0
        return float(np.median(tr)), float(np.median(jv))

    # ------------------------------------------------------------------ oráculo
    def oracle(self, k, extra):
        cache = os.path.join(self.path, "phase4", f"oracle_k{k}.pt")
        need = self.R + extra + 1
        if os.path.exists(cache):
            o = torch.load(cache)
            if o["traj"].shape[0] >= need:
                return o["traj"][:need], o["source"]
        traj, source = None, "simulated"
        fl = os.path.join(self.path, f"retrain_k{k}")
        if os.path.exists(os.path.join(fl, "done.json")):
            ws, last, t = [], None, 0
            while len(ws) < need - 1 and os.path.exists(os.path.join(fl, "rounds", f"round_{t:04d}.pt")):
                rf = torch.load(os.path.join(fl, "rounds", f"round_{t:04d}.pt"), map_location="cpu")
                ws.append(rf["w_t"].float())
                last = rf["w_tp1"].float()
                t += 1
                del rf
            if ws:
                traj, source = ws + [last], "flower"
        if traj is None:
            traj = [self.w0.clone()]
        t1 = time.perf_counter()
        while len(traj) < need:  # simula o que faltar (tudo, ou só as rodadas extras)
            t = len(traj) - 1
            P = [i for i in self.participation[t] if i != k] if t < self.R else self.rest_all(k)
            traj.append(self.fedavg_round(traj[-1], P, t))
            if source == "flower":
                source = "flower+simulated"
        if source != "flower":
            print(f"[phase4]   oráculo k={k} simulado em {time.perf_counter() - t1:.0f}s")
        traj = torch.stack(traj[:need])
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        torch.save(dict(traj=traj, source=source), cache)
        return traj, source

    # ------------------------------------------------------------------ transporte só no servidor
    def _y(self, j, com):
        key = (j, tuple(com))
        if key not in self._ycache:
            wj = self.weights(com)
            y = torch.zeros(self.d)
            for q, i in enumerate(com):
                y += wj[q] * (self.gin[(j + 1, i)] - self.gin[(j, i)])
            self._ycache[key] = y
        return self._ycache[key]

    def transport(self, v, t, rest, window, gmax, complement):
        """J_{-k}(w_t) v ~ exp(-tau H_{-k}) v, com H_{-k} modelada no subespaço secante e na média residual."""
        pr = self.weights(rest)
        tau = self.lr * float(np.mean([local_steps(self.sizes[i], self.E, self.bs) for i in rest]))
        lam_min = -math.log(gmax) / tau

        def f(x):
            return torch.exp(-tau * torch.clamp(x, min=lam_min))

        hs = [self.hutch.get((t, i)) for i in rest]
        trace = float(sum(pr[j].item() * h for j, h in enumerate(hs))) if all(h is not None for h in hs) else None
        cols_s, cols_y = [], []
        if window > 0:
            for j in range(max(0, t - window // 2), min(self.R - 2, t + window // 2) + 1):
                com = [i for i in rest if (j, i) in self.gin and (j + 1, i) in self.gin]
                if com:
                    cols_s.append(self.W[j + 1] - self.W[j])
                    cols_y.append(self._y(j, com))
        vd = v.double()
        if not cols_s:  # ablação isotrópica: só a curvatura média
            sig = max(trace / self.d, 0.0) if (trace is not None and complement == "hutch") else 0.0
            return (f(torch.tensor(sig, dtype=torch.float64)) * vd).float()
        Sm, Ym = torch.stack(cols_s, 1).double(), torch.stack(cols_y, 1).double()
        Q, Rr = torch.linalg.qr(Sm)
        dg = Rr.diag().abs()
        keep = dg > 1e-8 * dg.max()
        Q, Sm, Ym = Q[:, keep], Sm[:, keep], Ym[:, keep]
        Hq = (Q.T @ Ym) @ torch.linalg.pinv(Q.T @ Sm)
        Hq = 0.5 * (Hq + Hq.T)
        lam, E = torch.linalg.eigh(Hq)
        m = Q.shape[1]
        sig = 0.0
        if complement == "hutch" and trace is not None:  # curvatura média fora do subespaço (traço residual)
            sig = max((trace - float(lam.sum())) / max(self.d - m, 1), 0.0)
        c = Q.T @ vd
        out = f(torch.tensor(sig, dtype=torch.float64)) * (vd - Q @ c) + Q @ (E @ (f(lam) * (E.T @ c)))
        return out.float()

    def injection(self, t, k):
        """u = p_k (Delta_k - media_{-k} Delta), como no server.py."""
        P = self.P[t]
        if k not in P:
            return torch.zeros(self.d)
        rest = [i for i in P if i != k]
        pk = self.sizes[k] / sum(self.sizes[i] for i in P)
        dbar = torch.zeros(self.d)
        if rest:
            pr = self.weights(rest)
            for j, i in enumerate(rest):
                dbar += pr[j] * self.delta[(t, i)]
        return pk * (self.delta[(t, k)] - dbar)

    def propagate_server(self, k, window, gmax, complement="hutch"):
        self._ycache.clear()  # o cronômetro inclui montar os pares secantes
        t0 = time.perf_counter()
        I, S = torch.zeros(self.d), torch.zeros(self.d)
        hist_I, hist_S = [], []
        for t in range(self.R):
            rest = [i for i in self.P[t] if i != k]
            u = self.injection(t, k)
            if rest and I.norm() > 0:
                I = self.transport(I, t, rest, window, gmax, complement)
            I, S = I + u, S + u
            hist_I.append(I.clone())
            hist_S.append(S.clone())
        return I, S, torch.stack(hist_I), torch.stack(hist_S), time.perf_counter() - t0

    # ------------------------------------------------------------------ transporte exato esparso (JVP dos clientes)
    def jvp_round(self, t, rest, dirs):
        """J_{-k}(w_t) v para várias direções numa passada só (mesma trajetória local, mesma ordem de batches)."""
        pr = self.weights(rest)
        outs = [torch.zeros(self.d) for _ in dirs]
        D = [v.to(self.device) for v in dirs]
        for j, i in enumerate(rest):
            X, Y = self.clients[i]
            sd = order_seed(self.order, t, i)
            V = jvp_tangent(self.model, X, Y, self.W[t], D, self.E, self.lr, self.bs, seed=sd if sd is not None else t)
            for q in range(len(dirs)):
                outs[q] += pr[j] * V[q].cpu()
            self.units += (1 + 2 * len(dirs)) * local_steps(len(Y), self.E, self.bs)
        return outs

    def exact_rounds(self, m):
        """rodadas com JVP exato no esquema esparso: a cada m rodadas, alinhado à última."""
        return {t for t in range(self.R) if (self.R - 1 - t) % m == 0}

    def propagate_exact(self, k, schedules, nonexp):
        """I(t+1) = J_t I(t) + u_t com J_t exato nas rodadas do esquema e identidade nas outras.
        schedules: lista de m; nonexp: também o JVP completo sem crescimento de norma (só rotação)."""
        names = [f"sparse{m}" for m in schedules] + (["nonexp"] if nonexp else [])
        ex = {f"sparse{m}": self.exact_rounds(m) for m in schedules}
        if nonexp:
            ex["nonexp"] = set(range(self.R))
        I = {n: torch.zeros(self.d) for n in names}
        hist = {n: [] for n in names}
        calls = {n: 0 for n in names}
        for t in range(self.R):
            rest = [i for i in self.P[t] if i != k]
            u = self.injection(t, k)
            act = [n for n in names if t in ex[n] and I[n].norm() > 0]
            if rest and act:
                outs = self.jvp_round(t, rest, [I[n] for n in act])
                for n, v in zip(act, outs):
                    if n == "nonexp" and v.norm() > I[n].norm():
                        v = v * (I[n].norm() / v.norm())
                    I[n] = v
                    calls[n] += 1
            for n in names:
                I[n] = I[n] + u
                hist[n].append(I[n].clone())
            if (t + 1) % 10 == 0:
                print(f"[phase4]     JVP esparso: rodada {t + 1}/{self.R}", flush=True)
        return I, {n: torch.stack(h) for n, h in hist.items()}, calls

    # ------------------------------------------------------------------ índices e avaliação
    def hvp_rest(self, w, v, k, max_batches):
        rest = self.rest_all(k)
        pr = self.weights(rest)
        out = torch.zeros(self.d)
        set_vec(self.model, w)
        vd = v.to(self.device)
        for j, i in enumerate(rest):
            X, Y = self.clients[i]
            out += pr[j] * hvp_multi(self.model, X, Y, [vd], self.bs, max_batches)[0].cpu()
            nb = math.ceil(len(Y) / self.bs)
            self.units += 2 * (nb if max_batches <= 0 else min(max_batches, nb))  # HVP ~ 2 passos
        return out

    def geometry(self, I, S):
        """índices geométricos sem custo: intensidade, desvio, amplificação, ângulo."""
        nI, nS = I.norm().item(), S.norm().item()
        c = cosv(I, S)
        a = math.log(nI / nS) if nI > 0 and nS > 0 else float("nan")
        th = math.acos(max(-1.0, min(1.0, c))) if math.isfinite(c) else float("nan")
        return dict(P_k=nI / (self.wT - self.w0).norm().item(),
                    rho=(I - S).norm().item() / nI if nI > 0 else float("nan"), log_amp=a, angle_rad=th,
                    rho_star=math.sqrt(a * a + th * th) if math.isfinite(a + th) else float("nan"),
                    I_norm=nI, S_norm=nS)

    def indices(self, I, S, k, hvp_batches):
        """geometria + nu (não linearidade: quanto a curvatura dos demais muda entre w_T e w_T - Î)."""
        out = self.geometry(I, S)
        u0 = self.units
        self._sync()
        t0 = time.perf_counter()
        HT = self.hvp_rest(self.wT, I, k, hvp_batches)
        Hu = self.hvp_rest(self.wT - I, I, k, hvp_batches)
        self._sync()
        out.update(nu=(HT - Hu).norm().item() / HT.norm().item() if HT.norm() > 0 else float("nan"),
                   probe_units=self.units - u0, probe_seconds=time.perf_counter() - t0)
        return out

    @torch.no_grad()
    def evaluate(self, w, k):
        set_vec(self.model, w)
        lt, ct, lg = per_sample(self.model, self.Xte, self.Yte, 512, return_logits=True)
        Xk, Yk = self.clients[k]
        lk, ck = per_sample(self.model, Xk, Yk, 512)
        return dict(test_loss=lt, test_correct=ct, logits=lg, k_loss=lk, k_correct=ck)

    # ------------------------------------------------------------------ fine-tuning e baselines publicados
    def finetune(self, start, k, rounds):
        """rodadas FedAvg sem k a partir de start, com a ordem das rodadas R + j (como as correções do Flower)."""
        w = start.clone()
        for j in range(rounds):
            w = self.fedavg_round(w, self.rest_all(k), self.R + j)
        return w

    def federaser(self, k, dt, frac):
        """FedEraser (Liu et al., 2021): refaz só as rodadas retidas (a cada dt) com treino curto de calibração
        (frac da época local); cada update calibrado recebe a norma do update antigo daquele cliente."""
        w = self.w0.clone()
        for t in range(0, self.R, dt):
            P = [i for i in self.P[t] if i != k]
            if not P:
                continue
            p = self.weights(P)
            upd = torch.zeros(self.d)
            for j, i in enumerate(P):
                cal = self.local_update(i, w, t, frac)
                nc = cal.norm().item()
                upd += p[j] * (self.delta[(t, i)].norm().item() * cal / nc if nc > 0 else cal)
            w = w + upd
        return w

    def fedrecover(self, k, warm, period, final, mem, abn):
        """FedRecover (Cao et al., 2023): rodadas exatas no aquecimento, periódicas e no fim; nas demais, o update
        de cada cliente é estimado pelo histórico, g(w_bar) ~ g(w_t) + B (w_bar - w_t) com L-BFGS e g = -Delta.
        Estimativa anômala (norma > abn x a antiga) vira pedido exato ao cliente."""
        w = self.w0.clone()
        buf = {i: [] for i in range(self.N)}
        n_exact = n_est = 0
        self.fr_rounds = 0
        for t in range(self.R):
            P = [i for i in self.P[t] if i != k]
            if not P:
                continue
            p = self.weights(P)
            exact_round = t < warm or t >= self.R - final or (t - warm) % period == 0
            upd = torch.zeros(self.d)
            s = w - self.W[t]
            ne0 = n_exact
            for j, i in enumerate(P):
                old = self.delta[(t, i)]
                new = None
                if not exact_round and buf[i]:
                    est = old - lbfgs_mult(buf[i], s)
                    ne = est.norm().item()
                    if math.isfinite(ne) and ne <= abn * old.norm().item():
                        new = est
                        n_est += 1
                if new is None:
                    new = self.local_update(i, w, t)
                    n_exact += 1
                    if s.norm() > 0:
                        buf[i] = (buf[i] + [(s.clone(), old - new)])[-mem:]  # y = g(w_bar) - g(w_t)
                upd += p[j] * new
            self.fr_rounds += int(n_exact > ne0)
            w = w + upd
        return w, n_exact, n_est


def summarize(ev, ref_ev, w, ref_w, gap):
    auc = auc_member(ev["k_loss"].numpy(), ev["test_loss"].numpy())
    auc_ref = auc_member(ref_ev["k_loss"].numpy(), ref_ev["test_loss"].numpy())
    return dict(eps=(w - ref_w).norm().item() / gap, test_acc=ev["test_correct"].mean().item(),
                acc_target=ev["k_correct"].mean().item(),
                d_acc_target=ev["k_correct"].mean().item() - ref_ev["k_correct"].mean().item(),
                mia_auc=auc, mia_gap=auc - auc_ref, kl=kl(ref_ev["logits"], ev["logits"]))


def flower_seconds(path, kind, skip_extra=False):
    """duração mediana de um passo de um tipo x número de passos (robusto ao tempo de partida)."""
    steps = [json.loads(line) for line in open(path) if line.strip()]
    durs, prev, n = [], None, 0
    for m in steps:
        if m.get("kind") == kind and not (skip_extra and m.get("extra")):
            n += 1
            if prev is not None:
                durs.append(m["elapsed_s"] - prev)
        prev = m.get("elapsed_s", prev)
    return float(np.median(durs) * n) if durs else float("nan")


def timed(run, fn):
    u0 = run.units
    run._sync()
    t0 = time.perf_counter()
    out = fn()
    run._sync()
    return out, time.perf_counter() - t0, run.units - u0


def process(run, k, a, sec_round, sec_jvp):
    main = f"sparse{a.sparse_m}"
    out = dict(run=run.name, k=k, R=run.R, n_k=run.sizes[k], N=run.N, ft_rounds=a.ft_rounds, window=a.window,
               gmax=a.gmax, complement=a.complement, schedules=a.schedules, main=main, thresholds=THRESHOLDS,
               fallback=a.fallback)
    traj, source = run.oracle(k, a.ft_rounds)
    vT, vL = traj[run.R], traj[run.R + a.ft_rounds]
    It_T = run.W[run.R] - vT
    gap = It_T.norm().item()
    out["oracle_source"] = source
    ru = run.round_units(k)
    retrain_units, retrain_sec = run.R * ru, run.R * sec_round
    out["cost_reference"] = dict(retrain_units=retrain_units, retrain_seconds=retrain_sec, round_seconds=sec_round,
                                 round_units=ru, jvp_round_seconds=sec_jvp)

    # --- estimativas de I(T): ingênua, só no servidor, exata esparsa (e completa), e a da Fase 3 (Flower)
    I_srv, S, h_srv, h_S, sec_srv = run.propagate_server(k, a.window, a.gmax, a.complement)
    est = {"naive": (S, h_S), "server": (I_srv, h_srv)}
    cost = {"naive": (0.0, 0.0, 0), "server": (sec_srv, 0.0, 0)}
    t0 = time.perf_counter()
    I_ex, h_ex, calls = run.propagate_exact(k, a.schedules, a.nonexp)
    out["exact_shared_pass_seconds"] = time.perf_counter() - t0
    out["jvp_calls"] = calls
    for n in I_ex:
        est[n] = (I_ex[n], h_ex[n])
        cost[n] = (calls[n] * sec_jvp, calls[n] * 3.0 * ru, calls[n])  # como se rodasse sozinho: rodadas de JVP x custo medido
    tdir = os.path.join(run.path, f"unlearn_k{k}_tangent")
    if os.path.exists(os.path.join(tdir, "propagation.pt")):
        hf = torch.load(os.path.join(tdir, "propagation.pt"), map_location="cpu")["I"].float()
        est["flower"] = (hf[-1], hf)
        fu, fr = os.path.join(tdir, "metrics.jsonl"), os.path.join(run.path, f"retrain_k{k}", "metrics.jsonl")
        fl_cost = float("nan")
        if os.path.exists(fu) and os.path.exists(fr):
            fc = dict(propagation=flower_seconds(fu, "propagate"), retrain=flower_seconds(fr, "train", skip_extra=True))
            out["flower_cost"] = fc
            fl_cost = fc["propagation"] / fc["retrain"] * retrain_sec  # razão do Flower no relógio deste processo
        cost["flower"] = (fl_cost, (run.R - 1) * 7.0 * ru, run.R)  # 3 direções (I, z, u): ~7 passos por passo local
        if "sparse1" in est:
            ref = est["flower"][0]
            out["tangent_replay"] = dict(rel_diff=(est["sparse1"][0] - ref).norm().item() / max(ref.norm().item(), 1e-30),
                                         cos=cosv(est["sparse1"][0], ref))

    # --- índices: geometria para todas as estimativas; nu e decisão pela estimativa principal
    out["geometry"] = {n: run.geometry(I, S) for n, (I, _) in est.items()}
    out["indices_true"] = dict(P_true=gap / (run.wT - run.w0).norm().item(), rho_true=(It_T - S).norm().item() / gap,
                               log_amp_true=math.log(gap / S.norm().item()) if S.norm() > 0 else float("nan"),
                               angle_true=math.acos(max(-1.0, min(1.0, cosv(It_T, S)))))
    ind = run.indices(est[main][0], S, k, a.hvp_batches)
    out["indices"] = ind
    strategy = decide(ind, THRESHOLDS)
    out["decision"] = strategy

    # --- rastreabilidade por rodada contra a influência verdadeira I(t) = w_t - v_t
    tr = []
    for t in range(run.R):
        It = run.W[t + 1] - traj[t + 1]
        nt = max(It.norm().item(), 1e-30)
        row = dict(t=t, I_true_norm=It.norm().item())
        for n, (_, h) in est.items():
            row[f"cos_{n}"] = cosv(h[t], It)
            row[f"err_{n}"] = (h[t] - It).norm().item() / nt
            row[f"norm_{n}"] = h[t].norm().item()
        tr.append(row)
    out["trajectory"] = tr

    # --- modelos: nome -> (w, segundos, trabalho dos clientes, rodadas de comunicação com os clientes)
    M = {"original": (run.wT, 0.0, 0.0, 0)}
    for n, (I, _) in est.items():
        M[n] = (run.wT - I,) + tuple(cost[n])
    starts = {"sparse": M[main], "naive": M["naive"], "original": M["original"], "server": M["server"]}
    for src_name in a.ft_from:
        w0_, s0_, u0_, c0_ = starts[src_name]
        name = {"sparse": "sparse_ft", "naive": "naive_ft", "original": "ft_only", "server": "server_ft"}[src_name]
        w, s_, u_ = timed(run, lambda st=w0_: run.finetune(st, k, a.ft_rounds))
        M[name] = (w, s_ + s0_, u_ + u0_, c0_ + a.ft_rounds)
    if not a.skip_baselines:
        w, s_, u_ = timed(run, lambda: run.federaser(k, a.fe_dt, a.fe_frac))
        M["federaser"] = (w, s_, u_, len(range(0, run.R, a.fe_dt)))
        (w, ne, nst), s_, u_ = timed(run, lambda: run.fedrecover(k, a.fr_warm, a.fr_period, a.fr_final,
                                                                   a.fr_mem, a.fr_abn))
        M["fedrecover"] = (w, s_, u_, run.fr_rounds)
        out["fedrecover_counts"] = dict(exact=ne, estimated=nst, rounds=run.fr_rounds)

    ev_T, ev_L = run.evaluate(vT, k), run.evaluate(vL, k)
    res = {}
    for name, (w, s_, u_, c_) in M.items():
        longref = name.endswith("_ft") or name == "ft_only"
        ref_ev, ref_w = (ev_L, vL) if longref else (ev_T, vT)
        r = summarize(run.evaluate(w, k), ref_ev, w, ref_w, gap)
        r.update(reference="oracle_long" if longref else "oracle", seconds=s_, client_units=u_, comm_rounds=c_,
                 rel_seconds=s_ / retrain_sec, rel_client=u_ / retrain_units, rel_comm=c_ / run.R)
        res[name] = r
    for name, ev, f in (("oracle", ev_T, 1.0), ("oracle_long", ev_L, (run.R + a.ft_rounds) / run.R)):
        res[name] = dict(eps=0.0, test_acc=ev["test_correct"].mean().item(), acc_target=ev["k_correct"].mean().item(),
                         d_acc_target=0.0, mia_auc=auc_member(ev["k_loss"].numpy(), ev["test_loss"].numpy()),
                         mia_gap=0.0, kl=0.0, reference=name, seconds=retrain_sec * f, client_units=retrain_units * f,
                         comm_rounds=run.R * f, rel_seconds=f, rel_client=f, rel_comm=f)

    # --- a regra: sempre paga a propagação principal + a sonda do nu; depois, a estratégia escolhida
    pick = {"direct": main, "direct_ft": "sparse_ft", "fallback": a.fallback}[strategy]
    if pick not in res:
        pick = main
    r = dict(res[pick])
    base_s, base_u, base_c = cost[main]
    if pick in (main, "sparse_ft"):
        base_s, base_u, base_c = 0.0, 0.0, 0  # já incluído
    r.update(picked=pick, seconds=r["seconds"] + base_s + ind["probe_seconds"],
             client_units=r["client_units"] + base_u + ind["probe_units"], comm_rounds=r["comm_rounds"] + base_c + 1)
    r.update(rel_seconds=r["seconds"] / retrain_sec, rel_client=r["client_units"] / retrain_units,
             rel_comm=r["comm_rounds"] / run.R)
    res["rule"] = r
    out["methods"] = res

    # --- ablação barata do transporte só no servidor (janela e curvatura fora do subespaço)
    abl = []
    for win in (0,) + ABLATION_WINDOWS:
        for comp in ("hutch", "identity"):
            Ia, _, hIa, _, sa = run.propagate_server(k, win, a.gmax, comp)
            r = summarize(run.evaluate(run.wT - Ia, k), ev_T, run.wT - Ia, vT, gap)
            r.update(window=win, complement=comp, seconds=sa, cos_T=cosv(Ia, It_T),
                     cos_mean=float(np.nanmean([cosv(hIa[t], run.W[t + 1] - traj[t + 1]) for t in range(run.R)])))
            abl.append(r)
    out["ablation"] = abl
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="pasta com as execuções (p01, p02, ...)")
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--targets", default="existing", help="existing | all | lista separada por vírgula")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-root")
    ap.add_argument("--schedules", default="1,2,3,5,10",
                    help="esquemas do JVP exato esparso: m = a cada m rodadas (1 = completo)")
    ap.add_argument("--sparse-m", type=int, default=3, help="esquema principal (regra de decisão e fine-tuning)")
    ap.add_argument("--nonexp", action="store_true", help="também o JVP completo sem crescimento de norma (diagnóstico)")
    ap.add_argument("--window", type=int, default=8, help="só no servidor: pares secantes em torno de cada rodada")
    ap.add_argument("--gmax", type=float, default=1.5, help="só no servidor: crescimento máximo por rodada")
    ap.add_argument("--complement", default="hutch", choices=["hutch", "identity"],
                    help="só no servidor: curvatura fora do subespaço (média residual de Hutchinson ou zero)")
    ap.add_argument("--hvp-batches", type=int, default=10, help="batches por cliente na sonda do nu (0 = todos)")
    ap.add_argument("--ft-rounds", type=int, default=10)
    ap.add_argument("--ft-from", default="sparse,naive,original",
                    help="pontos de partida do fine-tuning: sparse, naive, original, server")
    ap.add_argument("--fallback", default="naive_ft", choices=["naive_ft", "ft_only", "oracle"])
    ap.add_argument("--fe-dt", type=int, default=2, help="FedEraser: intervalo de calibração")
    ap.add_argument("--fe-frac", type=float, default=0.5, help="FedEraser: fração da época local na calibração")
    ap.add_argument("--fr-warm", type=int, default=5, help="FedRecover: rodadas exatas iniciais")
    ap.add_argument("--fr-period", type=int, default=10, help="FedRecover: correção exata periódica")
    ap.add_argument("--fr-final", type=int, default=3, help="FedRecover: rodadas exatas finais")
    ap.add_argument("--fr-mem", type=int, default=5, help="FedRecover: pares no buffer do L-BFGS")
    ap.add_argument("--fr-abn", type=float, default=3.0, help="FedRecover: limiar de anomalia (razão de normas)")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.schedules = sorted({int(x) for x in a.schedules.split(",")} | {a.sparse_m})
    a.ft_from = [x for x in a.ft_from.split(",") if x]

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    names = a.runs or sorted(d for d in os.listdir(a.out) if os.path.exists(os.path.join(a.out, d, "cfg.json"))
                             and os.path.isdir(os.path.join(a.out, d, "rounds"))
                             and jload(os.path.join(a.out, d, "cfg.json")).get("mode") == "train")
    print(f"[phase4] execuções: {' '.join(names)}")
    t_all = time.perf_counter()
    for name in names:
        path = os.path.join(a.out, name)
        cfg = jload(os.path.join(path, "cfg.json"))
        if a.targets == "existing":
            tf = [p for p in (os.path.join(path, "targets.txt"), os.path.join(a.out, "targets.txt")) if os.path.exists(p)]
            targets = [int(x) for x in open(tf[0]).read().split()] if tf else \
                sorted(int(d[9:]) for d in os.listdir(path) if d.startswith("retrain_k") and d[9:].isdigit())
        elif a.targets == "all":
            targets = list(range(cfg["num_clients"]))
        else:
            targets = [int(x) for x in a.targets.split(",")]
        todo = [k for k in targets if a.overwrite or not os.path.exists(os.path.join(path, "phase4", f"k{k}.json"))]
        if not todo:
            print(f"[phase4] {name}: nada a fazer")
            continue
        run = Run(path, a.device, a.data_root)
        rc = run.replay_check()
        print(f"[phase4] {name}: histórico em {run.load_seconds:.0f}s · replay da rodada 0: erro relativo {rc:.1e}"
              + ("  << ATENÇÃO: o treino simulado difere do original" if rc > 1e-3 else ""))
        sec_round, sec_jvp = run.time_costs(todo[0])
        print(f"[phase4] {name}: rodada de treino {sec_round:.2f}s · rodada de JVP (1 direção) {sec_jvp:.2f}s")
        for k in todo:
            t0 = time.perf_counter()
            out = process(run, k, a, sec_round, sec_jvp)
            out["replay_check"] = rc
            os.makedirs(os.path.join(path, "phase4"), exist_ok=True)
            with open(os.path.join(path, "phase4", f"k{k}.json"), "w") as f:
                json.dump(out, f, indent=1)
            m, tr, mn = out["methods"], out["trajectory"][-1], out["main"]
            rep = out.get("tangent_replay")
            print(f"[phase4] {name} k={k} [{out['oracle_source']}] {time.perf_counter() - t0:.0f}s | cos(Î,I) "
                  + " ".join(f"{n}={tr['cos_' + n]:.3f}" for n in ("naive", "server", mn, "sparse1", "flower")
                             if "cos_" + n in tr)
                  + f" | {mn}: {m[mn]['rel_seconds']:.2f}x retrain, MIA gap {m[mn]['mia_gap']:+.3f}"
                  f" (original {m['original']['mia_gap']:+.3f}) | decisão {out['decision']}"
                  + (f" | JVP vs Fase 3: dif. rel. {rep['rel_diff']:.1e}" if rep else ""))
        del run
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[phase4] fim em {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
