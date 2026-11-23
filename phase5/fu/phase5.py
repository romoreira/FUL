"""
phase5.py — o mesmo método e a mesma avaliação do CIFAR-10, agora em histologia colorretal (Kather et al., 2016).

Configuração (o mesmo protocolo do CIFAR-10; só os dados mudam):
  - Dados: Kather_texture_2016_image_tiles_5000 (8 classes, 625 tiles 150x150 por classe), reduzidos para 64x64.
  - Divisão 80/20 estratificada, nova a cada execução (semente sorteada e gravada no cfg.json).
  - 8 clientes, partição Dirichlet alpha = 0.5 sobre os rótulos (nova a cada execução); clientes renumerados por tamanho
    (cliente 0 = o que tem mais dados), para que "cliente k" signifique a mesma posição em todas as execuções.
  - Modelo: a mesma SmallCNN do CIFAR-10 (common.py: conv 5x5 16 -> conv 5x5 32 -> fc 128 -> fc 8), treinada do zero;
    normalização pela média e desvio por canal do treino da execução.
  - Treino local: SGD puro (lr 0.05, sem momento), batch 64, como no CIFAR-10. Cada cliente aqui tem ~10x menos imagens
    que no CIFAR-10, então são 10 épocas locais: ~78 passos de SGD por cliente por rodada, o mesmo do CIFAR-10. O número
    de passos locais é o que define o operador de transporte J_t.
  - FedAvg, T = 30 rodadas, todos os clientes em todas as rodadas; fine-tuning R = 10 rodadas.
  - Ordem dos batches fixada por (semente da execução, rodada, cliente): o retrain é o contrafactual exato.
  - JVP por forward-over-reverse (torch.func), sem modo determinístico só dentro do JVP: treino, oráculo e baselines
    continuam determinísticos.
  - Opções: --arch mobilenet_v2 (ImageNet, BN congelado, 150x150, SGD lr 0.01) e --optimizer adam. Diagnóstico com a
    MobileNetV2: lr * lambda_max = 7 na rodada 0 (acima de 2), e a linearização explode; a SmallCNN fica estável.

Unlearning (igual ao phase4.py):
  - transporte exato esparso (JVP a cada m rodadas, m = 1, 2, 3, 5, 10; principal m = 3), subtração ingênua,
  - Ours + FT, ingênua + FT, só FT, FedEraser, FedRecover, retrain (oráculo) e retrain T+R,
  - índices (P_k, rho, ln A, theta, nu) e regra de decisão com o limiar calibrado no CIFAR-10 (nu <= 0.623),
  - MIA estratificado por classe (não-membros do teste com as mesmas classes dos dados do cliente removido).
  Saída: <execução>/unlearn/k<k>.json, no mesmo formato do phase4.py (lido pelo phase4_figures.py).

Uso:
  python phase5.py train   --data /mnt/d/DATASET_COLO/Kather_texture_2016_image_tiles_5000 --out /mnt/d/ful_runs_p5cnn
  python phase5.py unlearn --out /mnt/d/ful_runs_p5cnn [--targets all|calib|0,3] [--run-names p01 p02]
Retomável: execuções com done.json e alvos com k<k>.json são pulados.
"""
import argparse
import contextlib
import glob
import json
import math
import os
import secrets
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # matmul determinístico na GPU

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import SmallCNN, batches, get_vec, local_steps, set_vec  # noqa: E402
from phase4 import cosv, decide, kl, lbfgs_mult, order_seed  # noqa: E402

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CIFAR_NU = 0.6232193104904615  # limiar da regra calibrado no CIFAR-10 (clientes 2, 6, 7)
EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
# padrões por arquitetura: a SmallCNN repete o protocolo do CIFAR-10 (SGD lr 0.05, batch 64, ~78 passos locais/rodada)
ARCH = {"cnn": dict(lr=0.05, batch_size=64, epochs=10, img_size=64),
        "mobilenet_v2": dict(lr=0.01, batch_size=32, epochs=1, img_size=150)}
JVP_IMPL = {"impl": "fwdrev"}  # "fwdrev" (torch.func, padrão) ou "double" (double backward)


def jload(p):
    with open(p) as f:
        return json.load(f)


def jsave(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)


# ============================================================================ dados
def load_kather(root, cache, size=150):
    """lê as 8 pastas de classe uma vez e guarda um cache uint8 (N, 3, size, size)."""
    if cache and os.path.exists(cache):
        d = torch.load(cache)
        if d.get("root") == os.path.abspath(root) and d["X"].shape[-1] == size:
            return d
    from PIL import Image
    classes = sorted(c for c in os.listdir(root) if os.path.isdir(os.path.join(root, c)))
    X, Y, files = [], [], []
    t0 = time.perf_counter()
    for y, c in enumerate(classes):
        fs = sorted(f for f in os.listdir(os.path.join(root, c)) if f.lower().endswith(EXTS))
        for f in fs:
            im = Image.open(os.path.join(root, c, f)).convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BILINEAR)
            X.append(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1))
            Y.append(y)
            files.append(f"{c}/{f}")
    d = dict(X=torch.stack(X), Y=torch.tensor(Y, dtype=torch.long), classes=classes, files=files,
             root=os.path.abspath(root))
    print(f"[phase5] {len(Y)} imagens, {len(classes)} classes ({', '.join(classes)}) em {time.perf_counter() - t0:.0f}s")
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        torch.save(d, cache)
    return d


def cache_file(out, size):
    return os.path.join(out, f"data_cache_{size}.pt")


def channel_stats(X, chunk=500):
    """média e desvio por canal (em [0, 1]) de um tensor uint8 (N, 3, H, W)."""
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    n = 0
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].double().div_(255.0)
        s += x.sum((0, 2, 3))
        s2 += (x * x).sum((0, 2, 3))
        n += x.numel() // 3
    m = s / n
    return m.tolist(), (s2 / n - m * m).clamp_min(1e-12).sqrt().tolist()


def stratified_split(Y, frac_test, rng):
    tr, te = [], []
    for c in np.unique(Y):
        idx = np.flatnonzero(Y == c)
        rng.shuffle(idx)
        n_te = int(round(frac_test * len(idx)))
        te += idx[:n_te].tolist()
        tr += idx[n_te:].tolist()
    return sorted(tr), sorted(te)


def dirichlet_clients(Y_tr, n_clients, alpha, rng, min_size):
    """partição Dirichlet sobre os rótulos; refaz se algum cliente ficar com menos de min_size amostras;
    clientes renumerados por tamanho (0 = maior)."""
    classes = np.unique(Y_tr)
    for _ in range(1000):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx = np.flatnonzero(Y_tr == c)
            rng.shuffle(idx)
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(idx, cuts)):
                parts[i] += chunk.tolist()
        if min(len(p) for p in parts) >= min_size:
            parts = sorted(parts, key=len, reverse=True)
            return [sorted(p) for p in parts]
    raise RuntimeError("não consegui uma partição com o tamanho mínimo; reduza --min-client")


# ============================================================================ modelo
def build_model(n_classes, seed, pretrained=True, arch="mobilenet_v2", img_size=150):
    if arch == "cnn":
        torch.manual_seed(seed)
        return SmallCNN(3, img_size, n_classes).eval()  # a mesma rede do CIFAR-10 (sem BN e sem dropout)
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    torch.manual_seed(seed)
    m.classifier = nn.Sequential(nn.Identity(), nn.Linear(m.last_channel, n_classes))  # dropout desligado
    m.eval()  # BatchNorm congelado: usa as estatísticas do ImageNet em treino e em teste
    return m


_NORM = {}


def set_norm(mean, std):
    _NORM.clear()
    _NORM["cpu"] = (torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1),
                    torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))


set_norm(*IMAGENET)


def norm(xb):
    key = str(xb.device)
    if key not in _NORM:
        m, s = _NORM["cpu"]
        _NORM[key] = (m.to(xb.device), s.to(xb.device))
    m, s = _NORM[key]
    return (xb.float().div_(255.0) - m) / s


# ============================================================================ gradiente e H v de um batch
@contextlib.contextmanager
def fast_kernels():
    """desliga o modo determinístico só dentro do JVP (o double backward determinístico chega a 55x o treino na GPU);
    treino, oráculo e baselines seguem determinísticos."""
    prev = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    pd, pb = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=warn)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = pd, pb


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


def grad_hvps(model, xb, yb, V, impl=None):
    """gradiente g da loss do batch e H v para cada v de V (H = Hessiana da loss do batch), nos pesos atuais do modelo.
    impl="fwdrev": forward-over-reverse (jvp do gradiente, torch.func), vetorizado nas direções;
    impl="double": double backward (autograd)."""
    impl = impl or JVP_IMPL["impl"]
    params = list(model.parameters())
    with fast_kernels():
        x = norm(xb)
        if impl == "double":
            loss = F.cross_entropy(model(x), yb)
            g = torch.autograd.grad(loss, params, create_graph=True)
            gflat = _flat(g)
            hv = [_flat(torch.autograd.grad(gflat @ vj, params, retain_graph=j < len(V) - 1)).detach()
                  for j, vj in enumerate(V)]
            return gflat.detach(), hv
        from torch.func import functional_call, grad, jvp, vmap
        names = [n for n, _ in model.named_parameters()]
        base = tuple(p.detach() for p in params)

        def gfun(*ps):
            return grad(lambda q: F.cross_entropy(functional_call(model, dict(zip(names, q)), (x,)), yb))(ps)

        def split(v, lead=()):
            out, s = [], 0
            for p in base:
                out.append(v[..., s:s + p.numel()].reshape(*lead, *p.shape))
                s += p.numel()
            return tuple(out)

        if len(V) == 1:
            g, h = jvp(gfun, base, split(V[0]))
            return _flat(g).detach(), [_flat(h).detach()]
        T = torch.stack(V)
        g, h = vmap(lambda *t: jvp(gfun, base, t))(*split(T, (len(V),)))
        gflat = torch.cat([gi[0].reshape(-1) for gi in g]).detach()
        H = torch.cat([hi.reshape(len(V), -1) for hi in h], 1).detach()
        return gflat, list(H.unbind(0))


# ============================================================================ treino local com Adam e seu JVP exato
def local_adam(model, X, Y, w_in, sd, epochs, lr, bs, betas=(0.9, 0.999), eps=1e-8, dirs=None, frac=1.0, opt="adam",
               adam_jvp="frozen"):
    """roda o Adam local (estado zerado) a partir de w_in com a ordem de batches da semente sd.
    Se dirs for dado, devolve também J v para cada direção v (JVP exato do mapa local, recursão tangente do Adam):
        dg = H dw ; dm = b1 dm + (1-b1) dg ; dv = b2 dv + (1-b2) 2 g dg
        D = sqrt(v)/sqrt(bc2) + eps ; dD = dv / (2 sqrt(v) sqrt(bc2))
        dw <- dw - (lr/bc1) (dm / D - m dD / D^2)
    Treino e JVP usam exatamente as mesmas operações, então o treino aqui reproduz o treino do histórico.
    adam_jvp="frozen": o pré-condicionador D fica fixo na linearização (dw <- dw - (lr/bc1) dm / D). O JVP exato do Adam
    é correto mas explode nas coordenadas de gradiente quase nulo (o termo 1/sqrt(v)); com D fixo, o Adam é tratado como
    um SGD pré-condicionado, que é a leitura usual do método.
    opt="sgd": w <- w - lr g e dw <- dw - lr H dw (o mesmo JVP do CIFAR)."""
    b1, b2 = betas
    dev = next(model.parameters()).device
    params = list(model.parameters())
    w = w_in.to(dev).clone()
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    V = [d.to(dev).clone() for d in dirs] if dirs else []
    dM = [torch.zeros_like(w) for _ in V]
    dV = [torch.zeros_like(w) for _ in V]
    gen = torch.Generator().manual_seed(sd)
    cap = max(1, math.ceil(frac * local_steps(len(Y), epochs, bs)))
    step = 0
    for _ in range(epochs):
        for xb, yb in batches(X, Y, bs, True, gen):
            if step >= cap:
                break
            set_vec(model, w)
            if V:
                gd, hv = grad_hvps(model, xb, yb, V)
            else:
                loss = F.cross_entropy(model(norm(xb)), yb)
                g = torch.autograd.grad(loss, params)
                gd = torch.cat([x.reshape(-1) for x in g])
            step += 1
            if opt == "sgd":
                for j in range(len(V)):
                    V[j] = V[j] - lr * hv[j]
                w.add_(gd, alpha=-lr)
                continue
            bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
            m.mul_(b1).add_(gd, alpha=1 - b1)
            v.mul_(b2).addcmul_(gd, gd, value=1 - b2)
            sv = v.sqrt()
            D = sv / math.sqrt(bc2) + eps
            for j in range(len(V)):
                dM[j].mul_(b1).add_(hv[j], alpha=1 - b1)
                if adam_jvp == "exact":
                    dV[j].mul_(b2).addcmul_(gd, hv[j], value=2 * (1 - b2))
                    dD = torch.where(sv > 0, dV[j] / (2 * sv.clamp_min(1e-30)), torch.zeros_like(sv)) / math.sqrt(bc2)
                    V[j] = V[j] - (lr / bc1) * (dM[j] / D - m * dD / (D * D))
                else:
                    V[j] = V[j] - (lr / bc1) * dM[j] / D
            w.addcdiv_(m, D, value=-lr / bc1)
    return (w - w_in.to(dev)).cpu(), [x.cpu() for x in V], step


# ============================================================================ execução
class Run:
    def __init__(self, path, data, device, pretrained=True):
        self.path, self.name, self.dev = path, os.path.basename(path.rstrip("/")), torch.device(device)
        c = self.cfg = jload(os.path.join(path, "cfg.json"))
        self.R, self.E, self.lr, self.bs, self.N = c["rounds"], c["epochs"], c["lr"], c["batch_size"], c["num_clients"]
        self.seed = c["seed"]
        self.opt, self.adam_eps = c.get("optimizer", "adam"), c.get("adam_eps", 1e-8)
        self.arch = c.get("arch", "mobilenet_v2")
        set_norm(c.get("mean", IMAGENET[0]), c.get("std", IMAGENET[1]))
        sp = jload(os.path.join(path, "split.json"))
        X, Y = data["X"], data["Y"]
        if X.shape[-1] != c["img_size"]:
            raise SystemExit(f"cache com imagens {X.shape[-1]}px, mas a execução usa {c['img_size']}px")
        self.parts = sp["clients"]
        self.sizes = [len(p) for p in self.parts]
        self.clients = [(X[p].to(self.dev), Y[p].to(self.dev)) for p in self.parts]
        self.Xte, self.Yte = X[sp["test"]].to(self.dev), Y[sp["test"]].to(self.dev)
        self.C = len(data["classes"])
        self.model = build_model(self.C, self.seed, pretrained, self.arch, c["img_size"]).to(self.dev)
        self.d = sum(p.numel() for p in self.model.parameters())
        self.units = 0.0

    # ---------------------------------------------------------------- simulação
    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()

    def local_update(self, i, w, rnd, frac=1.0, dirs=None):
        X, Y = self.clients[i]
        delta, J, steps = local_adam(self.model, X, Y, w, order_seed(self.seed, rnd, i), self.E, self.lr, self.bs,
                                     eps=self.adam_eps, dirs=dirs, frac=frac, opt=self.opt)
        self.units += steps * (1 + 2 * (len(dirs) if dirs else 0))
        return delta, J

    def weights(self, P):
        n = torch.tensor([self.sizes[i] for i in P], dtype=torch.float64)
        return (n / n.sum()).float()

    def fedavg_round(self, w, P, rnd):
        p = self.weights(P)
        upd = torch.zeros_like(w)
        for j, i in enumerate(P):
            upd += p[j] * self.local_update(i, w, rnd)[0]
        return w + upd

    def rest(self, k):
        return [i for i in range(self.N) if i != k]

    # ---------------------------------------------------------------- avaliação
    @torch.no_grad()
    def per_sample(self, w, X, Y, bs=256):
        set_vec(self.model, w)
        L, Cc, G = [], [], []
        for s in range(0, len(Y), bs):
            lg = self.model(norm(X[s:s + bs]))
            L.append(F.cross_entropy(lg, Y[s:s + bs], reduction="none").cpu())
            Cc.append((lg.argmax(1) == Y[s:s + bs]).float().cpu())
            G.append(lg.float().cpu())
        return torch.cat(L), torch.cat(Cc), torch.cat(G)

    def evaluate(self, w, k):
        lt, ct, lg = self.per_sample(w, self.Xte, self.Yte)
        Xk, Yk = self.clients[k]
        lk, ck, _ = self.per_sample(w, Xk, Yk)
        return dict(test_loss=lt, test_correct=ct, logits=lg, k_loss=lk, k_correct=ck)


def auc(pos_scores, neg_scores):
    s = np.concatenate([pos_scores, neg_scores])
    r = np.empty(len(s))
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    n1, n0 = len(pos_scores), len(neg_scores)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mia_auc(loss_k, y_k, loss_te, y_te):
    """AUC do ataque por limiar de loss, estratificado por classe: membros = dados do cliente removido, não-membros =
    teste da mesma classe; média ponderada pelo número de membros de cada classe."""
    tot, acc = 0, 0.0
    for c in np.unique(y_k):
        a, b = loss_k[y_k == c], loss_te[y_te == c]
        if len(a) and len(b):
            acc += len(a) * auc(-a, -b)
            tot += len(a)
    return acc / tot if tot else float("nan")


# ============================================================================ treino federado (histórico)
def train_run(a, data, path):
    seed = secrets.randbelow(2 ** 31 - 2) + 1  # semente sorteada (não fixada no código) e gravada
    rng = np.random.default_rng(seed)
    Y = data["Y"].numpy()
    tr, te = stratified_split(Y, a.test_frac, rng)
    tr = np.array(tr)
    parts = dirichlet_clients(Y[tr], a.num_clients, a.alpha, rng, a.min_client)
    parts = [tr[p].tolist() for p in parts]
    os.makedirs(os.path.join(path, "rounds"), exist_ok=True)
    jsave(os.path.join(path, "split.json"), dict(train=tr.tolist(), test=te, clients=parts))
    mean, std = channel_stats(data["X"][tr]) if a.arch == "cnn" else IMAGENET
    steps = [local_steps(len(p), a.epochs, a.batch_size) for p in parts]
    cfg = dict(mode="train", dataset="kather2016", data_root=os.path.abspath(a.data), classes=data["classes"],
               num_clients=a.num_clients, alpha=a.alpha, rounds=a.rounds, epochs=a.epochs, lr=a.lr,
               batch_size=a.batch_size, optimizer=a.optimizer, adam_eps=a.adam_eps, arch=a.arch,
               model="smallcnn" if a.arch == "cnn" else "mobilenet_v2_imagenet",
               bn="none" if a.arch == "cnn" else "frozen", mean=list(mean), std=list(std),
               dropout=0.0, img_size=int(data["X"].shape[-1]), test_frac=a.test_frac, seed=seed,
               sizes=[len(p) for p in parts], local_steps=steps, ft_rounds=a.ft_rounds,
               pretrained=(not a.no_pretrained) and a.arch != "cnn")
    jsave(os.path.join(path, "cfg.json"), cfg)
    run = Run(path, data, a.device, pretrained=cfg["pretrained"])
    print(f"[phase5] {run.name}: {cfg['model']}, {run.d / 1e6:.2f}M parâmetros, clientes {cfg['sizes']}, "
          f"{np.mean(steps):.0f} passos locais por cliente por rodada (CIFAR-10: ~78)", flush=True)
    w = get_vec(run.model).cpu()
    torch.save(w, os.path.join(path, "w0.pt"))
    hist = {"u_norm": np.zeros(run.N)}
    mf = open(os.path.join(path, "metrics.jsonl"), "w")
    t0 = time.perf_counter()
    for t in range(run.R):
        P = list(range(run.N))
        deltas = torch.stack([run.local_update(i, w, t)[0] for i in P])
        p = run.weights(P)
        w_new = w + (p[:, None] * deltas).sum(0)
        torch.save(dict(t=t, participants=P, sizes=run.sizes, w_t=w.clone(), w_tp1=w_new.clone(), delta=deltas),
                   os.path.join(path, "rounds", f"round_{t:04d}.pt"))
        for k in P:  # injeção renormalizada, para escolher os clientes de calibração como no CIFAR
            rest = [i for i in P if i != k]
            pr = run.weights(rest)
            dbar = (pr[:, None] * deltas[rest]).sum(0)
            hist["u_norm"][k] += (run.sizes[k] / sum(run.sizes)) * (deltas[k] - dbar).norm().item()
        w = w_new
        lt, ct, _ = run.per_sample(w, run.Xte, run.Yte)
        m = dict(kind="train", t=t, test_acc=ct.mean().item(), test_loss=lt.mean().item(),
                 elapsed_s=time.perf_counter() - t0)
        mf.write(json.dumps(m) + "\n")
        mf.flush()
        print(f"[phase5] {run.name} rodada {t + 1}/{run.R}  acc teste {m['test_acc']:.3f}  ({m['elapsed_s']:.0f}s)",
              flush=True)
    mf.close()
    torch.save(w, os.path.join(path, "final.pt"))
    order = np.argsort(hist["u_norm"])
    calib = sorted({int(order[-1]), int(order[len(order) // 2]), int(order[0])})  # maior, mediana, menor ||u||
    with open(os.path.join(path, "targets.txt"), "w") as f:
        f.write(" ".join(str(k) for k in calib) + "\n")
    jsave(os.path.join(path, "done.json"), dict(test_acc=m["test_acc"], seconds=time.perf_counter() - t0,
                                                 u_norm=hist["u_norm"].tolist(), calib_clients=calib))


# ============================================================================ unlearning
class History:
    def __init__(self, run):
        self.run = run
        R = run.R
        self.W = torch.zeros(R + 1, run.d)
        self.delta = {}
        for t in range(R):
            rf = torch.load(os.path.join(run.path, "rounds", f"round_{t:04d}.pt"))
            self.W[t] = rf["w_t"]
            if t == R - 1:
                self.W[R] = rf["w_tp1"]
            for j, i in enumerate(rf["participants"]):
                self.delta[(t, i)] = rf["delta"][j].clone()
            del rf
        self.w0 = torch.load(os.path.join(run.path, "w0.pt"))
        self.wT = torch.load(os.path.join(run.path, "final.pt"))

    def injection(self, t, k):
        run = self.run
        P = list(range(run.N))
        rest = [i for i in P if i != k]
        pk = run.sizes[k] / sum(run.sizes)
        pr = run.weights(rest)
        dbar = torch.zeros(run.d)
        for j, i in enumerate(rest):
            dbar += pr[j] * self.delta[(t, i)]
        return pk * (self.delta[(t, k)] - dbar)


def exact_rounds(R, m):
    return {t for t in range(R) if (R - 1 - t) % m == 0}


def propagate(run, H, k, schedules):
    """transporte exato esparso: uma passada compartilhada para todos os esquemas m (mesma trajetória local)."""
    names = [f"sparse{m}" for m in schedules]
    ex = {f"sparse{m}": exact_rounds(run.R, m) for m in schedules}
    I = {n: torch.zeros(run.d) for n in names}
    S = torch.zeros(run.d)
    hist = {n: [] for n in names}
    hS = []
    calls = {n: 0 for n in names}
    for t in range(run.R):
        u = H.injection(t, k)
        act = [n for n in names if t in ex[n] and I[n].norm() > 0]
        if act:
            rest = run.rest(k)
            pr = run.weights(rest)
            outs = [torch.zeros(run.d) for _ in act]
            for j, i in enumerate(rest):
                _, J = run.local_update(i, H.W[t], t, dirs=[I[n] for n in act])
                for q in range(len(act)):
                    outs[q] += pr[j] * J[q]
            for n, v in zip(act, outs):
                I[n] = v
                calls[n] += 1
        for n in names:
            I[n] = I[n] + u
            hist[n].append(I[n].clone())
        S = S + u
        hS.append(S.clone())
        if (t + 1) % 10 == 0:
            print(f"[phase5]     JVP esparso: rodada {t + 1}/{run.R}", flush=True)
    return I, S, hist, hS, calls


def hvp_rest(run, w, v, k, max_batches):
    rest = run.rest(k)
    pr = run.weights(rest)
    out = torch.zeros(run.d)
    vd = v.to(run.dev)
    set_vec(run.model, w)
    for j, i in enumerate(rest):
        X, Y = run.clients[i]
        acc = torch.zeros(run.d, device=run.dev)
        nb = 0
        for s in range(0, len(Y), run.bs):
            if max_batches and nb >= max_batches:
                break
            acc += grad_hvps(run.model, X[s:s + run.bs], Y[s:s + run.bs], [vd])[1][0]
            nb += 1
        out += pr[j] * (acc / max(nb, 1)).cpu()
        run.units += 2 * nb
    return out


def geometry(I, S, wT, w0):
    nI, nS = I.norm().item(), S.norm().item()
    c = cosv(I, S)
    a = math.log(nI / nS) if nI > 0 and nS > 0 else float("nan")
    th = math.acos(max(-1.0, min(1.0, c))) if math.isfinite(c) else float("nan")
    return dict(P_k=nI / (wT - w0).norm().item(), rho=(I - S).norm().item() / nI if nI > 0 else float("nan"),
                log_amp=a, angle_rad=th, rho_star=math.sqrt(a * a + th * th) if math.isfinite(a + th) else float("nan"),
                I_norm=nI, S_norm=nS)


def timed(run, fn):
    u0 = run.units
    run._sync()
    t0 = time.perf_counter()
    out = fn()
    run._sync()
    return out, time.perf_counter() - t0, run.units - u0


def time_costs(run, H, k, reps=3):
    u0 = run.units
    rest = run.rest(k)
    v = torch.randn(run.d) * 1e-3
    run.fedavg_round(H.W[0], rest, 0)
    run.local_update(rest[0], H.W[0], 0, dirs=[v])
    tr, jv = [], []
    for q in range(reps):
        t = min(q + 1, run.R - 1)
        run._sync()
        t0 = time.perf_counter()
        run.fedavg_round(H.W[t], rest, t)
        run._sync()
        tr.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for i in rest:
            run.local_update(i, H.W[t], t, dirs=[v])
        run._sync()
        jv.append(time.perf_counter() - t0)
    run.units = u0
    return float(np.median(tr)), float(np.median(jv))


def federaser(run, H, k, dt, frac):
    w = H.w0.clone()
    for t in range(0, run.R, dt):
        P = run.rest(k)
        p = run.weights(P)
        upd = torch.zeros(run.d)
        for j, i in enumerate(P):
            cal = run.local_update(i, w, t, frac=frac)[0]
            nc = cal.norm().item()
            upd += p[j] * (H.delta[(t, i)].norm().item() * cal / nc if nc > 0 else cal)
        w = w + upd
    return w, len(range(0, run.R, dt))


def fedrecover(run, H, k, warm, period, final, mem, abn):
    w = H.w0.clone()
    buf = {i: [] for i in range(run.N)}
    n_exact = n_est = rounds = 0
    for t in range(run.R):
        P = run.rest(k)
        p = run.weights(P)
        exact_round = t < warm or t >= run.R - final or (t - warm) % period == 0
        upd = torch.zeros(run.d)
        s = w - H.W[t]
        ne0 = n_exact
        for j, i in enumerate(P):
            old = H.delta[(t, i)]
            new = None
            if not exact_round and buf[i]:
                est = old - lbfgs_mult(buf[i], s)
                ne = est.norm().item()
                if math.isfinite(ne) and ne <= abn * old.norm().item():
                    new = est
                    n_est += 1
            if new is None:
                new = run.local_update(i, w, t)[0]
                n_exact += 1
                if s.norm() > 0:
                    buf[i] = (buf[i] + [(s.clone(), old - new)])[-mem:]
            upd += p[j] * new
        rounds += int(n_exact > ne0)
        w = w + upd
    return w, dict(exact=n_exact, estimated=n_est, rounds=rounds)


def summarize(run, ev, ref_ev, w, ref_w, gap, k):
    yk = run.clients[k][1].cpu().numpy()
    yte = run.Yte.cpu().numpy()
    a = mia_auc(ev["k_loss"].numpy(), yk, ev["test_loss"].numpy(), yte)
    a_ref = mia_auc(ref_ev["k_loss"].numpy(), yk, ref_ev["test_loss"].numpy(), yte)
    return dict(eps=(w - ref_w).norm().item() / gap, test_acc=ev["test_correct"].mean().item(),
                acc_target=ev["k_correct"].mean().item(),
                d_acc_target=ev["k_correct"].mean().item() - ref_ev["k_correct"].mean().item(),
                mia_auc=a, mia_gap=a - a_ref, kl=kl(ref_ev["logits"], ev["logits"]))


def process(run, H, k, a, sec_round, sec_jvp):
    main = f"sparse{a.sparse_m}"
    R = run.R
    thr = dict(nu_green=a.rule_nu, P_green=math.inf, amp_green=math.inf, nu_red=math.inf, P_red=math.inf,
               amp_red=math.inf)
    out = dict(run=run.name, k=k, R=R, n_k=run.sizes[k], N=run.N, ft_rounds=a.ft_rounds, schedules=a.schedules,
               main=main, thresholds=thr, fallback="naive_ft", dataset="kather2016", model=run.cfg.get("model", run.arch),
               optimizer=run.opt, jvp_impl=JVP_IMPL["impl"])
    ru = float(sum(local_steps(run.sizes[i], run.E, run.bs) for i in run.rest(k)))
    retrain_sec, retrain_units = R * sec_round, R * ru
    out["cost_reference"] = dict(retrain_units=retrain_units, retrain_seconds=retrain_sec, round_seconds=sec_round,
                                 round_units=ru, jvp_round_seconds=sec_jvp)

    # 1) estimativas da influência
    t0 = time.perf_counter()
    I, S, hist, hS, calls = propagate(run, H, k, a.schedules)
    out["exact_shared_pass_seconds"] = time.perf_counter() - t0
    out["jvp_calls"] = calls
    est = {"naive": (S, hS)}
    cost = {"naive": (0.0, 0.0, 0)}
    for n in I:
        est[n] = (I[n], hist[n])
        cost[n] = (calls[n] * sec_jvp, calls[n] * 3.0 * ru, calls[n])

    # 2) oráculo (retrain exato), simulado rodada a rodada, com a rastreabilidade calculada no caminho
    t0 = time.perf_counter()
    v = H.w0.clone()
    tr = []
    for t in range(R + a.ft_rounds):
        v = run.fedavg_round(v, run.rest(k), t)
        if t < R:
            It = H.W[t + 1] - v
            nt = max(It.norm().item(), 1e-30)
            row = dict(t=t, I_true_norm=It.norm().item())
            for n, (_, h) in est.items():
                row[f"cos_{n}"] = cosv(h[t], It)
                row[f"err_{n}"] = (h[t] - It).norm().item() / nt
                row[f"norm_{n}"] = h[t].norm().item()
            tr.append(row)
        if t == R - 1:
            vT = v.clone()
    vL = v
    print(f"[phase5]   oráculo k={k} em {time.perf_counter() - t0:.0f}s", flush=True)
    out["trajectory"] = tr
    It_T = H.W[R] - vT
    gap = It_T.norm().item()

    # 3) índices (antes de remover) e decisão
    out["geometry"] = {n: geometry(Ie, S, H.wT, H.w0) for n, (Ie, _) in est.items()}
    out["indices_true"] = dict(P_true=gap / (H.wT - H.w0).norm().item(), rho_true=(It_T - S).norm().item() / gap,
                               log_amp_true=math.log(gap / S.norm().item()) if S.norm() > 0 else float("nan"),
                               angle_true=math.acos(max(-1.0, min(1.0, cosv(It_T, S)))))
    u0 = run.units
    run._sync()
    t0 = time.perf_counter()
    Im = est[main][0]
    HT = hvp_rest(run, H.wT, Im, k, a.hvp_batches)
    Hu = hvp_rest(run, H.wT - Im, Im, k, a.hvp_batches)
    run._sync()
    ind = dict(out["geometry"][main])
    ind.update(nu=(HT - Hu).norm().item() / HT.norm().item() if HT.norm() > 0 else float("nan"),
               probe_units=run.units - u0, probe_seconds=time.perf_counter() - t0)
    out["indices"] = ind
    strategy = decide(ind, thr)
    out["decision"] = strategy

    # 4) candidatos: nome -> (w, segundos, trabalho dos clientes, rodadas online)
    M = {"original": (H.wT, 0.0, 0.0, 0)}
    for n, (Ie, _) in est.items():
        M[n] = (H.wT - Ie,) + tuple(cost[n])
    starts = {"sparse_ft": M[main], "naive_ft": M["naive"], "ft_only": M["original"]}
    for name, (w0_, s0_, u0_, c0_) in starts.items():
        def ft(st=w0_):
            w = st.clone()
            for j in range(a.ft_rounds):
                w = run.fedavg_round(w, run.rest(k), R + j)
            return w
        w, s_, u_ = timed(run, ft)
        M[name] = (w, s_ + s0_, u_ + u0_, c0_ + a.ft_rounds)
    if not a.skip_baselines:
        (w, nr), s_, u_ = timed(run, lambda: federaser(run, H, k, a.fe_dt, a.fe_frac))
        M["federaser"] = (w, s_, u_, nr)
        (w, cnt), s_, u_ = timed(run, lambda: fedrecover(run, H, k, a.fr_warm, a.fr_period, a.fr_final, a.fr_mem,
                                                           a.fr_abn))
        M["fedrecover"] = (w, s_, u_, cnt["rounds"])
        out["fedrecover_counts"] = cnt

    # 5) avaliação contra o retrain (T) ou o retrain longo (T+R)
    ev_T, ev_L = run.evaluate(vT, k), run.evaluate(vL, k)
    res = {}
    for name, (w, s_, u_, c_) in M.items():
        longref = name.endswith("_ft") or name == "ft_only"
        ref_ev, ref_w = (ev_L, vL) if longref else (ev_T, vT)
        r = summarize(run, run.evaluate(w, k), ref_ev, w, ref_w, gap, k)
        r.update(reference="oracle_long" if longref else "oracle", seconds=s_, client_units=u_, comm_rounds=c_,
                 rel_seconds=s_ / retrain_sec, rel_client=u_ / retrain_units, rel_comm=c_ / R)
        res[name] = r
    yk, yte = run.clients[k][1].cpu().numpy(), run.Yte.cpu().numpy()
    for name, ev, f in (("oracle", ev_T, 1.0), ("oracle_long", ev_L, (R + a.ft_rounds) / R)):
        res[name] = dict(eps=0.0, test_acc=ev["test_correct"].mean().item(), acc_target=ev["k_correct"].mean().item(),
                         d_acc_target=0.0, mia_auc=mia_auc(ev["k_loss"].numpy(), yk, ev["test_loss"].numpy(), yte),
                         mia_gap=0.0, kl=0.0, reference=name, seconds=retrain_sec * f, client_units=retrain_units * f,
                         comm_rounds=R * f, rel_seconds=f, rel_client=f, rel_comm=f)
    pick = {"direct": main, "direct_ft": "sparse_ft", "fallback": "naive_ft"}[strategy]
    r = dict(res[pick])
    r.update(picked=pick, seconds=r["seconds"] + ind["probe_seconds"],
             client_units=r["client_units"] + ind["probe_units"], comm_rounds=r["comm_rounds"] + 1)
    r.update(rel_seconds=r["seconds"] / retrain_sec, rel_client=r["client_units"] / retrain_units,
             rel_comm=r["comm_rounds"] / R)
    res["rule"] = r
    out["methods"] = res
    return out


def unlearn(a, data, path):
    run = Run(path, data, a.device, pretrained=run_pretrained(path))
    cfg = run.cfg
    if a.targets == "all":
        targets = list(range(run.N))
    elif a.targets == "calib":
        targets = [int(x) for x in open(os.path.join(path, "targets.txt")).read().split()]
    else:
        targets = [int(x) for x in a.targets.split(",")]
    todo = [k for k in targets if a.overwrite or not os.path.exists(os.path.join(path, "unlearn", f"k{k}.json"))]
    if not todo:
        print(f"[phase5] {run.name}: nada a fazer")
        return
    H = History(run)
    ref = H.delta[(0, 0)]
    rep = run.local_update(0, H.W[0], 0)[0]
    rc = float((rep - ref).norm() / max(ref.norm().item(), 1e-30))
    print(f"[phase5] {run.name}: {run.cfg.get('model', run.arch)}, {run.d / 1e6:.2f}M parâmetros · acc teste do modelo federado "
          f"{jload(os.path.join(path, 'done.json'))['test_acc']:.3f} · replay da rodada 0: erro relativo {rc:.1e}"
          + ("  << ATENÇÃO: o treino simulado difere do histórico" if rc > 1e-3 else ""), flush=True)
    sec_round, sec_jvp = time_costs(run, H, todo[0])
    print(f"[phase5] {run.name}: rodada de treino {sec_round:.2f}s · rodada de JVP (1 direção) {sec_jvp:.2f}s")
    os.makedirs(os.path.join(path, "unlearn"), exist_ok=True)
    for k in todo:
        t0 = time.perf_counter()
        out = process(run, H, k, a, sec_round, sec_jvp)
        out["replay_check"] = rc
        out["cfg"] = dict(seed=cfg["seed"], sizes=run.sizes)
        jsave(os.path.join(path, "unlearn", f"k{k}.json"), out)
        m, trw, mn = out["methods"], out["trajectory"][-1], out["main"]
        print(f"[phase5] {run.name} k={k} (n={run.sizes[k]}) {time.perf_counter() - t0:.0f}s | cos(Î,I) "
              f"naive={trw['cos_naive']:.3f} {mn}={trw['cos_' + mn]:.3f} sparse1={trw.get('cos_sparse1', float('nan')):.3f}"
              f" | {mn}: {m[mn]['rel_seconds']:.2f}x retrain, gap acc D_k {abs(m[mn]['d_acc_target']):.3f}, "
              f"MIA {m[mn]['mia_gap']:+.3f} (original {m['original']['mia_gap']:+.3f})"
              + (f" | FedRecover gap acc {abs(m['fedrecover']['d_acc_target']):.3f}" if "fedrecover" in m else "")
              + f" | decisão {out['decision']}", flush=True)
    del run, H
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_pretrained(path):
    return jload(os.path.join(path, "cfg.json")).get("pretrained", True)


def load_cache(out, run_name, cache=None):
    """cache das imagens no tamanho usado pela execução (data_cache_<tamanho>.pt; aceita o antigo data_cache.pt)."""
    size = jload(os.path.join(out, run_name, "cfg.json"))["img_size"]
    for p in ([cache] if cache else [cache_file(out, size), os.path.join(out, "data_cache.pt")]):
        if p and os.path.exists(p):
            d = torch.load(p)
            if d["X"].shape[-1] == size:
                return d
    raise SystemExit(f"cache das imagens {size}px não encontrado em {out}; rode o train antes (ou passe --cache)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "unlearn"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", help="pasta com as 8 pastas de classe (necessária no train)")
    ap.add_argument("--cache", help="cache uint8 das imagens (padrão: <out>/data_cache_<tamanho>.pt)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--jvp", default="fwdrev", choices=["fwdrev", "double"], help="cálculo de H v (padrão: fwdrev)")
    # treino federado
    ap.add_argument("--runs", type=int, default=10, help="train: número de execuções")
    ap.add_argument("--arch", default="cnn", choices=list(ARCH), help="cnn = a SmallCNN do CIFAR-10 (padrão)")
    ap.add_argument("--num-clients", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--epochs", type=int, help="épocas locais (padrão: 10 na cnn, 1 na mobilenet_v2)")
    ap.add_argument("--lr", type=float, help="padrão: 0.05 na cnn, 0.01 na mobilenet_v2, 1e-4 com Adam")
    ap.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"], help="otimizador local (padrão: SGD)")
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--batch-size", type=int, help="padrão: 64 na cnn, 32 na mobilenet_v2")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--min-client", type=int, default=64, help="mínimo de imagens de treino por cliente")
    ap.add_argument("--img-size", type=int, help="padrão: 64 na cnn, 150 na mobilenet_v2")
    ap.add_argument("--no-pretrained", action="store_true", help="só para teste de código, sem baixar pesos")
    # unlearning
    ap.add_argument("--run-names", nargs="*", help="unlearn: execuções (padrão: todas com done.json)")
    ap.add_argument("--targets", default="all", help="unlearn: all | calib | lista separada por vírgula")
    ap.add_argument("--schedules", default="1,2,3,5,10")
    ap.add_argument("--sparse-m", type=int, default=3)
    ap.add_argument("--rule-nu", type=float, default=CIFAR_NU, help="limiar da regra (padrão: o calibrado no CIFAR)")
    ap.add_argument("--hvp-batches", type=int, default=10)
    ap.add_argument("--ft-rounds", type=int, default=10)
    ap.add_argument("--fe-dt", type=int, default=2)
    ap.add_argument("--fe-frac", type=float, default=0.5)
    ap.add_argument("--fr-warm", type=int, default=5)
    ap.add_argument("--fr-period", type=int, default=10)
    ap.add_argument("--fr-final", type=int, default=3)
    ap.add_argument("--fr-mem", type=int, default=5)
    ap.add_argument("--fr-abn", type=float, default=3.0)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.schedules = sorted({int(x) for x in a.schedules.split(",")} | {a.sparse_m})
    if a.optimizer == "adam" and a.lr is None:
        a.lr = 1e-4
    for key, val in ARCH[a.arch].items():
        if getattr(a, key) is None:
            setattr(a, key, val)
    JVP_IMPL["impl"] = a.jvp

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "train":
        if not a.data:
            raise SystemExit("--data é necessário no train")
        data = load_kather(a.data, a.cache or cache_file(a.out, a.img_size), a.img_size)
        for r in range(1, a.runs + 1):
            path = os.path.join(a.out, f"p{r:02d}")
            if os.path.exists(os.path.join(path, "done.json")):
                print(f"[phase5] {os.path.basename(path)}: já treinada")
                continue
            train_run(a, data, path)
    else:
        names = a.run_names or sorted(os.path.basename(os.path.dirname(p))
                                      for p in glob.glob(os.path.join(a.out, "p*", "done.json")))
        if not names:
            raise SystemExit(f"nenhuma execução treinada em {a.out}; rode o train antes")
        data = load_cache(a.out, names[0], a.cache)
        t_all = time.perf_counter()
        for n in names:
            unlearn(a, data, os.path.join(a.out, n))
        print(f"[phase5] fim em {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
