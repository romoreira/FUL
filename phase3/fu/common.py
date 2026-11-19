"""
common.py — partes compartilhadas por server.py, client.py e analyze.py.

Mapeamento para a teoria:
  w_t                       modelo global antes da rodada t
  Delta_i^t = w_out - w_in  update do cliente i
  u_k^t = p_k (Delta_k - mean_{-k} Delta)       injeção renormalizada
  J_i^t v = d(mapa local do cliente i)/dw · v   transporte (JVP exato do SGD local, modo "tangent")
  I_k(t+1) = J_{-k}^t I_k(t) + u_k^t            estado de influência (Duhamel)
  A = H_{-k} g_k - H_k g_{-k}                   colchete de Lie [X_k, X_{-k}]

A CNN não tem BatchNorm nem Dropout: assim w é todo o estado do modelo e o mapa
local w_in -> w_out é determinístico dada a ordem dos batches (necessário para o JVP).
"""
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRPC_MAX = 1_073_741_824  # 1 GB por mensagem

DATASETS = {
    "mnist": dict(ch=1, size=28, mean=(0.1307,), std=(0.3081,)),
    "fmnist": dict(ch=1, size=28, mean=(0.2860,), std=(0.3530,)),
    "cifar10": dict(ch=3, size=32, mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    # imagefolder: <root>/train/<classe>/*.png e <root>/test/<classe>/*.png
    "imagefolder": dict(ch=3, size=None, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
}


# ----------------------------------------------------------------------------- modelo
class SmallCNN(nn.Module):
    def __init__(self, ch: int, size: int, classes: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, 16, 5)
        self.c2 = nn.Conv2d(16, 32, 5)
        s = ((size - 4) // 2 - 4) // 2
        self.f1 = nn.Linear(32 * s * s, 128)
        self.f2 = nn.Linear(128, classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.f2(F.relu(self.f1(x.flatten(1))))


def build_model(dataset: str, img_size: int, classes: int) -> SmallCNN:
    info = DATASETS[dataset]
    size = info["size"] or img_size
    return SmallCNN(info["ch"], size, classes)


# ----------------------------------------------------------------------------- dados
def load_dataset(name: str, root: str, train: bool, img_size: int = 32):
    from torchvision import datasets, transforms as T

    info = DATASETS[name]
    norm = [T.ToTensor(), T.Normalize(info["mean"], info["std"])]
    if name == "mnist":
        return datasets.MNIST(root, train=train, download=False, transform=T.Compose(norm))
    if name == "fmnist":
        return datasets.FashionMNIST(root, train=train, download=False, transform=T.Compose(norm))
    if name == "cifar10":
        return datasets.CIFAR10(root, train=train, download=False, transform=T.Compose(norm))
    if name == "imagefolder":
        sub = os.path.join(root, "train" if train else "test")
        return datasets.ImageFolder(sub, transform=T.Compose([T.Resize((img_size, img_size))] + norm))
    raise ValueError(f"dataset desconhecido: {name}")


def num_classes(ds) -> int:
    return len(ds.classes) if hasattr(ds, "classes") else int(np.max(np.asarray(ds.targets))) + 1


def to_tensors(ds, idx, device):
    X = torch.stack([ds[i][0] for i in idx]).to(device)
    Y = torch.as_tensor(np.asarray(ds.targets)[np.asarray(idx, dtype=np.int64)], dtype=torch.long).to(device)
    return X, Y


def dirichlet_partition(labels, n_clients: int, alpha: float, min_size: int = 10):
    """alpha <= 0 -> IID. Sem seed: a partição é sorteada uma vez e salva em JSON."""
    labels = np.asarray(labels)
    rng = np.random.default_rng()
    if alpha <= 0:
        idx = rng.permutation(len(labels))
        return [sorted(p.tolist()) for p in np.array_split(idx, n_clients)]
    classes = np.unique(labels)
    while True:
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            prop = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(prop) * len(idx)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(idx, cuts)):
                parts[i].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [sorted(p) for p in parts]


def load_partition(path: str, wait: bool = False):
    while wait and not os.path.exists(path):
        print(f"[aguardando partição] {path}")
        time.sleep(2)
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- vetores
def get_vec(model) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_vec(model, vec: torch.Tensor):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[i:i + n].view_as(p).to(p.device, p.dtype))
            i += n


def param_shapes(model):
    return [tuple(p.shape) for p in model.parameters()]


def pack(vecs, shapes):
    """lista de vetores achatados -> lista de ndarrays (len(shapes) arrays por vetor)."""
    out = []
    sizes = [int(np.prod(s)) for s in shapes]
    for v in vecs:
        v = v.detach().to("cpu", torch.float32).numpy()
        i = 0
        for s, n in zip(shapes, sizes):
            out.append(v[i:i + n].reshape(s).copy())
            i += n
    return out


def unpack(arrays, shapes, device="cpu", dtype=torch.float32):
    L = len(shapes)
    assert len(arrays) % L == 0, "número de arrays incompatível com o modelo"
    vecs = []
    for j in range(len(arrays) // L):
        chunk = arrays[j * L:(j + 1) * L]
        vecs.append(torch.cat([torch.as_tensor(np.asarray(a), dtype=dtype).reshape(-1) for a in chunk]).to(device))
    return vecs


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = a.norm().item(), b.norm().item()
    return float((a @ b).item() / (na * nb)) if na > 0 and nb > 0 else float("nan")


# ----------------------------------------------------------------------------- operações
def batches(X, Y, bs, shuffle, gen=None):
    n = len(Y)
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        b = idx[s:s + bs].to(X.device)
        yield X[b], Y[b]


def local_steps(n: int, epochs: int, bs: int) -> int:
    return epochs * math.ceil(n / bs)


def local_train(model, X, Y, epochs, lr, bs, gen=None) -> int:
    """SGD puro (sem momentum, sem weight decay): o mapa local é w -> w - lr * soma dos gradientes."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    steps = 0
    for _ in range(epochs):
        for xb, yb in batches(X, Y, bs, True, gen):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
            steps += 1
    return steps


def grad_loss_acc(model, X, Y, bs, max_batches=0):
    """gradiente da loss média no dataset local (ou nos primeiros max_batches batches)."""
    params = list(model.parameters())
    acc = [torch.zeros_like(p) for p in params]
    loss_sum, correct, n = 0.0, 0, 0
    for b, (xb, yb) in enumerate(batches(X, Y, bs, False)):
        if max_batches and b >= max_batches:
            break
        out = model(xb)
        loss = F.cross_entropy(out, yb, reduction="sum")
        for a, g in zip(acc, torch.autograd.grad(loss, params)):
            a += g
        loss_sum += loss.item()
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
    return torch.cat([a.reshape(-1) for a in acc]) / n, loss_sum / n, correct / n


def hvp_multi(model, X, Y, dirs, bs, max_batches=0):
    """H(w) d_j para várias direções, H = Hessiana da loss média local."""
    if not dirs:
        return []
    params = list(model.parameters())
    res = [torch.zeros_like(dirs[0]) for _ in dirs]
    n = 0
    for b, (xb, yb) in enumerate(batches(X, Y, bs, False)):
        if max_batches and b >= max_batches:
            break
        loss = F.cross_entropy(model(xb), yb, reduction="sum")
        g = torch.cat([t.reshape(-1) for t in torch.autograd.grad(loss, params, create_graph=True)])
        for j, d in enumerate(dirs):
            hv = torch.autograd.grad(g @ d, params, retain_graph=(j < len(dirs) - 1))
            res[j] += torch.cat([t.reshape(-1) for t in hv]).detach()
        n += len(yb)
    return [r / n for r in res]


def jvp_tangent(model, X, Y, w, dirs, epochs, lr, bs, seed=0):
    """
    JVP exato do SGD local: percorre a trajetória local w_s e propaga o vetor tangente
    v <- (I - lr H_{B_s}(w_s)) v a cada passo, com a mesma ordem de batches para todas as direções.
    """
    set_vec(model, w)
    model.train()
    params = list(model.parameters())
    V = [d.clone() for d in dirs]
    live = [j for j, d in enumerate(V) if d.norm() > 0]
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for xb, yb in batches(X, Y, bs, True, gen):
            loss = F.cross_entropy(model(xb), yb)
            g = torch.autograd.grad(loss, params, create_graph=bool(live))
            if live:
                gflat = torch.cat([t.reshape(-1) for t in g])
                for q, j in enumerate(live):
                    hv = torch.autograd.grad(gflat @ V[j], params, retain_graph=(q < len(live) - 1))
                    V[j] = V[j] - lr * torch.cat([t.reshape(-1) for t in hv]).detach()
            with torch.no_grad():
                for p, gi in zip(params, g):
                    p -= lr * gi.detach()
    return V


def jvp_local_map(model, X, Y, w, dirs, epochs, lr, bs, mode, fd_rel=1e-6, seed=0, hvp_batches=0):
    """
    J_i(w) v, onde J_i = d w_out / d w_in do treino local do cliente i.
      mode="tangent": exato para o SGD local (padrão), custo ~ (1 + 2*direções) x treino local
      mode="fd"     : diferença central pelo treino local real, mesma ordem de batches (checagem do tangent)
      mode="hvp"    : linearização congelada J v ~ v - lr * passos * H(w) v; barata, só vale com lr*passos*||H|| << 1
    """
    if not dirs:
        return []
    if mode == "tangent":
        return jvp_tangent(model, X, Y, w, dirs, epochs, lr, bs, seed)
    if mode == "hvp":
        set_vec(model, w)
        steps = local_steps(len(Y), epochs, bs)
        H = hvp_multi(model, X, Y, dirs, bs, hvp_batches)
        return [d - lr * steps * h for d, h in zip(dirs, H)]
    if mode == "fd":
        # float64: o mapa local de redes ReLU/max-pool fica não-linear já em ~1e-3 ||w||, então o passo é ~1e-6
        md = copy.deepcopy(model).double()
        Xd, wd = X.double(), w.double()
        out = []
        wn = max(wd.norm().item(), 1.0)
        for d in dirs:
            dd = d.double()
            dn = dd.norm().item()
            if dn == 0:
                out.append(torch.zeros_like(d))
                continue
            eps = fd_rel * wn / dn
            ends = []
            for s in (+1.0, -1.0):
                set_vec(md, wd + s * eps * dd)
                local_train(md, Xd, Y, epochs, lr, bs, torch.Generator().manual_seed(seed))
                ends.append(get_vec(md))
            out.append(((ends[0] - ends[1]) / (2 * eps)).to(d.dtype))
        return out
    raise ValueError(mode)


@torch.no_grad()
def per_sample(model, X, Y, bs, return_logits=False):
    model.eval()
    losses, correct, logits = [], [], []
    for xb, yb in batches(X, Y, bs, False):
        out = model(xb)
        losses.append(F.cross_entropy(out, yb, reduction="none").cpu())
        correct.append((out.argmax(1) == yb).float().cpu())
        if return_logits:
            logits.append(out.cpu())
    r = (torch.cat(losses), torch.cat(correct))
    return r + (torch.cat(logits),) if return_logits else r


def parse_ids(s: str):
    if s == "all":
        return None
    if s in ("", "none"):
        return set()
    return {int(x) for x in s.split(",")}


def fmt_ids(ids):
    ids = sorted(ids)
    return ",".join(map(str, ids)) if ids else "none"
