"""
phase6.py — treino federado do PathMNIST com o protocolo do CIFAR-10, gravando o histórico no formato do server.py.

Depois do treino, o unlearning, as figuras e a comparação usam os MESMOS scripts do CIFAR-10, sem mudança:
  phase4.py (todos os métodos e baselines), phase4_figures.py (figuras e tabelas), compare_datasets.py (CIFAR x médico).

Base: PathMNIST (MedMNIST v2; Yang et al., Scientific Data 2023), histologia colorretal derivada do NCT-CRC-HE-100K,
28x28 RGB, 9 classes, divisão oficial 89.996 treino / 10.004 validação / 7.180 teste. Baixada do Zenodo na 1a vez.

Protocolo (igual ao CIFAR-10):
  - 50.000 imagens de treino sorteadas do treino oficial a cada execução (o tamanho do CIFAR-10); teste = teste oficial.
  - 10 clientes, Dirichlet alpha = 0.5 (partição nova a cada execução, mínimo de 10 imagens por cliente).
  - SmallCNN do common.py (conv 5x5 16 -> conv 5x5 32 -> fc 128 -> fc 9), sem BN e sem dropout.
  - SGD puro, batch 64, 1 época local (~78 passos por cliente por rodada, como no CIFAR-10), lr 0.01.
    O lr do CIFAR-10 (0.05) põe o PathMNIST no limite de estabilidade do SGD (lr * lambda_max > 2): o treino segue, mas
    a linearização explode (transporte em NaN no piloto). Com lr 0.01 o treino fica no regime estável, como o CIFAR-10.
    Ao fim de cada execução, o treino mede lr * lambda_max e o ganho do mapa local (done.json) e avisa se passar do limite.
  - FedAvg, T = 30 rodadas, todos os clientes em todas as rodadas.
  - Ordem dos batches fixada por (execução, rodada, cliente), com a mesma fórmula do client.py: o retrain é exato.
  - Por rodada e cliente, como o client.py: g_in, 2 sondas de Hutchinson (10 batches), treino local, g_out.
  Cada execução tem semente sorteada (gravada no cfg.json); o treino local é o common.local_train, o mesmo laço que o
  phase4.py reproduz no replay (erro esperado: 0).

Uso:
  python phase6.py train --data /mnt/d/DATASET_MEDMNIST --out /mnt/d/ful_runs_p6 [--runs 10]
Retomável: execuções com done.json são puladas.
"""
import argparse
import json
import os
import secrets
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # matmul determinístico na GPU (como no client.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import (build_model, ensure_medmnist, get_vec, grad_loss_acc, hvp_multi, jvp_tangent,  # noqa: E402
                    load_dataset, local_train, num_classes, param_shapes, per_sample, set_vec, to_tensors)

CALIB_CLIENTS = (2, 6, 7)  # os mesmos índices de calibração da regra no CIFAR-10


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def order_seed(s, rnd, cid):
    """a mesma fórmula do client.py e do phase4.py"""
    return (s * 1_000_003 + rnd * 10_007 + cid) % 2_147_483_647


def dirichlet(labels, n_clients, alpha, rng, min_size=10):
    """o mesmo sorteio do common.dirichlet_partition, com o gerador da execução (reprodutível pela semente)."""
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


def stability(model, clients, sizes, path, a, oseed, dev, iters=20, nb=4):
    """no maior cliente, nas rodadas 0, T/2 e T-1: lr * lambda_max da Hessiana (iteração de potência em nb batches;
    estável se < 2) e ganho ||J v|| / ||v|| do mapa local (JVP exato de uma época, v = Delta_i - média dos Delta)."""
    i = int(np.argmax(sizes))
    X, Y = clients[i]
    rows = []
    for t in sorted({0, a.rounds // 2, a.rounds - 1}):
        rf = torch.load(os.path.join(path, "rounds", f"round_{t:04d}.pt"))
        w = rf["w_t"].to(dev)
        v = (rf["delta"][i] - rf["delta"].mean(0)).to(dev)
        set_vec(model, w)
        q = v / v.norm()
        lam = 0.0
        for _ in range(iters):
            hq = hvp_multi(model, X, Y, [q], a.batch_size, nb)[0]
            lam = float(q @ hq)
            q = hq / hq.norm()
        J = jvp_tangent(model, X, Y, w, [v], a.epochs, a.lr, a.batch_size, seed=order_seed(oseed, t, i))[0]
        rows.append(dict(t=t, lam_max=lam, lr_lam=a.lr * lam, gain=(J.norm() / v.norm()).item()))
    return dict(client=i, rounds=rows, max_lr_lam=max(r["lr_lam"] for r in rows), max_gain=max(r["gain"] for r in rows))


def train_run(a, path, ds, te, test, dev):
    seed = secrets.randbelow(2 ** 31 - 2) + 1
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    labels = np.asarray(ds.targets)
    n_train = min(a.n_train, len(labels)) if a.n_train > 0 else len(labels)
    sub = np.sort(rng.choice(len(labels), n_train, replace=False))
    parts = [sub[p].tolist() for p in dirichlet(labels[sub], a.num_clients, a.alpha, rng)]
    os.makedirs(os.path.join(path, "rounds"), exist_ok=True)
    ppath = os.path.join(path, "partition.json")
    jdump(dict(dataset=a.dataset, num_clients=a.num_clients, alpha=a.alpha, img_size=28,
               sizes=[len(p) for p in parts], indices=parts, n_train=n_train, seed=seed), ppath)

    C = num_classes(te)
    model = build_model(a.dataset, 28, C).to(dev)
    shapes = param_shapes(model)
    d = sum(int(np.prod(s)) for s in shapes)
    w = get_vec(model).cpu()
    torch.save(w, os.path.join(path, "w0.pt"))
    oseed = int(rng.integers(1, 2 ** 31 - 1))
    N = a.num_clients
    participation = [list(range(N)) for _ in range(a.rounds)]
    jdump(participation, os.path.join(path, "participation.json"))
    sizes = [len(p) for p in parts]
    cfg = dict(mode="train", dataset=a.dataset, data_root=os.path.abspath(a.data), img_size=28, num_clients=N,
               rounds=a.rounds, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, alpha=a.alpha, fraction=1.0,
               partition=os.path.abspath(ppath), hv_probes=a.hv_probes, hv_batches=a.hv_batches, n_params=d,
               classes=C, shapes=shapes, sizes=sizes, fixed_order=True, order_seed=oseed, seed=seed, n_train=n_train,
               trainer="phase6.py (offline, o mesmo laço do client.py)")
    jdump(cfg, os.path.join(path, "cfg.json"))
    clients = [to_tensors(ds, idx, dev) for idx in parts]
    steps = [int(np.ceil(s / a.batch_size)) * a.epochs for s in sizes]
    print(f"[phase6] {os.path.basename(path)}: {n_train} imagens de treino, clientes {sizes}, {d / 1e3:.0f}k parâmetros,"
          f" {np.mean(steps):.0f} passos locais por cliente por rodada (CIFAR-10: ~78)", flush=True)

    gen_probe = torch.Generator().manual_seed(seed)
    mf = open(os.path.join(path, "metrics.jsonl"), "w")
    t0 = time.perf_counter()
    for t in range(a.rounds):
        P = participation[t]
        probes = [(torch.randint(0, 2, (d,), generator=gen_probe) * 2 - 1).float() for _ in range(a.hv_probes)]
        pr_dev = [p.to(dev) for p in probes]
        outs, gin, gout, Hr = [], [], [], []
        for i in P:
            X, Y = clients[i]
            set_vec(model, w.to(dev))
            g_in, _, _ = grad_loss_acc(model, X, Y, a.batch_size)
            hr = hvp_multi(model, X, Y, pr_dev, a.batch_size, a.hv_batches)
            gen = torch.Generator().manual_seed(order_seed(oseed, t, i))
            local_train(model, X, Y, a.epochs, a.lr, a.batch_size, gen)
            outs.append(get_vec(model).cpu())
            g_out, _, _ = grad_loss_acc(model, X, Y, a.batch_size)
            gin.append(g_in.cpu())
            gout.append(g_out.cpu())
            if hr:
                Hr.append(torch.stack([h.cpu() for h in hr]))
        n = torch.tensor([sizes[i] for i in P], dtype=torch.float64)
        p = (n / n.sum()).float()
        delta = torch.stack(outs) - w
        w_new = w + (p[:, None] * delta).sum(0)
        rec = dict(participants=list(P), n=n, p=p, w_t=w.clone(), w_tp1=w_new.clone(), delta=delta,
                   g_in=torch.stack(gin), g_out=torch.stack(gout), Hr=torch.stack(Hr) if Hr else None,
                   probes=torch.stack(probes) if probes else None, scale=1.0)
        torch.save(rec, os.path.join(path, "rounds", f"round_{t:04d}.pt"))
        w = w_new
        set_vec(model, w.to(dev))
        lt, ct = per_sample(model, test[0], test[1], 512)
        m = dict(kind="train", t=t, participants=list(P), test_loss=lt.mean().item(), test_acc=ct.mean().item(),
                 elapsed_s=round(time.perf_counter() - t0, 2))
        mf.write(json.dumps(m) + "\n")
        mf.flush()
        print(f"[phase6] {os.path.basename(path)} rodada {t + 1}/{a.rounds}  acc teste {m['test_acc']:.3f}  "
              f"({m['elapsed_s']:.0f}s)", flush=True)
    mf.close()
    torch.save(w, os.path.join(path, "final.pt"))
    sec = time.perf_counter() - t0
    st = stability(model, clients, sizes, path, a, oseed, dev)
    ok = st["max_lr_lam"] < 2 and st["max_gain"] < 10
    print(f"[phase6] {os.path.basename(path)} estabilidade (cliente {st['client']}): "
          + " | ".join(f"rodada {r['t']}: lr*lambda_max {r['lr_lam']:.2f}, ganho {r['gain']:.2f}" for r in st["rounds"])
          + ("  -> estável" if ok else "  << ATENÇÃO: regime instável (lr*lambda_max >= 2 ou ganho >= 10); "
             "o transporte linear pode explodir. Apague esta execução e treine com --lr menor."), flush=True)
    jdump(dict(test_acc=m["test_acc"], seconds=sec, stability=st), os.path.join(path, "done.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--data", default="/mnt/d/DATASET_MEDMNIST", help="pasta do pathmnist.npz (baixado se faltar)")
    ap.add_argument("--out", default="/mnt/d/ful_runs_p6")
    ap.add_argument("--dataset", default="pathmnist")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=50000, help="imagens de treino por execução (0 = todas)")
    ap.add_argument("--num-clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.01, help="0.01: regime estável (o 0.05 do CIFAR-10 é instável aqui)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hv-probes", type=int, default=2)
    ap.add_argument("--hv-batches", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = torch.device(a.device)
    ensure_medmnist(a.data, a.dataset)
    t0 = time.perf_counter()
    ds = load_dataset(a.dataset, a.data, True)
    te = load_dataset(a.dataset, a.data, False)
    test = to_tensors(te, list(range(len(te))), dev)
    print(f"[phase6] {a.dataset}: {len(ds)} treino oficial, {len(te)} teste, {num_classes(te)} classes, "
          f"média {np.round(ds.mean.view(-1).numpy(), 4).tolist()} desvio {np.round(ds.std.view(-1).numpy(), 4).tolist()}"
          f" ({time.perf_counter() - t0:.0f}s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    tf = os.path.join(a.out, "targets.txt")  # clientes de calibração da regra, como no CIFAR-10
    if not os.path.exists(tf):
        with open(tf, "w") as f:
            f.write(" ".join(str(k) for k in CALIB_CLIENTS if k < a.num_clients) + "\n")
    for r in range(1, a.runs + 1):
        path = os.path.join(a.out, f"p{r:02d}")
        if os.path.exists(os.path.join(path, "done.json")):
            print(f"[phase6] {os.path.basename(path)}: já treinada")
            continue
        train_run(a, path, ds, te, test, dev)
    print(f"[phase6] treino concluído em {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
