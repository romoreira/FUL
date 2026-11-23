"""
diag_phase5.py — diagnóstico rápido de uma execução já treinada da Fase 5. Não grava nada.

  1. Velocidade de um passo: treino x JVP (forward-over-reverse, o padrão do phase5.py) x JVP por double backward.
  2. Estabilidade: maior autovalor da Hessiana (iteração de potência) comparado com 2/lr, e o ganho do mapa local
     ||J v|| / ||v|| em três rodadas, com o lr do treino e com lr 10x menor. Estável: lr*lambda_max < 2 e ganho ~1.

Uso:
  python diag_phase5.py --out /mnt/d/ful_runs_p5cnn --run p01
"""
import argparse
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import phase5 as P  # noqa: E402
from common import set_vec  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def step_times(run, w, X, Y, reps=5):
    model, dev = run.model, run.dev
    params = list(model.parameters())
    xb, yb = X[:run.bs], Y[:run.bs]
    V1 = [torch.randn(run.d, device=dev) * 1e-3]
    V5 = [torch.randn(run.d, device=dev) * 1e-3 for _ in range(5)]

    def train_step():
        set_vec(model, w)
        torch.autograd.grad(F.cross_entropy(model(P.norm(xb)), yb), params)

    tests = (("treino (gradiente)", train_step, 1),
             ("JVP forward-over-reverse", lambda: (set_vec(model, w), P.grad_hvps(model, xb, yb, V1, "fwdrev")), 1),
             ("JVP fwd-over-rev, 5 direções", lambda: (set_vec(model, w), P.grad_hvps(model, xb, yb, V5, "fwdrev")), 5),
             ("JVP double backward", lambda: (set_vec(model, w), P.grad_hvps(model, xb, yb, V1, "double")), 1))
    out = {}
    for label, fn, nd in tests:
        try:
            fn()
            sync(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            sync(dev)
            out[label] = ((time.perf_counter() - t0) / reps, nd)
        except Exception as e:  # noqa: BLE001
            out[label] = (f"indisponível ({type(e).__name__}: {str(e)[:80]})", nd)
    return out


def top_eig(run, w, X, Y, iters=20, nb=4):
    """maior autovalor da Hessiana da perda do cliente (média de nb batches), por iteração de potência."""
    set_vec(run.model, w)
    v = torch.randn(run.d, device=run.dev)
    v /= v.norm()
    lam = 0.0
    for _ in range(iters):
        hv = torch.zeros_like(v)
        n = 0
        for b in range(nb):
            xb, yb = X[b * run.bs:(b + 1) * run.bs], Y[b * run.bs:(b + 1) * run.bs]
            if len(yb):
                hv += P.grad_hvps(run.model, xb, yb, [v])[1][0]
                n += 1
        hv /= max(n, 1)
        lam = float(v @ hv)
        v = hv / hv.norm()
    return lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/d/ful_runs_p5cnn")
    ap.add_argument("--run", default="p01")
    ap.add_argument("--client", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    path = os.path.join(a.out, a.run)
    data = P.load_cache(a.out, a.run)
    run = P.Run(path, data, a.device, pretrained=P.run_pretrained(path))
    k = a.client
    X, Y = run.clients[k]
    acc = P.jload(os.path.join(path, "done.json"))["test_acc"] if os.path.exists(os.path.join(path, "done.json")) \
        else float("nan")
    print(f"[diag] {a.run}: {run.cfg.get('model', run.arch)}, {run.d / 1e6:.2f}M parâmetros, acc teste {acc:.3f}, "
          f"cliente {k} com {len(Y)} imagens, lr {run.lr}, batch {run.bs}, {run.E} épocas locais, "
          f"GPU: {torch.cuda.get_device_name(0) if run.dev.type == 'cuda' else 'cpu'}")

    w0 = torch.load(os.path.join(path, "rounds", "round_0000.pt"))["w_t"].to(run.dev)
    print(f"\n1) Velocidade de um passo (batch de {run.bs}):")
    st = step_times(run, w0, X, Y)
    base = st["treino (gradiente)"][0]
    for kk, (v, nd) in st.items():
        if isinstance(v, float):
            per = f"  ({v / base / nd:5.1f}x o treino por direção)" if nd > 1 else f"  ({v / base:5.1f}x o treino)"
            print(f"   {kk:30s} {v * 1000:8.1f} ms{per}")
        else:
            print(f"   {kk:30s} {v}")

    print("\n2) Estabilidade (cliente %d):" % k)
    print("   rodada |  lambda_max  lr*lambda_max (estável se < 2) | ganho ||Jv||/||v||: lr do treino   lr/10")
    for t in (0, run.R // 2, run.R - 1):
        rf = torch.load(os.path.join(path, "rounds", f"round_{t:04d}.pt"))
        wt = rf["w_t"]
        lam = top_eig(run, wt.to(run.dev), X, Y)
        u = rf["delta"][k] - rf["delta"].mean(0)  # direção parecida com a injeção do cliente
        gains = []
        for lr in (run.lr, run.lr / 10):
            _, J, _ = P.local_adam(run.model, X, Y, wt, P.order_seed(run.seed, t, k), run.E, lr, run.bs,
                                   dirs=[u], opt=run.opt)
            gains.append(J[0].norm().item() / u.norm().item())
        print(f"   {t:6d} | {lam:11.2f}  {run.lr * lam:10.2f}                     | "
              f"{gains[0]:14.3f}   {gains[1]:8.3f}")
    print("\n[diag] cole esta saída na conversa.")


if __name__ == "__main__":
    main()
