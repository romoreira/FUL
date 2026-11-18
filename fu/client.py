"""
client.py — cliente Flower para os experimentos de learning / retrain / unlearning.

O cliente não sabe em que modo o servidor está: ele só executa operações.
  op=train     treino local + gradiente antes/depois (pares secantes) + Hv em sondas aleatórias
  op=probe     gradiente em w, JVPs do mapa local (transporte J_i v) e HVPs (colchete, curvatura)
  op=persample loss e acerto por amostra no dataset local, para vários modelos (MIA / acc em D_k)

Se o servidor listar participantes e este cliente não estiver na lista, ele responde "skipped".

Uso:
  python client.py --cid 0 --dataset mnist --data-root ~/data --partition runs/partition.json
"""
import argparse

import flwr as fl
import numpy as np
import torch

from common import (GRPC_MAX, build_model, get_vec, grad_loss_acc, hvp_multi, jvp_local_map, load_dataset,
                    load_partition, local_train, num_classes, pack, param_shapes, parse_ids, per_sample,
                    set_vec, to_tensors, unpack)


class HypothesisClient(fl.client.NumPyClient):
    def __init__(self, args):
        self.args = args
        self.cid = args.cid
        self.device = torch.device(args.device)
        self.X = None

    # carrega os dados só no primeiro pedido: o servidor cria a partição antes de abrir a porta
    def _ensure(self):
        if self.X is not None:
            return
        part = load_partition(self.args.partition, wait=True)
        assert part["dataset"] == self.args.dataset, "dataset do cliente difere do da partição"
        ds = load_dataset(self.args.dataset, self.args.data_root, train=True, img_size=part["img_size"])
        idx = part["indices"][self.cid]
        self.X, self.Y = to_tensors(ds, idx, self.device)
        self.model = build_model(self.args.dataset, part["img_size"], num_classes(ds)).to(self.device)
        self.shapes = param_shapes(self.model)
        print(f"[cliente {self.cid}] {len(self.Y)} amostras em {self.device}")

    def get_parameters(self, config):
        self._ensure()
        return pack([get_vec(self.model)], self.shapes)

    def fit(self, parameters, config):
        self._ensure()
        part = parse_ids(str(config.get("participants", "all")))
        if part is not None and self.cid not in part:
            return [], 0, {"cid": self.cid, "skipped": True}
        op = str(config["op"])
        bs, ep, lr = int(config["batch_size"]), int(config["epochs"]), float(config["lr"])
        n = len(self.Y)
        base = {"cid": self.cid, "skipped": False, "n": n}

        if op == "train":
            vecs = unpack(parameters, self.shapes, self.device)
            w_in, probes = vecs[0], vecs[1:]
            set_vec(self.model, w_in)
            g_in, loss_b, acc_b = grad_loss_acc(self.model, self.X, self.Y, bs)
            hr = hvp_multi(self.model, self.X, self.Y, probes, bs, int(config.get("hv_batches", 0)))
            steps = local_train(self.model, self.X, self.Y, ep, lr, bs)
            w_out = get_vec(self.model)
            g_out, loss_a, acc_a = grad_loss_acc(self.model, self.X, self.Y, bs)
            metrics = dict(base, steps=steps, loss_before=loss_b, loss_after=loss_a,
                           acc_before=acc_b, acc_after=acc_a)
            return pack([w_out, g_in, g_out] + hr, self.shapes), n, metrics

        if op == "probe":
            vecs = unpack(parameters, self.shapes, self.device)
            n_jvp = int(config["n_jvp"])
            w, jdirs, hdirs = vecs[0], vecs[1:1 + n_jvp], vecs[1 + n_jvp:]
            hvb = int(config.get("hvp_batches", 0))
            set_vec(self.model, w)
            g, loss, acc = grad_loss_acc(self.model, self.X, self.Y, bs)
            H = hvp_multi(self.model, self.X, self.Y, hdirs, bs, hvb)
            J = jvp_local_map(self.model, self.X, self.Y, w, jdirs, ep, lr, bs, str(config["jvp_mode"]),
                              float(config.get("fd_rel", 1e-6)), int(config.get("fd_seed", 0)), hvb)
            return pack([g] + J + H, self.shapes), n, dict(base, loss=loss, acc=acc)

        if op == "persample":
            vecs = unpack(parameters, self.shapes, self.device)
            out = []
            for v in vecs:
                set_vec(self.model, v)
                losses, correct = per_sample(self.model, self.X, self.Y, bs)
                out += [losses.numpy().astype(np.float32), correct.numpy().astype(np.float32)]
            return out, n, base

        raise ValueError(f"op desconhecida: {op}")

    def evaluate(self, parameters, config):
        self._ensure()
        set_vec(self.model, unpack(parameters, self.shapes, self.device)[0])
        _, loss, acc = grad_loss_acc(self.model, self.X, self.Y, 256)
        return float(loss), len(self.Y), {"cid": self.cid, "acc": acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cid", type=int, required=True)
    ap.add_argument("--dataset", required=True, choices=["mnist", "fmnist", "cifar10", "imagefolder"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--partition", required=True, help="JSON criado pelo server.py no modo train")
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # determinismo de kernels: necessário para o JVP por diferença finita (mesma ordem de batches)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    fl.client.start_client(server_address=args.server, client=HypothesisClient(args).to_client(),
                           grpc_max_message_length=GRPC_MAX)


if __name__ == "__main__":
    main()
