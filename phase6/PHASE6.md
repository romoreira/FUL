# Fase 6: PathMNIST com o protocolo do CIFAR-10

Esta fase repete, numa base médica, o mesmo método e a mesma avaliação feitos no CIFAR-10. O objetivo é mostrar que os achados se repetem: rastreabilidade da influência, custo abaixo do retrain, regra de decisão e vantagem sobre FedEraser e FedRecover.

O unlearning, as figuras e a comparação usam **os mesmos scripts do CIFAR, sem mudança**: `phase4.py`, `phase4_figures.py` e `compare_datasets.py`. Só o treino é novo: o `phase6.py` treina o PathMNIST offline, com o mesmo laço do `client.py`, e grava o histórico no formato do servidor Flower.

## A base

**PathMNIST** (MedMNIST v2; Yang et al., *Scientific Data*, 2023) é histologia colorretal do NCT-CRC-HE-100K:

- imagens RGB 28×28, 9 classes;
- divisão oficial com 89.996 imagens de treino, 10.004 de validação e 7.180 de teste.

É a base médica "da família do CIFAR" e aparece em trabalhos recentes de federated unlearning (Maverick, MICCAI 2025; Fed-FBD, 2026, que usa o CIFAR-10 como controle).

## Configuração

| Item | CIFAR-10 | PathMNIST |
|---|---|---|
| Treino | 50.000 imagens | 50.000 sorteadas do treino oficial a cada execução |
| Teste | 10.000 (oficial) | 7.180 (oficial) |
| Clientes | 10, Dirichlet α = 0,5 | igual, com partição nova a cada execução |
| Modelo | SmallCNN (conv 16, conv 32, fc 128) | a mesma SmallCNN, com entrada 28×28 |
| Treino local | SGD puro, lr 0,05, batch 64, 1 época | igual (~78 passos por cliente por rodada) |
| Protocolo | FedAvg, T = 30, fine-tuning R = 10 | igual |
| Ordem dos batches | fixa por (execução, rodada, cliente) | igual: o retrain é o contrafactual exato |
| Sondas por rodada | g_in, g_out, 2 sondas de Hutchinson | igual (alimentam o transporte só no servidor) |
| Métodos | Ours (m = 1, 2, 3, 5, 10), regra, + FT, só no servidor, ingênua, FedEraser, FedRecover, retrain | os mesmos |
| Calibração da regra | clientes 2, 6, 7 | clientes 2, 6, 7; e também o limiar do CIFAR sem recalibrar |

Cada execução sorteia sua semente e a grava no `cfg.json`.

## Como rodar

Copie o conteúdo do zip para uma pasta própria, por exemplo `~/VSCodeProject/FUL/phase6/fu`.

Na primeira vez, o `phase6.py` baixa o `pathmnist.npz` do Zenodo (cerca de 200 MB) para `/mnt/d/DATASET_MEDMNIST`. Se o download falhar, rode `pip install medmnist` e tente de novo, ou baixe o arquivo à mão de `https://zenodo.org/records/10519652/files/pathmnist.npz` para essa pasta.

**1. Piloto** (cerca de 20 minutos): uma execução e os 3 clientes de calibração.

```bash
cd ~/VSCodeProject/FUL/phase6/fu
RUNS=1 TARGETS=2,6,7 ./run_phase6.sh
```

O que conferir no log:

- **Treino:** a linha inicial mostra `~78 passos locais por cliente por rodada`, e a acurácia de teste sobe ao longo das 30 rodadas.
- **Replay:** `replay da rodada 0: erro relativo 0.0e+00`.
- **Remoções:** em cada linha `k=...`, o cos do `sparse3` acima do `naive`.

**2. Completo** (cerca de 7 horas; no CIFAR foram cerca de 4 minutos por remoção):

```bash
./run_phase6.sh
```

O script aproveita o que o piloto já fez e é retomável: se parar, basta rodar de novo.

## Saídas (tudo em `/mnt/d/ful_runs_p6`)

| Pasta | Conteúdo |
|---|---|
| `pNN/` | histórico do treino (cerca de 0,5 GB por execução), `cfg.json`, `partition.json` |
| `pNN/phase4/k*.json` | resultados de cada remoção, no mesmo formato do CIFAR |
| `figs/` | fig19 a fig31 e as tabelas, com a regra calibrada nos clientes 2, 6, 7 |
| `figs_cifar_threshold/` | as mesmas figuras, com o limiar do CIFAR (ν ≤ 0,623) sem recalibrar |
| `figs_compare/` | CIFAR-10 × PathMNIST: figM1 a figM6, `table_datasets`, `captions_datasets.md` |
| `logs/phase6.log` | log completo |

## O que mandar de volta

```bash
cd /mnt/d/ful_runs_p6 && tar czf /mnt/d/ful_runs_p6/phase6_resultados.tgz figs figs_cifar_threshold figs_compare logs p*/phase4/k*.json p*/cfg.json targets.txt
```
