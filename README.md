# FedRIVER: Federated Removal of Influence via Explicit Recursion

Code for the paper **"FedRIVER: Removing Influence via Explicit Recursion for Client-Level Federated Unlearning"**
(R. Moreira, T. C. M. B. Carvalho, J. S. B. Martins, L. F. Rodrigues Moreira, F. de Oliveira Silva; submitted to
*Future Generation Computer Systems*).

Results, training history and paper figures: Zenodo, [doi:10.5281/zenodo.25535602](https://doi.org/10.5281/zenodo.25535602).

FedRIVER removes one client from a model trained with FedAvg. The server recovers, from the stored updates, what the
departing client added in each round, and carries that contribution forward to the end of training. Every *m* rounds
the remaining clients replay their local training and return a Jacobian-vector product (JVP), which tells the server how
later training rotated and rescaled the client's influence. The server subtracts the resulting estimate and, before
doing so, uses a curvature index to decide whether a few rounds of fine-tuning should follow.

## Repository layout

| Folder | Content | Used in the paper |
|---|---|---|
| `phase1/`, `phase2/` | early prototypes | no |
| `phase3/fu/` | federated training on CIFAR-10 with Flower (`server.py`, `client.py`, `run_pilot.sh`); stores the per-round history | CIFAR-10 runs |
| `phase4/fu/` | unlearning engine (`phase4.py`), FedEraser, FedRecover and baselines, figures (`phase4_figures.py`) | CIFAR-10 results |
| `phase5/` | discarded attempt (Kather 2016, MobileNetV2) | no |
| `phase6/` | PathMNIST training (`phase6.py`), the same engine (`phase4.py`), dataset comparison, **paper figures** (`make_paper_figures.sh`), statistics and added analyses (`review_analysis.py`) | PathMNIST results, all figures and tables |
| `zenodo/` | script that builds the Zenodo archives | |

`phase6/phase4.py` is `phase4/fu/phase4.py` plus one guard: FedRecover falls back to an exact client update when the
L-BFGS product is not finite (needed only when PathMNIST was trained with step size 0.05).

## Environment

```bash
conda create -n fedriver python=3.12
conda activate fedriver
pip install -r requirements.txt
```

Tested on Ubuntu 20.04.6 LTS, CUDA 13, NVIDIA RTX 4000 Ada (20 GB), Python 3.12.9.

## Reproducing the paper

There are three entry points, from the cheapest to the most expensive. Each one starts from the Zenodo archives.

| Zenodo file | Content |
|---|---|
| `fedriver_results_cifar10.tar.gz`, `fedriver_results_pathmnist.tar.gz` | per run: configuration, partition, initial and final weights, training metrics, per-removal results (`phase4/k*.json`) |
| `fedriver_history_cifar10.tar`, `fedriver_history_pathmnist.tar` | per run: global models and client updates of every round (`rounds/`) |
| `fedriver_paper_figures.tar.gz` | the figures and tables of the paper, as produced by step 1 |
| `FUL-v1.1.0.zip` | this repository at the tagged release |
| `SHA256SUMS.txt` | checksums |

### 1. Figures and tables from the per-removal results (minutes, CPU)

```bash
tar -xzf fedriver_results_cifar10.tar.gz   -C /data/ful_runs_p3
tar -xzf fedriver_results_pathmnist.tar.gz -C /data/ful_runs_p6
CIFAR=/data/ful_runs_p3 PATHM=/data/ful_runs_p6 DEST=/data/figures bash phase6/make_paper_figures.sh
```

This writes Figures 3 to 10 and Tables 3 to 5: Table 4 in `tables_cifar10/table_methods.*` and
`tables_pathmnist/table_methods.*`; Tables 3 and 5 in `review/tables/costs.*` and `review/tables/fidelity.*`.
`review/summary.md` lists every other number of the paper that is not in a table (confidence intervals, paired
differences, error decomposition, index AUCs, calibration splits). Figures 1 and 2 are diagrams. Checks: the script prints the calibrated threshold `nu <= 0.6232` from 30 calibration
removals, final alignments of 0.552 (FedRIVER, m = 3) and 0.338 (naive subtraction) on CIFAR-10, and correlations
r = 0.85, 0.63 and 0.72 for the pre-removal indices.

### 2. Unlearning from the stored training history (hours, GPU)

Also extract `fedriver_history_*.tar` into the same folders. Each run folder then has the global models and client
updates of every round, and the unlearning experiments can be repeated without retraining:

```bash
python phase4/fu/phase4.py --out /data/ful_runs_p3 --targets all   # CIFAR-10, 100 removals
python phase6/phase4.py    --out /data/ful_runs_p6 --targets all   # PathMNIST, 100 removals
```

Each removal is written to `pNN/phase4/k<client>.json`; the runs are resumable. Then run step 1.

### 3. Everything from scratch (days, GPU)

**CIFAR-10.** Ten federations of 10 clients (Dirichlet α = 0.5, 30 rounds, 1 local epoch, batch 64, step size 0.05),
all with the partition in `partition_cifar.json`:

```bash
cd phase3/fu
for r in 01 02 03 04 05 06 07 08 09 10; do
  OUT=/data/ful_runs_p3 RUN=/data/ful_runs_p3/p$r DATA=/data/cifar10 TARGETS="2 6 7" ./run_pilot.sh
done
cd ../../phase4/fu && OUT=/data/ful_runs_p3 ./run_phase4.sh
```

Only the first step of `run_pilot.sh` (federated training) is used by the paper; its later steps belong to the
development of Phase 3 and can be stopped once `pNN/done.json` exists.

**PathMNIST.** Ten federations with the same protocol and step size 0.01; the script downloads `pathmnist.npz`:

```bash
DATA=/data/medmnist OUT=/data/ful_runs_p6 CIFAR=/data/ful_runs_p3 bash phase6/run_phase6.sh
```

Training checks the stability condition η·λ_max < 2 and prints a warning when it is violated.

## Evaluation protocol

For every removal, the reference is an exact retrain without the client, from the same initialization and with the
original batch order of the remaining clients. Methods with fine-tuning are compared with a retrain of T + R rounds.
FedRIVER-Rule takes the reference of the branch it follows. Metrics: accuracy gap on the removed client's data,
membership-inference gap (loss threshold), failures (accuracy gap > 0.05), parameter distance and KL divergence to the
reference, time relative to retraining (single-process simulation), rounds with clients online and an analytic count of
the communication. Confidence intervals come from a bootstrap over federations (10,000 resamples) and failure counts
carry Clopper-Pearson intervals.

## Citation

See `CITATION.cff`. The paper reference will be added after review.

## License

Code: MIT (`LICENSE`). Results and figures on Zenodo: CC BY 4.0.
