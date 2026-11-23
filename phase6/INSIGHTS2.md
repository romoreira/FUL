# INSIGHTS 2 — Influence Transport on Medical Images (PathMNIST) and Across Datasets

> **One sentence:** on colorectal histology, with the same model, optimizer and protocol as CIFAR-10, the transported influence again tracks the removed client about twice as well as naive subtraction, costs 0.85× a retrain with one third of the rounds online, and a decision threshold set on CIFAR-10 removes all 100 PathMNIST clients with **0% failures** — while the gap to the state of the art depends on how strongly the data are memorized.

---

## ⚡ At a glance

| | Result on PathMNIST | Same on CIFAR-10? | Evidence |
|---|---|---|---|
| 🔬 **Permeation is real and stronger** | The federation **rotates** a client's contribution by **76°** and shrinks it in **92%** of removals (ln A = −0.40); the naive sum misses the true influence by **164%** of its size | yes (70°, ln A = −0.13, 124%) | figM4 |
| 🎯 **We track the removed client** | Alignment **0.524** against **0.245** for naive subtraction (**2.1×**), better in **100 of 100** removals and for all 10 clients | yes (1.6×, 100 of 100) | fig19, fig25b, figM1 |
| 💰 **Below the cost of retraining** | **0.85×** the time of retraining, **10 of 30** rounds online — identical to CIFAR-10 | yes (0.85×, 10 of 30) | fig21, figM3 |
| 🧭 **The rule transfers across datasets** | The CIFAR-10 threshold (ν ≤ 0.62), applied **without recalibration**, gives **0% failures** on 100 removals | yes (1% held-out) | figM5, fig27 |
| 🏆 **Closest to retraining with fine-tuning** | Ours + FT: accuracy gap **0.004**, MIA gap **0.002**, the closest of all methods | yes (0.008, 0.004) | fig23, fig29 |
| ⚖️ **The state of the art catches up when memorization is low** | On PathMNIST every method that ends with training lands within **0.01** of retraining; FedRecover matches our quality at **0.43×** the cost | no: on CIFAR-10, FedRecover failed in 14% of held-out removals | fig22, fig24, figM2 |

---

## 1. What this phase asks

INSIGHTS 1 showed on CIFAR-10 that a client's contribution to a federated model is an **influence state** that the other clients keep reshaping (*knowledge permeation*), and that transporting it through the training dynamics removes the client far better than subtracting its updates. Sections 1–5 of INSIGHTS 1 define the problem, the method, the metrics and the baselines. This phase asks one question: **does the same behavior hold on a medical dataset, with nothing changed but the data?**

In one paragraph, for a reader starting here: several hospitals train one model together without sharing data (federated learning). When one of them must be erased, the reference is to **retrain without it**, which is exact and expensive. Our method estimates the removed client's footprint, $I(T) = w_T - v_T$, by summing its injections $u_t$, each one **transported** to the end of training by the Jacobian of the other clients' local training:

```math
I(t+1) = J_t \, I(t) + u_t , \qquad I(T) = \sum_t \Phi(T, t+1) \, u_t .
```

The clients compute $J_t v$ on their own data (a Jacobian–vector product); **Ours (m)** asks for it only every $m$ rounds.

---

## 2. Setup

| Item | CIFAR-10 (INSIGHTS 1) | PathMNIST (this phase) |
|---|---|---|
| Data | 50,000 training images, 10 classes, 32×32 | 50,000 images drawn from the official training split in every run, **9 tissue classes**, 28×28 RGB; official test split (7,180) |
| Source | natural images | colorectal histology (MedMNIST v2, derived from NCT-CRC-HE-100K) |
| Clients | 10, Dirichlet α = 0.5, one partition | 10, Dirichlet α = 0.5, **a new partition in every run** |
| Model | small CNN (2 conv + 2 dense) | **the same CNN** (81k parameters) |
| Local training | SGD, lr 0.05, batch 64, 1 epoch (~78 steps per round) | SGD, **lr 0.01**, batch 64, 1 epoch (~78 steps per round) |
| Protocol | FedAvg, T = 30, R = 10 fine-tuning rounds | same |
| Removals | 100 (10 runs × 10 clients) | 100 (10 runs × 10 clients) |
| Rule calibration | clients 2, 6, 7 (70 held-out removals) | clients 2, 6, 7 (70 held-out) **and** the CIFAR-10 threshold unchanged (100 out-of-sample) |
| Exact counterfactual | replay error 0.0 | replay error 0.0 |
| Final test accuracy (federated model) | 0.606 | **0.700 ± 0.031** |

**The learning rate is chosen by a stability measurement.** Linear transport needs the local SGD map to be stable: the step size times the largest curvature of the loss, $\eta\lambda_{\max}$, must stay below 2. Histology is a sharper problem than CIFAR-10. At η = 0.05 the training still progresses, but it runs at the edge of stability and the linearized transport diverges (it overflowed in a first attempt). At η = 0.01 the trainer measures, in every run and without any retraining:

| Measurement (largest client, 10 runs) | Round 0 | Round 15 | Round 29 |
|---|---|---|---|
| $\eta\lambda_{\max}$ | 0.04 ± 0.03 | 1.39 ± 0.28 | 1.44 ± 0.29 |
| Gain of the local map ‖Jv‖/‖v‖ | 2.43 ± 0.82 | **0.61 ± 0.09** | **0.62 ± 0.08** |

The curvature grows as training sharpens and settles below 2 in 29 of 30 checkpoints (run p05 reaches 2.16 at its last round, where its gain is 0.45 and its transport stays finite). After the first rounds, the local map **contracts** footprints instead of amplifying them, which matches the dissipative permeation measured in 6.1. This turns a failure mode into a diagnostic: **whether transport will work is visible from the training itself, before any unlearning request.**

---

## 3. Metrics and methods (same as INSIGHTS 1)

| Metric | What it measures | Target |
|---|---|---|
| **Alignment** cos(Î, I) | whether the estimate points like the true influence | 1 |
| **Relative error** ‖Î − I‖ / ‖I‖ | above 1, subtracting moves the model *away* from the retrain | 0 |
| **Accuracy gap on D_k** | absolute difference in accuracy on the removed client's data, against the retrained model | 0 |
| **MIA gap** | absolute difference in membership-inference AUC (members = removed data, non-members = test set) | 0 |
| **Time / retrain**, **rounds online** | wall-clock cost in the same process; rounds in which clients must be available | below 1; below 30 |
| **Failure** | a removal with accuracy gap above 0.05 | 0% |

**Methods.** Ours (m = 1, 2, 3, 5, 10), Ours + FT, Ours (rule), Ours server-only (ablation); FedRecover (Cao et al., IEEE S&P 2023) and FedEraser (Liu et al., IWQoS 2021); naive subtraction, Naive + FT, FT only, no unlearning; Retrain and Retrain (T+R). Methods with fine-tuning are compared with a retrain of the same length.

---

## 4. Insights, figure by figure

### 4.1 🎯 Tracking the removed client

**fig19 — The transported influence keeps its course; the naive sum loses it early.**
At round 30, alignment is **0.524** for Ours (m = 3), **0.495** with the exact transport at every round, **0.274** for the server-only model and **0.245** for naive subtraction. The relative error of Ours (m = 3) stays **at or below 0.86 in every round**, and it is below 1 at the end of **all 100** removals. Naive subtraction exceeds an error of 1 from **round 5** (round 7 on CIFAR-10) and ends at **1.64**, so subtracting it moves the model away from the retrain in every removal. The exact transport at every round crosses 1 at round 25 and ends at 1.13; the sparse schedule overtakes it from round 24 on.

**fig25b — For every client.**
Ours beats naive subtraction for **all 10 clients**, with alignment between **0.482 and 0.568** against **0.211 and 0.281**, and in **100 of 100** individual removals.

**fig30 — The information that matters lives on the clients, again.**
Modeling the transport from the server's stored history alone gives alignment between **0.157 and 0.274** across all secant windows, the level of naive subtraction (0.245). One exact JVP every three rounds lifts it to **0.524**. The same conclusion as on CIFAR-10 (0.236–0.343 against 0.552): the reshaping is driven by local curvature, which the global trajectory never records.

### 4.2 💰 Cost

**fig20 and table_schedules — The same cost–quality law.**

| Schedule | Time / retrain | Rounds with JVP | Alignment | Accuracy gap on D_k |
|---|---|---|---|---|
| m = 1 | 2.47 | 29 | 0.495 | 0.068 |
| m = 2 | 1.28 | 15 | **0.557** | **0.014** |
| **m = 3** | **0.85** | **10** | 0.524 | **0.014** |
| m = 5 | 0.51 | 6 | 0.486 | 0.016 |
| m = 10 | 0.26 | 3 | 0.446 | 0.022 |

Costs match CIFAR-10 within **0.4%** at every m, because a JVP round costs the same multiple of a training round on both datasets: **2.55×** here (2.79 s against 1.09 s) and 2.56× on CIFAR-10. On PathMNIST the quality degrades even more slowly as m grows: at a quarter of the retraining time (m = 10), alignment is **1.8×** naive subtraction and the accuracy gap is **0.022** (0.063 on CIFAR-10). Against the transport at every round, m = 3 is **2.9× cheaper** and **5.0× closer** to the retrain on the removed data.

**fig21 — Cost on three axes.**
Ours (m = 3) takes **0.85×** the retraining time, 1.0× the client computation and **0.33×** the rounds online (10 of 30). Ours (rule) takes 0.91× the time and 12.3 rounds. FedRecover takes **0.43×** the time, 0.41× the client computation and **14.5** rounds online; FedEraser takes 0.26× and 15 rounds; Naive + FT takes 0.33× and 10 rounds.

### 4.3 🏆 Unlearning quality

**fig22 — Without fine-tuning: transport closes the gap; FedRecover closes it further here.**

| Method | Accuracy gap on D_k | MIA gap | Test accuracy |
|---|---|---|---|
| FedRecover | **0.009** | **0.003** | 0.693 |
| **Ours (m = 3)** | 0.014 | 0.008 | 0.687 |
| No unlearning | 0.055 | 0.025 | 0.700 |
| Ours (m = 1) | 0.068 | 0.026 | 0.648 |
| FedEraser | 0.104 | 0.026 | 0.584 |
| Naive subtraction | 0.502 | 0.129 | 0.312 |
| Retrain | 0 | 0 | 0.691 |

A single transported subtraction, with no extra training, removes **75%** of the original gap (0.055 → 0.014) and keeps test accuracy within **0.4 point** of the retrain, while naive subtraction collapses the model (−38 points) and FedEraser loses 11 points. On this dataset FedRecover's single pass, which replays the training with exact client updates in 41% of its client-rounds, lands closer: removal by removal, Ours (m = 3) is closer in **32%** of cases on accuracy and **47%** on membership inference.

**fig23 — Remove first, then fine-tune: the closest model to retraining.**
After 10 rounds of fine-tuning, Ours + FT reaches an accuracy gap of **0.004**, against **0.006** for Naive + FT and **0.010** for fine-tuning alone; MIA gaps are **0.002**, 0.003 and 0.004. Test accuracy is **0.714**, equal to the retrain of the same length (0.714). Ours + FT is closer than FedRecover in **63%** of removals on accuracy and **66%** on membership inference, and closer than Naive + FT in 59% and 57%.

**fig24 — The Pareto view.**
On PathMNIST the low-error region is crowded: Ours (rule) at 0.006 for 0.91×, Naive + FT at 0.006 for 0.33×, FedRecover at 0.009 for 0.43×, and Ours + FT alone at the lowest error (0.004) for 1.19×. FedEraser sits at 0.104 and naive subtraction at 0.502. The frontier is set by ours at the low-error end and by Naive + FT at the low-cost end.

**fig29 and table_methods — The summary.**
Across the 100 removals, **Ours + FT is the closest model to retraining on accuracy (0.004), membership inference (0.002) and KL divergence (0.003)**. The rule, FedRecover and Naive + FT form a group within 0.01 of retraining, separated by cost (0.91×, 0.43× and 0.33×). Every method that does not end with training without the client — FedEraser, naive subtraction, the server-only model — fails.

### 4.4 🧭 Knowing before removing

**fig25a — Intensity varies by a factor of 28 across removals.**
The true permeation intensity ranges from **0.021** to **0.583** across removals. Averaged per client index it ranges from 0.090 to 0.243; the profile is flatter than on CIFAR-10 because the partition is redrawn in every run, so a client index does not keep the same data across runs.

**fig26 — The indices see it before retraining.**
The estimated intensity follows the true one (**r = 0.93**; 0.97 on CIFAR-10), and the estimated permeation follows the true one (**r = 0.73**; 0.85), with a consistent upward bias. Before removal, ν and P̂_k correlate with the eventual accuracy gap of the direct removal (**r = 0.51** on log ν and **0.55**). Calibrated on clients 2, 6, 7, the rule picks the intensity index (P̂_k ≤ 0.184).

**fig25c and fig27 — The rule on held-out removals.**
The calibrated rule removes **87** of 100 removals directly and sends 13 to fine-tuning, at most 3 per client. On the **70 held-out removals**:

| Method | Accuracy gap on D_k | MIA gap | Time / retrain | Failures |
|---|---|---|---|---|
| **Ours (rule)** | 0.006 | 0.003 | 0.91 | **0%** |
| Ours (m = 3), always direct | 0.010 | 0.006 | 0.85 | 3% |
| Ours + FT, always | **0.004** | **0.002** | 1.19 | 0% |
| Naive + FT | 0.006 | 0.003 | 0.34 | 1% |
| FedRecover | 0.007 | 0.003 | 0.43 | 0% |

The rule matches the reliability of always fine-tuning (0% failures) while **89%** of the held-out removals (62 of 70) need no fine-tuning.

**figs_cifar_threshold/fig27 — The CIFAR-10 threshold works on histology.**
Applying the CIFAR-10 threshold (ν ≤ 0.623) with no recalibration makes all **100** removals out-of-sample: accuracy gap **0.005**, MIA gap **0.003**, **0% failures**, 0.95× the retraining time, with 74% of removals done directly. A threshold learned on natural images carries over to tissue images.

**fig28 — A robust threshold.**
With the calibrated threshold, any factor from ×0.25 to ×1 keeps **0% failures**, while the share of direct removals grows from 25% to 87% and the cost drops from 1.12× to 0.91×; ×1.5 and above trade reliability for speed (5–6% failures). The CIFAR-10 threshold is even more tolerant on this dataset: **0% failures from ×0.25 to ×1.5**, 1% at ×2.

### 4.5 🧩 Why the sparse schedule works

**fig31 — Direction from the clients, conservative size from the schedule.**
The exact transport at every round estimates the rotation almost perfectly (bias **−1.5°**; −1.3° on CIFAR-10) but over-estimates the amplification (bias **+0.09** in ln A, with a tail up to +1.20). The sparse schedule under-rotates (−17.4°) and **under-scales in every one of the 100 removals** (ln A bias −0.55, never above −0.13). It never over-subtracts, which is why its relative error stays below 1 in every round. The same mechanism as on CIFAR-10 (+0.11 against −0.46).

---

## 5. Across datasets

**figM1 — Tracking replicates, with a larger margin.** Ours (m = 3) reaches **0.552** on CIFAR-10 and **0.524** on PathMNIST; naive subtraction drops from 0.338 to **0.245**. The more the federation reshapes a contribution, the more transport matters: the advantage over naive subtraction grows from **+63%** to **+114%**.

**figM4 — Permeation has the same geometry and is stronger on histology.** Rotation is **70.2° ± 2.8°** on CIFAR-10 and **75.8° ± 4.8°** on PathMNIST; amplification ln A is −0.13 ± 0.11 and **−0.40 ± 0.27**; the permeation index ρ is 1.24 and **1.64**. On both datasets the federation mostly *turns* and *dissipates* a client's contribution (ln A < 0 in 87% and 92% of removals); on tissue images it does both more strongly.

**figM3 — Same cost on both datasets.** Ours (m = 3) costs **0.85×** retraining and **0.33×** the rounds online on both. FedRecover costs 0.51× and 0.43× in time, with **0.64×** and **0.48×** the rounds online.

**figM6 — The schedule moves cost and quality the same way.** On both datasets alignment peaks at m = 2 (0.584 and 0.557) and the time cost is identical at every m; on PathMNIST the accuracy gap stays below 0.025 for every m ≥ 2, even at a quarter of the retraining time.

**figM2, figM5 and table_datasets — Quality depends on how much a client is memorized.**

| Removals failing (gap > 0.05) | CIFAR-10 | PathMNIST |
|---|---|---|
| No unlearning | 84% | 40% |
| Ours (m = 3) | 12% | 6% |
| **Ours (rule, CIFAR-10 threshold)** | **1%** | **0%** |
| Ours + FT | 1% | 0% |
| FedRecover | 13% | 2% |
| Naive + FT | 6% | 1% |
| FedEraser | 93% | 86% |

The original model's gap measures how strongly a client is imprinted: **0.088** on CIFAR-10 against **0.055** on PathMNIST (MIA 0.051 against 0.025). Histology tiles of the same tissue look alike across hospitals, so the remaining clients already cover much of what the removed one taught. Where memorization is strong (CIFAR-10), transport separates clearly from FedRecover: the rule is closer in **79%** of held-out removals (accuracy 0.013 against 0.029). Where it is weaker (PathMNIST), every method that ends with training converges to within 0.01 of retraining, and the differences between them are smaller than their spread across removals. Among strategies at or below the cost of one retraining, our rule is the only one with **≤ 1% failures on both datasets**, with a single threshold.

---

## 6. What carries over, and what changes

| Finding | CIFAR-10 | PathMNIST | Carries over |
|---|---|---|---|
| Rotation of the influence | 70° | 76° | ✅ stronger |
| Alignment, Ours (m = 3) vs naive | 0.552 vs 0.338 | 0.524 vs 0.245 | ✅ larger margin |
| Removals where ours beats naive | 100% | 100% | ✅ |
| Relative error of Ours (m = 3) below 1 | every round | every round | ✅ |
| Time / retrain, Ours (m = 3) | 0.85× | 0.85× | ✅ identical |
| Rounds online | 10 of 30 | 10 of 30 | ✅ identical |
| Server-only ≈ naive | 0.343 vs 0.338 | 0.274 vs 0.245 | ✅ |
| Rule failures, one threshold | 1% (held-out) | 0% (all out-of-sample) | ✅ |
| Ours + FT closest to retraining | 0.008 | 0.004 | ✅ |
| Sparse schedule conservative in size | ln A bias −0.46 | −0.55 | ✅ |
| Single-shot vs FedRecover | **ours closer** (0.026 vs 0.029) | **FedRecover closer** (0.009 vs 0.014) | ↔ depends on memorization |
| Rule vs FedRecover, held-out | **ours closer** in 79% | ours closer in 39% (tie in mean: 0.006 vs 0.007) | ↔ depends on memorization |
| Learning rate | 0.05 | 0.01 (stability) | ⚙️ set by $\eta\lambda_{\max} < 2$ |

---

## 7. Contributions, across two datasets

1. **Knowledge permeation is a measurable, dataset-independent phenomenon.** On natural and on tissue images, the federation rotates a client's contribution by **70–76°** and mostly dissipates it; the naive sum misses the true influence by **124–164%** of its size. Transport is most of the picture, not a correction.
2. **Sparse exact transport tracks the removed client on both datasets.** Alignment is **1.6–2.1×** that of naive subtraction in **100% of 200 removals**, at **0.85×** the time of retraining with **one third of the rounds online**, with the same cost–quality law at every schedule m.
3. **A pre-removal rule that transfers.** A single threshold calibrated on three CIFAR-10 clients gives **1% failures** on CIFAR-10 held-out removals and **0% failures** on all 100 PathMNIST removals without recalibration.
4. **The closest model to retraining.** Removing the transported influence and then fine-tuning gives the smallest accuracy gap (**0.008** and **0.004**) and MIA gap (**0.004** and **0.002**) of all methods on both datasets.
5. **A clear map of when transport pays off.** Against FedRecover, transport is clearly better where clients are strongly memorized (CIFAR-10: closer in 79% of held-out removals, 1% against 14% failures) and on par where they are weakly memorized (PathMNIST held-out: 0% failures for both, FedRecover at about half the cost). The stability of the local map, $\eta\lambda_{\max} < 2$, is measured during training and tells in advance whether linear transport applies.
6. **An exact evaluation protocol on both datasets.** Replaying the batch order makes the retrained reference exact (replay error 0.0 in all 200 removals).

---

## 8. Map of figures and tables

| File | Section | Message |
|---|---|---|
| `figs/fig19_traceability` | 4.1 | ours tracks the influence; error below 1 in every round; naive above 1 from round 5 |
| `figs/fig25b_alignment_by_client` | 4.1 | better than naive for every client |
| `figs/fig30_server_ablation` | 4.1 | the key information lives in the clients' local curvature |
| `figs/fig20_cost_quality_tradeoff` | 4.2 | the same cost–quality law as on CIFAR-10 |
| `figs/fig21_cost` | 4.2 | 0.85× the time, one third of the rounds online |
| `figs/fig22_single_shot` | 4.3 | transport removes 75% of the gap in one pass; FedRecover closer here |
| `figs/fig23_finetune` | 4.3 | remove first, then fine-tune: the closest of all |
| `figs/fig24_pareto` | 4.3 | a crowded low-error region; ours sets the low-error end |
| `figs/fig29_headline` | 4.3 | summary of all methods |
| `figs/fig25a_permeation_by_client` | 4.4 | intensity varies 28-fold across removals |
| `figs/fig26_index_validation` | 4.4 | indices predict intensity and difficulty before retraining |
| `figs/fig25c_decision_by_client` | 4.4 | 87 direct removals, 13 with fine-tuning |
| `figs/fig27_decision_rule` | 4.4 | 0% failures on held-out removals |
| `figs_cifar_threshold/fig27_decision_rule` | 4.4 | the CIFAR-10 threshold gives 0% failures on PathMNIST |
| `figs/fig28_threshold_sensitivity` | 4.4 | robust threshold |
| `figs/fig31_amplification` | 4.5 | right direction, conservative size |
| `figs_compare/figM1_alignment` | 5 | tracking replicates with a larger margin |
| `figs_compare/figM2_unlearning_quality` | 5 | quality per method on both datasets |
| `figs_compare/figM3_cost` | 5 | identical cost on both datasets |
| `figs_compare/figM4_permeation` | 5 | same geometry, stronger on histology |
| `figs_compare/figM5_failures` | 5 | one threshold, ≤ 1% failures on both |
| `figs_compare/figM6_schedule_tradeoff` | 5 | the schedule behaves the same way |
| `figs/table_methods` | 4.3 | every method, every metric |
| `figs/table_schedules` | 4.2 | the schedule m |
| `figs/table_clients` | 4.4 | every client as target |
| `figs/table_rule` | 4.4 | the rule against fixed strategies and FedRecover |
| `figs_compare/table_datasets` | 5 | the same method on two datasets |
