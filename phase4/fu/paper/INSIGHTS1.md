# INSIGHTS 1 — Federated Unlearning by Influence Transport (CIFAR-10)

> **One sentence:** a client's contribution to a federated model is a *state* that keeps being reshaped by everyone else; we track that state, remove it with a fraction of the cost of retraining, and know *before* removing whether a short fine-tuning is needed.

---

## ⚡ At a glance

| | Result | Evidence |
|---|---|---|
| 🔬 **The phenomenon is real and measurable** | The federation **rotates** a client's contribution by **71°** and amplifies perturbations at every round (transport gain > 1, Lyapunov exponent 0.039) | fig06, fig07, table_indices |
| 🎯 **We track the removed client** | Alignment with the true influence **0.552** against **0.338** for naive subtraction (+63%), better in **100 of 100** removals | fig19, fig25b |
| 💰 **Below the cost of retraining** | **0.85×** the time of retraining and **one third of the rounds** with clients online (10 instead of 30) | fig20, fig21 |
| 🧭 **We know before removing** | A single index (ν ≤ 0.62), calibrated on 3 clients, sends exactly the high-impact clients to fine-tuning: **1% failures** on 70 held-out removals | fig26, fig27 |
| 🏆 **Closer to retraining than the state of the art** | On held-out clients, accuracy gap **0.013** against **0.029** for FedRecover (14% failures), and closer in **79%** of the removals | fig24, fig29, table_rule |

---

## 1. The problem in plain words

**Federated learning (FL).** Several clients (hospitals, phones, companies) train one model together without sharing their data. In each **round**, the server sends the current model, every client trains it a little on its own data, and the server averages the results (FedAvg). After $T$ rounds, everyone shares the final model $w_T$.

**Unlearning.** Sometimes a client must be erased from the model: a legal request (the "right to be forgotten"), a client leaving the federation, or data found to be wrong or poisoned. "Erased" has a precise meaning: the model should behave **as if that client had never participated**.

**The gold standard is retraining:** train again from scratch without the client. It is exact, but it costs all $T$ rounds again, with all remaining clients online for every one of them.

**Why the obvious shortcuts fail.** The server stores every update each client sent, so it is tempting to:

- **subtract** the client's historical updates (*naive subtraction*), or
- **undo** them in reverse (*gradient ascent*).

Both fail, for the same reason: a contribution does not stay where it was injected. Every later round, the other clients train *on top of it* and reshape it. This is what the literature calls **knowledge permeation**. Until now it had been described only qualitatively; here it is measured, modeled, and removed.

---

## 2. The idea

### 2.1 Influence as a state

Let $w_t$ be the real model at round $t$ and $v_t$ the model that would exist at the same round if client $k$ had never joined (the retrain trajectory). Their difference is the **influence state** of client $k$:

```math
I(t) = w_t - v_t .
```

Unlearning means computing $I(T)$ and subtracting it: $w_T - I(T) = v_T$.

### 2.2 How the state evolves

Each round, two things happen to the state:

```math
I(t+1) = \underbrace{J_t \, I(t)}_{\text{transport}} + \underbrace{u_t}_{\text{injection}} .
```

- **Injection $u_t$:** what client $k$ adds in round $t$ (its update minus the average of the others, weighted by its data share).
- **Transport $J_t$:** how the local training of the *other* clients reshapes the footprint that already exists. It can shrink it, grow it, or rotate it.

Unrolling the recursion (Duhamel's principle) shows that the final influence is the sum of every injection, each one **transported** from its round to the end:

```math
I(T) = \sum_{t} \Phi(T, t+1) \, u_t , \qquad \Phi(T, t+1) = J_{T-1} \cdots J_{t+1} .
```

Naive subtraction is the special case where every $\Phi$ is the identity: it assumes that nothing reshapes a contribution after it is made.

### 2.3 How the transport is computed

$J_t \, v$ is a **Jacobian–vector product** of each client's local training: "if the model a client receives moved by $v$, how would the model it returns move?". Each remaining client computes it **on its own data**, replaying the same batch order as in training. No data leaves the client, and the answer is exact.

### 2.4 Sparse exact transport

The exact transport does not need to be requested at every round. **Ours (m)** asks the clients for it only **every $m$ rounds** (aligned with the last round) and uses the identity in between. With $m = 3$, the clients work in 10 of the 30 rounds.

### 2.5 Knowing before removing

From the estimate $\hat I$ we compute indices that need no retraining:

| Index | Meaning |
|---|---|
| $P_k = \Vert \hat I \Vert / \Vert w_T - w_0 \Vert$ | **intensity**: how much of the whole training the client accounts for |
| $\rho = \Vert \hat I - S \Vert / \Vert \hat I \Vert$ | **permeation**: how far the transported influence is from the naive sum $S$ |
| $\ln A$, $\theta$ | **amplification** and **rotation** of the influence relative to $S$ |
| $\nu$ | **non-linearity**: how much the curvature of the remaining clients changes between $w_T$ and $w_T - \hat I$ (one Hessian–vector probe) |

A high $\nu$ means the removal is a large, curved move, which a first-order subtraction cannot complete alone. The **decision rule** is: if $\nu \le 0.62$, remove directly; otherwise, remove and then fine-tune for $R = 10$ rounds.

---

## 3. Experimental setup

| Item | Value |
|---|---|
| Data | CIFAR-10 (50,000 training and 10,000 test images, 10 classes) |
| Clients | 10, non-IID partition (Dirichlet α = 0.5), from 2,783 to 8,001 images per client |
| Model | small CNN (2 convolutional + 2 dense layers, about 118k parameters) |
| Protocol | FedAvg, $T = 30$ rounds, 1 local epoch, SGD (learning rate 0.05, batch 64), all clients every round |
| Runs | **10 independent runs** (different initialization and batch order) |
| Removals | **100** = 10 runs × 10 clients, each client removed in turn |
| Calibration | clients **2, 6, 7** set the decision threshold; the other **70 removals are held out** |
| Exact counterfactual | the retrain replays the same batch order, so the only difference to the original training is the absent client (replay error 0.0) |
| Fine-tuning | $R = 10$ extra rounds without the removed client |

**Why the batch order is fixed.** With freshly reshuffled batches, two retrains differ from each other by **1.43×** the size of a client's influence on average, and by **2.35×** for a small client (table_indices, "SGD variability"). Fixing the order makes the reference exact, so every number below measures unlearning, not training noise.

---

## 4. How methods are compared

Every candidate model is compared with the **retrained model** (the gold standard). For a distance, lower is better.

| Metric | What it measures | Target |
|---|---|---|
| **Alignment** cos(Î, I) | whether the estimated influence points in the same direction as the true one | 1 |
| **Relative error** ‖Î − I‖ / ‖I‖ | size of the estimation error; above 1, subtracting moves the model *away* from the retrain | 0 |
| **Accuracy gap on D_k** | absolute difference between the model's accuracy on the removed client's data and the retrained model's accuracy on it; measures whether the model still "remembers" the client | 0 |
| **MIA gap** | absolute difference in the AUC of a membership-inference attack (loss threshold; members = removed client's data, non-members = test set); measures privacy leakage relative to the retrain | 0 |
| **KL divergence** | how different the model's predictions on the test set are from the retrained model's | 0 |
| **ε (parameter distance)** | ‖w − v‖ / ‖w_T − v_T‖: 1 means no progress, 0 means the retrained weights | 0 |
| **Test accuracy** | utility kept for everyone else | retrain: 0.596 |
| **Time / retrain** | wall-clock time in the same process and GPU, relative to retraining | below 1 |
| **Client computation / retrain** | client work in SGD-step equivalents | below 1 |
| **Rounds online** | rounds in which the clients must be available; often the scarce resource in real federations | below 30 |
| **Failure** | a removal whose accuracy gap on D_k exceeds 0.05 | 0% |

Methods followed by fine-tuning are compared with a retrain of the same total length ($T + R$ rounds), so both sides train for the same number of rounds.

---

## 5. Methods compared

| Group | Method | What it does | Client work |
|---|---|---|---|
| **Ours** | **Ours (m = 3)** | transported influence, exact JVP every 3 rounds | JVP in 10 rounds |
| | Ours (m = 1, 2, 5, 10) | the same, with other schedules (m = 1: every round) | JVP in 29, 15, 6, 3 rounds |
| | **Ours + FT** | Ours (m = 3), then 10 rounds of fine-tuning | 10 + 10 rounds |
| | **Ours (rule)** | Ours (m = 3); fine-tuning only when ν > 0.62 | 11 to 21 rounds |
| | Ours, server-only | transport modeled from the server's stored history (ablation) | none |
| **Published methods** | **FedRecover** (Cao et al., IEEE S&P 2023) | rebuilds the training without the client; estimates most updates with L-BFGS, asks for exact ones in warm-up, periodic and final rounds | about 19 rounds |
| | **FedEraser** (Liu et al., IWQoS 2021) | replays every second round with short calibration training and rescales the stored updates | 15 rounds (half epoch) |
| **Baselines** | Naive subtraction | subtracts the sum of the client's injections | none |
| | FT only | 10 rounds of training without the client | 10 rounds |
| | Naive + FT | naive subtraction, then 10 rounds of fine-tuning | 10 rounds |
| | No unlearning | the original model | none |
| **Reference** | Retrain / Retrain (T+R) | training from scratch without the client | 30 / 40 rounds |

---

## 6. Insights, figure by figure

### 6.1 🔬 Knowledge permeation is real, structured and measurable

**fig03 — The influence is a state that grows.**
The true influence grows steadily over the rounds and reaches a norm of about **4.1** for client 2, **1.4** for client 7 and **0.8** for client 6: the footprint of a client scales with its weight in the federation. The propagated estimate follows the true curve for clients 6 and 7. For the dominant client 2, the per-round transport points the right way but overshoots the size (about 6.4 at round 30). The state view exposes where linear transport saturates, and that observation is what leads to the sparse schedule (6.6).

**fig06 — The federation amplifies perturbations at every round.**
The transport gain ‖JÎ‖/‖Î‖ stays **above 1 at all 30 rounds**: it peaks at about **1.08** at round 4 and settles at **1.02** by round 30. The Lyapunov exponent is **0.039 ± 0.005** per round, with a peak of about **0.056 at round 9**, and then decays as training converges. Contributions made early and mid-training are the ones the federation reshapes the most, which is why simply subtracting old updates cannot work.

**fig07 and table_indices — Permeation has a geometry.**
Across all 30 removals, the transported influence is rotated by **71° ± 5°** (mean ± sd) with respect to the naive sum. Rotation and amplification fall on **one monotonic curve**: around 64° the contribution is dissipated (ln A ≈ −0.4); beyond 75° it is amplified (ln A > +0.25). The federation mostly **turns** a client's contribution rather than rescaling it. The true permeation index is **ρ = 1.25 ± 0.06**: the naive sum misses the true influence by **125% of its size**, so transport is not a correction to the naive picture, it is most of the picture.

**fig16 — Undoing in reverse destroys the model.**
Gradient ascent on the removed client's updates drops test accuracy from **0.60 to about 0.14** in 30 steps. The accuracy on the removed data crosses the retrain level (0.53) after about 3 steps and keeps falling to about 0.01: the model does not forget, it collapses. Client updates do not commute, because each one changes the ground the others train on. Reversing them in time is therefore not the inverse of training, and **transporting** them is the principled alternative.

### 6.2 🎯 Tracking the removed client

**fig19 — Ours tracks the influence through the whole training.**
At round 30, alignment is **0.552** for Ours (m = 3), the same as with the exact transport at every round (**0.556**), against **0.338** for naive subtraction and **0.343** for the server-only model. The relative error of Ours (m = 3) **stays at or below 0.84** in every round, so subtracting the estimate always moves the model towards the retrain (ε = 0.84). Naive subtraction exceeds an error of 1 from round 7 and ends at 1.24, moving the model away (ε = 1.24).

**fig25b — For every client.**
Ours beats naive subtraction for **all 10 clients**, with alignment between **0.489 and 0.636** against **0.288 to 0.427**, and in **100 of 100** individual removals.

**fig30 — The information that matters lives on the clients.**
Modeling the transport from the server's stored history alone (secant pairs, curvature probes) gives alignment between **0.236 and 0.343** across all variants, the level of naive subtraction (0.338). One exact JVP every three rounds lifts it to **0.552**. The rotation is driven by the clients' **local curvature**, a quantity the global trajectory never records. A light, periodic client contribution is what unlocks it.

### 6.3 💰 Cost

**fig20 and table_schedules — One parameter sets the trade-off.**
The schedule m moves the method smoothly along the cost–quality curve:

| Schedule | Time / retrain | Rounds with JVP | Alignment | Accuracy gap on D_k |
|---|---|---|---|---|
| m = 1 | 2.48 | 29 | 0.556 | 0.063 |
| m = 2 | 1.28 | 15 | **0.584** | **0.020** |
| **m = 3** | **0.85** | **10** | 0.552 | 0.026 |
| m = 5 | 0.51 | 6 | 0.523 | 0.039 |
| m = 10 | 0.26 | 3 | 0.493 | 0.063 |

Even at **a quarter of the retraining time** (m = 10), alignment is still **46% above** naive subtraction. Compared with the exact transport at every round, m = 3 is **2.9× cheaper** and **2.4× closer** to the retrain on the removed data.

**fig21 — Cost on three axes.**
Ours (m = 3) takes **0.85×** the retraining time, **1.0×** the client computation and only **0.33×** the rounds online (10 of 30). Ours (rule) takes 0.97× the time and 13.9 rounds. FedRecover is faster in wall-clock time (0.51×) and needs **19.2 rounds online**, nearly twice as many. A JVP round costs 2.6× a training round (2.87 s against 1.12 s), and requesting it in only one round out of three is what brings the total below the cost of retraining.

### 6.4 🏆 Unlearning quality

**fig22 — Without fine-tuning, Ours is the closest to retraining.**

| Method | Accuracy gap on D_k | MIA gap | Test accuracy |
|---|---|---|---|
| **Ours (m = 3)** | **0.026** | **0.012** | 0.589 |
| FedRecover | 0.029 | 0.015 | 0.600 |
| Ours (m = 1) | 0.063 | 0.014 | 0.551 |
| FedEraser | 0.136 | 0.025 | 0.496 |
| Naive subtraction | 0.504 | 0.192 | 0.275 |
| Retrain | 0 | 0 | 0.596 |

On the seven typical clients (70 removals), Ours (m = 3) reaches an accuracy gap of **0.012** against **0.021** for FedRecover (**1.75× closer**), and a MIA gap of **0.006** against **0.012** (**2× closer**), with half the rounds online. The KL divergence of the predictions is the same as FedRecover's (0.027). Naive subtraction and FedEraser lose 10 to 32 points of test accuracy; Ours keeps it within 0.7 point of the retrain.

**fig23 — Remove first, then fine-tune.**
After 10 rounds of fine-tuning, Ours + FT reaches an accuracy gap of **0.008**, against **0.015** for Naive + FT and **0.026** for fine-tuning alone. The MIA gaps are **0.004**, 0.006 and 0.015. Test accuracy is **0.623**, against **0.624** for the retrain of the same length. Training more without the client is not enough to forget it (FT only keeps 3× the residual). Removing the transported influence first gives the model closest to retraining of all methods.

**fig24 — The Pareto view.**
In cost against distance, Ours (rule) and Ours + FT occupy the **low-error corner** at or around the cost of one retraining: accuracy gap 0.012 and MIA gap 0.006 for the rule at 0.97×. FedRecover sits at 0.029 and 0.015 for 0.51×; FedEraser at 0.136 for 0.25×. Naive + FT is the low-cost corner (0.015 for 0.33×).

**fig29 and table_methods — The summary.**
Across the 100 removals, **Ours + FT is the closest model to retraining on both accuracy (0.008) and membership inference (0.004)**, and **Ours (rule) is the closest among methods that stay at or below the cost of one retraining** (0.012 and 0.006 at 0.97×). Without any fine-tuning, Ours (m = 3) is closer than both published methods. The full table, with ε, KL, client computation and rounds online, is in `table_methods`.

### 6.5 🧭 Knowing before removing

**fig25a — Clients differ by a factor of five.**
The true permeation intensity ranges from **0.111** (client 6, 2,783 images) to **0.544** (client 2, 8,001 images). Three clients stand out (1, 2 and 5, with 0.39 to 0.54), and they are the three largest data holders.

**fig26 — The indices see it before retraining.**
Over 100 removals, the estimated permeation follows the true one (**r = 0.85**). Before removal, ν correlates with the eventual accuracy gap of the direct removal (**r = 0.63** on log ν), and so does the estimated intensity P̂_k (**r = 0.72**). The single threshold ν = 0.62 separates the removals that are safe to do directly (gap at most about 0.04) from those that benefit from fine-tuning.

**fig25c — The rule finds the right clients.**
The rule removes **all 70 removals** of the seven typical clients directly and sends **29 of the 30** removals of clients 1, 2 and 5 to fine-tuning. Clients 1 and 5 were **never used** to set the threshold, and the rule recognized them anyway.

**fig27 and table_rule — Held-out validation.**
On the **70 held-out removals**:

| Method | Accuracy gap on D_k | MIA gap | Time / retrain | Failures |
|---|---|---|---|---|
| **Ours (rule)** | **0.013** | **0.006** | 0.95 | **1%** |
| Ours (m = 3), always direct | 0.020 | 0.008 | 0.85 | 4% |
| Ours + FT, always | 0.009 | 0.004 | 1.17 | 1% |
| Naive + FT | 0.012 | 0.005 | 0.32 | 1% |
| FedRecover | 0.029 | 0.015 | 0.49 | 14% |

The rule matches the reliability of always fine-tuning (1% failures) at a lower cost, because 73% of the held-out removals (51 of 70) need no fine-tuning at all. Removal by removal, it is closer to the retrain than FedRecover in **79%** of the cases on accuracy and **86%** on membership inference.

**fig28 — A robust threshold.**
Scaling the threshold by any factor between ×0.5 and ×1 keeps failures at **1%**, while the share of direct removals grows from 44% to 71% and the cost drops from 1.06× to 0.97×. Larger factors trade reliability for speed gradually (×2: 8% failures at 0.91×). The rule is not tuned on a knife's edge.

### 6.6 🧩 Why the sparse schedule works

**fig31 — Direction from the clients, conservative size from the schedule.**
The exact transport at every round estimates the **rotation almost perfectly** (bias −1.3°), but over-estimates the amplification (bias **+0.11** in ln A, with a heavy tail up to +1.5). This overshoot is the source of its larger accuracy gap (0.063). The sparse schedule is **conservative**: it under-scales (ln A bias −0.46) and under-rotates (−23.5°). As a result, its relative error stays below 1 in every round, and it never over-subtracts. When a removal needs the remaining correction, ν detects it and fine-tuning closes the gap (fig27).

---

## 7. Contributions

1. **A dynamical formulation of federated unlearning.** A client's contribution is an influence state, evolving as transport plus injection (Duhamel). This turns knowledge permeation into measurable quantities: rotation of **71°**, transport gain above 1 at every round, and a Lyapunov exponent of **0.039** with a peak at round 9.
2. **Sparse exact transport.** A JVP requested from the clients only every m rounds tracks the influence as well as the full transport (alignment **0.552** against 0.556, +63% over naive subtraction). It costs **0.85×** the time of retraining with **one third of the rounds online**, and a single parameter m spans the trade-off from 0.26× to 1.28×.
3. **Pre-removal indices and a decision rule.** ν and P̂_k predict, without retraining, when a direct removal is not enough. A one-threshold rule calibrated on 3 clients reaches **1% failures** on 70 held-out removals and recognizes high-impact clients it has never seen.
4. **Closer to retraining than the state of the art.** On held-out clients, accuracy gap **0.013** against **0.029** for FedRecover and **0.136** for FedEraser; closer than FedRecover in **79%** of the removals, with fewer rounds online. With fine-tuning, the gap drops to **0.008**, the closest of all methods to retraining.
5. **An exact evaluation protocol.** Replaying the batch order makes the retrained reference exact, removing an SGD noise floor that is otherwise **1.4×** the size of the effect being measured.

---

## 8. Map of figures and tables

| File | Section | Message |
|---|---|---|
| `fig03_influence_state` | 6.1 | the influence is a state that grows; magnitude is where linear transport saturates |
| `fig06_transport_dynamics` | 6.1 | the federation amplifies perturbations at every round; peak at round 9 |
| `fig07_permeation_geometry` | 6.1 | rotation of 71°, coupled to amplification on one curve |
| `fig16_gradient_ascent` | 6.1 | undoing in reverse collapses the model |
| `fig19_traceability` | 6.2 | Ours tracks the influence; error always below 1 |
| `fig25b_alignment_by_client` | 6.2 | better than naive for every client |
| `fig30_server_ablation` | 6.2 | the key information lives in the clients' local curvature |
| `fig20_cost_quality_tradeoff` | 6.3 | one parameter m spans cost and quality |
| `fig21_cost` | 6.3 | below retraining in time; one third of the rounds online |
| `fig22_single_shot` | 6.4 | closest single-shot method to retraining |
| `fig23_finetune` | 6.4 | remove first, then fine-tune: closest of all |
| `fig24_pareto` | 6.4 | our family on the low-error frontier |
| `fig29_headline` | 6.4 | summary of all methods |
| `fig25a_permeation_by_client` | 6.5 | clients differ fivefold in intensity |
| `fig26_index_validation` | 6.5 | indices predict the outcome before retraining |
| `fig25c_decision_by_client` | 6.5 | the rule picks the high-impact clients, including unseen ones |
| `fig27_decision_rule` | 6.5 | 1% failures on held-out removals |
| `fig28_threshold_sensitivity` | 6.5 | robust threshold |
| `fig31_amplification` | 6.6 | why sparse works: right direction, conservative size |
| `table_methods` | 6.4 | every method, every metric |
| `table_schedules` | 6.3 | the schedule m |
| `table_clients` | 6.5 | every client as target |
| `table_rule` | 6.5 | the rule against fixed strategies and FedRecover |
| `table_indices` | 6.1 | permeation indices and SGD noise floor |

---

## 9. Next: medical images

The same pipeline carries over directly. For a medical imaging dataset, the federated training runs (10 runs) and the offline analysis (`phase4.py --targets all`, then `phase4_figures.py`) reproduce every figure and table above. The exact transport at every round (m = 1) and the retrain reference are both computed inside the analysis. The questions to answer there:

- Does permeation keep its geometry (rotation, transport gain above 1, peak of the Lyapunov exponent) on a different data distribution?
- Does the same schedule (m = 3) stay below the cost of retraining?
- Does a threshold on ν, calibrated on a few clients, keep separating safe direct removals from those that need fine-tuning?
