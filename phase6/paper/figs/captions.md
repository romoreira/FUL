# Captions (numbers filled from the results)

Removals: 100 from 10 runs.

**fig19_traceability** — Tracking the influence of the removed client over the rounds (mean and 95% CI over 100 removals, 10 runs). Alignment = cos(Î(t), I(t)); relative error = ‖Î(t) − I(t)‖ / ‖I(t)‖. At round T: Ours (m = 3) 0.524 ± 0.022; Ours (m = 1) 0.495 ± 0.024; Ours, server-only 0.274 ± 0.018; Naive subtraction 0.245 ± 0.016.

**fig20_cost_quality_tradeoff** — Ours with the exact transport requested every m rounds (identity in between): cost against alignment and against the accuracy gap on D_k. m = 1: 2.47 ± 0.01× retrain, alignment 0.495 ± 0.024, gap 0.068 ± 0.024; m = 2: 1.28 ± 0.01× retrain, alignment 0.557 ± 0.022, gap 0.014 ± 0.006; m = 3: 0.85 ± 0.00× retrain, alignment 0.524 ± 0.022, gap 0.014 ± 0.006; m = 5: 0.51 ± 0.00× retrain, alignment 0.486 ± 0.022, gap 0.016 ± 0.008; m = 10: 0.26 ± 0.00× retrain, alignment 0.446 ± 0.022, gap 0.022 ± 0.010.

**fig21_cost** — Cost relative to retraining, in the same process: time, client computation (SGD-step equivalents) and rounds with clients online. Time: Ours (m = 3) 0.85 ± 0.00×; Ours (m = 1) 2.47 ± 0.01×; Ours + FT 1.19 ± 0.01×; Ours (rule) 0.91 ± 0.02×; FedRecover 0.43 ± 0.01×; FedEraser 0.26 ± 0.01×; Naive + FT 0.33 ± 0.01×.

**fig22_single_shot** — Removal without fine-tuning, against retraining (absolute gaps). Accuracy gap on D_k: Ours (m = 3) 0.014 ± 0.006; FedRecover 0.009 ± 0.003; FedEraser 0.104 ± 0.012; Ours (m = 1) 0.068 ± 0.024; Naive subtraction 0.502 ± 0.033. MIA gap: Ours (m = 3) 0.008 ± 0.004; FedRecover 0.003 ± 0.001; Naive subtraction 0.129 ± 0.015.

**fig23_finetune** — Removal followed by fine-tuning (R rounds without the removed client), against retraining for T+R rounds. Accuracy gap on D_k: Ours + FT 0.004 ± 0.001; Naive + FT 0.006 ± 0.002; FT only 0.010 ± 0.003.

**fig24_pareto** — Cost against distance to retraining (log–log; lower-left is better). Dashed line: cost of retraining.

**fig25a_permeation_by_client** — True permeation intensity of each client (mean and 95% CI over 10 runs).

**fig25b_alignment_by_client** — Alignment at round T for each removed client: ours against naive subtraction.

**fig25c_decision_by_client** — Decision of the rule before removing, per client (direct 87, with fine-tuning 13).

**fig26_index_validation** — Indices against what retraining reveals: estimated against true permeation (r = 0.73); ν and P̂_k, computed before removal, against the accuracy gap of the direct removal (r = 0.51 and 0.55). Dashed: decision threshold (P̂_k ≤ 0.184).

**fig27_decision_rule** — Decision rule against fixed strategies (failure = accuracy gap > 0.05). The threshold (P̂_k ≤ 0.184) was calibrated on clients 2 6 7; held-out clients were never used to set it. Held-out clients: rule 0.006 ± 0.002 at 0.91 ± 0.02× retrain, 0% failures; always direct 0.010 ± 0.006, 3% failures; All clients: rule 0.006 ± 0.001 at 0.91 ± 0.02× retrain, 0% failures; always direct 0.014 ± 0.006, 6% failures.

**fig28_threshold_sensitivity** — Decision threshold scaled by a common factor. At ×1: accuracy gap 0.006, 0.91× retrain, 0% failures, 87% removed directly.

**fig29_headline** — Summary against retraining: accuracy gap on D_k, MIA gap and time (geometric mean). Ours + FT and Naive + FT are compared with retraining for T+R rounds.

**fig30_server_ablation** — Server-only transport (no client work): alignment between 0.157 and 0.274 across secant windows; naive subtraction 0.245 ± 0.016; ours (m = 3) 0.524 ± 0.022.

**fig31_amplification** — Amplification ln A = ln(‖I‖/‖S‖) and angle between I and S (S = naive sum), estimated against true. Mean bias: Ours (m = 1) ln A +0.09, θ -1.5°; Ours (m = 3) ln A -0.55, θ -17.4°.
