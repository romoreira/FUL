# Captions (numbers filled from the results)

Removals: 100 from 10 runs.

**fig19_traceability** — Tracking the influence of the removed client over the rounds (mean and 95% CI over 100 removals, 10 runs). Alignment = cos(Î(t), I(t)); relative error = ‖Î(t) − I(t)‖ / ‖I(t)‖. At round T: Ours (m = 3) 0.552 ± 0.011; Ours (m = 1) 0.556 ± 0.019; Ours, server-only 0.343 ± 0.009; Naive subtraction 0.338 ± 0.009.

**fig20_cost_quality_tradeoff** — Ours with the exact transport requested every m rounds (identity in between): cost against alignment and against the accuracy gap on D_k. m = 1: 2.48 ± 0.01× retrain, alignment 0.556 ± 0.019, gap 0.063 ± 0.021; m = 2: 1.28 ± 0.01× retrain, alignment 0.584 ± 0.011, gap 0.020 ± 0.005; m = 3: 0.85 ± 0.00× retrain, alignment 0.552 ± 0.011, gap 0.026 ± 0.006; m = 5: 0.51 ± 0.00× retrain, alignment 0.523 ± 0.011, gap 0.039 ± 0.008; m = 10: 0.26 ± 0.00× retrain, alignment 0.493 ± 0.010, gap 0.063 ± 0.013.

**fig21_cost** — Cost relative to retraining, in the same process: time, client computation (SGD-step equivalents) and rounds with clients online. Time: Ours (m = 3) 0.85 ± 0.00×; Ours (m = 1) 2.48 ± 0.01×; Ours + FT 1.19 ± 0.01×; Ours (rule) 0.97 ± 0.03×; FedRecover 0.51 ± 0.01×; FedEraser 0.25 ± 0.00×; Naive + FT 0.33 ± 0.01×.

**fig22_single_shot** — Removal without fine-tuning, against retraining (absolute gaps). Accuracy gap on D_k: Ours (m = 3) 0.026 ± 0.006; FedRecover 0.029 ± 0.004; FedEraser 0.136 ± 0.012; Ours (m = 1) 0.063 ± 0.021; Naive subtraction 0.504 ± 0.013. MIA gap: Ours (m = 3) 0.012 ± 0.003; FedRecover 0.015 ± 0.002; Naive subtraction 0.192 ± 0.009.

**fig23_finetune** — Removal followed by fine-tuning (R rounds without the removed client), against retraining for T+R rounds. Accuracy gap on D_k: Ours + FT 0.008 ± 0.002; Naive + FT 0.015 ± 0.003; FT only 0.026 ± 0.004.

**fig24_pareto** — Cost against distance to retraining (log–log; lower-left is better). Dashed line: cost of retraining.

**fig25a_permeation_by_client** — True permeation intensity of each client (mean and 95% CI over 10 runs).

**fig25b_alignment_by_client** — Alignment at round T for each removed client: ours against naive subtraction.

**fig25c_decision_by_client** — Decision of the rule before removing, per client (direct 71, with fine-tuning 29).

**fig26_index_validation** — Indices against what retraining reveals: estimated against true permeation (r = 0.85); ν and P̂_k, computed before removal, against the accuracy gap of the direct removal (r = 0.63 and 0.72). Dashed: decision threshold (ν ≤ 0.623).

**fig27_decision_rule** — Decision rule against fixed strategies (failure = accuracy gap > 0.05). The threshold (ν ≤ 0.623) was calibrated on clients 2 6 7; held-out clients were never used to set it. Held-out clients: rule 0.013 ± 0.002 at 0.95 ± 0.03× retrain, 1% failures; always direct 0.020 ± 0.004, 4% failures; All clients: rule 0.012 ± 0.002 at 0.97 ± 0.03× retrain, 1% failures; always direct 0.026 ± 0.006, 12% failures.

**fig28_threshold_sensitivity** — Decision threshold scaled by a common factor. At ×1: accuracy gap 0.012, 0.97× retrain, 1% failures, 71% removed directly.

**fig29_headline** — Summary against retraining: accuracy gap on D_k, MIA gap and time (geometric mean). Ours + FT and Naive + FT are compared with retraining for T+R rounds.

**fig30_server_ablation** — Server-only transport (no client work): alignment between 0.236 and 0.343 across secant windows; naive subtraction 0.338 ± 0.009; ours (m = 3) 0.552 ± 0.011.

**fig31_amplification** — Amplification ln A = ln(‖I‖/‖S‖) and angle between I and S (S = naive sum), estimated against true. Mean bias: Ours (m = 1) ln A +0.11, θ -1.3°; Ours (m = 3) ln A -0.46, θ -23.5°.
