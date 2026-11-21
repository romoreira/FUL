# Figure captions (suggested)

Runs: 10 · removals: 30

## fig01_training

**Phase 1 — Learning.** Test accuracy of FedAvg over communication rounds (mean and 95% CI over 10 runs) and of the oracle retraining without each removed client. The baseline reaches 0.606.

## fig02_injection

**Phase 1 — What each client injects.** Left: renormalized injection ‖u_i‖ averaged over rounds. Right: ratio between the renormalized injection and the raw weighted update p_i‖Δ_i‖ (mean 1.04). A ratio different from 1 shows that the raw update is not the client's contribution: under weight renormalization, only the deviation from the other clients' average is injected.

## fig03_influence_state

**Phase 2 — Influence as a dynamical state.** Norm of the true influence w_t − v_t (retraining in lockstep, same batch order), of the propagated estimate Î(t) and of the naive sum S(t) of injections. The naive sum ignores transport by the other clients.

## fig04_traceability_cos

**Phase 2 — Traceability.** Cosine between the estimate and the true influence. The propagated state starts exact (cos = 1.000 at round 1) and ends at 0.517 ± 0.037, against 0.302 ± 0.013 for the naive sum.

## fig05_traceability_err

**Phase 2 — Traceability error.** Relative error ‖estimate − I‖/‖I‖. At the last round: propagated 1.168 ± 0.206, naive 1.253 ± 0.023.

## fig06_transport_dynamics

**Phase 2 — Transport.** Left: per-round transport gain of the influence by the remaining clients (mean 1.044 ± 0.009; > 1 amplifies). Right: per-round log growth of a random perturbation; the mean Lyapunov exponent is 0.039 ± 0.005.

## fig07_permeation_geometry

**Phase 2 — Geometry of permeation.** Each point is one removal: rotation between the propagated influence and the naive sum versus log-amplification. Mean rotation 71.129 ± 1.956 degrees and amplification 1.176 ± 0.269: permeation is mostly rotation (|ln A| < θ in radians).

## fig08_eps_single

**Phase 3 — Removal in parameter space.** Distance to the oracle normalized by the distance of the original model (ε = 1 means no unlearning). Dotted: natural SGD variability (retraining with another batch order). Pooled: Propagated (ours) 1.168 ± 0.206, Naive subtraction 1.253 ± 0.023, Gradient ascent 1.409 ± 0.026, No unlearning 1.000 ± 0.000.

## fig09_mia_gap

**Phase 3 — Membership inference.** Mean and 95% CI per removed client and pooled (All). Pooled values: Propagated (ours) -0.021 ± 0.014, Naive subtraction -0.200 ± 0.012, Gradient ascent -0.168 ± 0.021, No unlearning 0.060 ± 0.016. The propagated removal reduces the MIA gap by 64%.

## fig10_acc_target

**Phase 3 — Accuracy on the removed data.** Mean and 95% CI per removed client and pooled (All). Pooled values: Propagated (ours) -0.118 ± 0.059, Naive subtraction -0.491 ± 0.026, Gradient ascent -0.516 ± 0.035, No unlearning 0.096 ± 0.027.

## fig11_kl

**Phase 3 — Functional distance.** Mean and 95% CI per removed client and pooled (All). Pooled values: Propagated (ours) 9.712 ± 17.730, Naive subtraction 7.422 ± 2.614, Gradient ascent 438.265 ± 292.575, No unlearning 0.074 ± 0.040.

## fig12_test_acc

**Phase 3 — Utility.** Mean and 95% CI per removed client and pooled (All). Pooled values: Propagated (ours) 0.510 ± 0.054, Naive subtraction 0.265 ± 0.024, Gradient ascent 0.136 ± 0.017, No unlearning 0.606 ± 0.013.

## fig13_eps_finetune

**Phase 3 — Removal followed by fine-tuning.** Distance to the oracle normalized by the distance of the original model (ε = 1 means no unlearning). Dotted: natural SGD variability (retraining with another batch order). Pooled: Propagated + FT (ours) 1.383 ± 0.222, Naive + FT 1.305 ± 0.025, Fine-tuning only 1.310 ± 0.015.

## fig14_finetuning_curves

**Phase 3 — Fine-tuning.** Parameter distance to the oracle retraining continued for the same number of rounds, for each starting point.

## fig15_index_validation

**Phase 4 — Indices.** Left: estimated permeation ρ̂ (no retraining) versus the true ρ (r = 0.79, MAE = 0.090, n = 30). Right: non-linearity index ν versus the functional error of the propagated removal (r = 0.52).

## fig16_gradient_ascent

**Phase 5 — Baseline: gradient ascent.** Accuracy along clipped gradient-ascent steps that reverse the removed client's flow.

## fig17_cost

**Cost.** Wall-clock time per removal: retraining 84.920 ± 1.081 s, propagation 274.750 ± 0.114 s (research version with diagnostics; ratio 3.24).

## fig18_headline_summary

**Summary.** Distance to the oracle for every method, pooled over 30 removals from 10 runs (mean and 95% CI). Fine-tuned methods are compared with the oracle retrained for the same total number of rounds.
