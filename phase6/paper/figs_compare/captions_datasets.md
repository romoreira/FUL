# Captions — CIFAR-10 and PathMNIST

CIFAR-10: 100 removals from 10 runs, PathMNIST: 100 removals from 10 runs

**figM1_alignment** — Alignment between the estimated and the true influence at round T, per dataset. CIFAR-10: ours (m = 3) 0.552 ± 0.011, ours (m = 1) 0.556 ± 0.019, naive subtraction 0.338 ± 0.009; PathMNIST: ours (m = 3) 0.524 ± 0.022, ours (m = 1) 0.495 ± 0.024, naive subtraction 0.245 ± 0.016.

**figM2_unlearning_quality** — Distance to each dataset's own retrained model (absolute gaps). Accuracy gap on D_k: CIFAR-10: ours (m = 3) 0.026 ± 0.006, ours (rule) 0.012 ± 0.002, ours + FT 0.008 ± 0.002, FedRecover 0.029 ± 0.004; PathMNIST: ours (m = 3) 0.014 ± 0.006, ours (rule) 0.005 ± 0.001, ours + FT 0.004 ± 0.001, FedRecover 0.009 ± 0.003.

**figM3_cost** — Cost relative to each dataset's own retraining (time: geometric mean). CIFAR-10: ours (m = 3) 0.85 ± 0.00× time, 0.33 ± 0.00× rounds online; FedRecover 0.51 ± 0.01× time; PathMNIST: ours (m = 3) 0.85 ± 0.00× time, 0.33 ± 0.00× rounds online; FedRecover 0.43 ± 0.01× time.

**figM4_permeation** — True permeation of the removed client's influence (from the exact retrain): rotation between the true influence and the naive sum, and amplification. CIFAR-10: rotation 70.2° ± 2.8°, ln A -0.13 ± 0.11; PathMNIST: rotation 75.8° ± 4.8°, ln A -0.40 ± 0.27.

**figM5_failures** — Share of removals with an accuracy gap above 0.05. The rule uses one threshold (ν ≤ 0.623) calibrated on CIFAR-10 and applied unchanged to PathMNIST.

**figM6_schedule_tradeoff** — The schedule m (exact JVP every m rounds) moves cost and quality the same way on both datasets.
