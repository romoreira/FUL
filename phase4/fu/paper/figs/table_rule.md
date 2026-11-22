### Decision rule against fixed strategies (failure = accuracy gap > 0.05)

| Clients | Method | Acc. gap D_k (abs.) | MIA gap (abs.) | Time / retrain | Failures |
|---|---|---|---|---|---|
| Held-out clients | Ours (m = 3) | 0.020 ± 0.015 | 0.008 ± 0.006 | 0.849 ± 0.019 | 4% |
| Held-out clients | Ours + FT | 0.009 ± 0.011 | 0.004 ± 0.005 | 1.166 ± 0.034 | 1% |
| Held-out clients | Ours (rule) | 0.013 ± 0.010 | 0.006 ± 0.005 | 0.950 ± 0.134 | 1% |
| Held-out clients | Naive + FT | 0.012 ± 0.013 | 0.005 ± 0.005 | 0.319 ± 0.021 | 1% |
| Held-out clients | FedRecover | 0.029 ± 0.020 | 0.015 ± 0.008 | 0.489 ± 0.051 | 14% |
| Held-out clients | Retrain | 0 | 0 | 1 | 0% |
| All clients | Ours (m = 3) | 0.026 ± 0.031 | 0.012 ± 0.014 | 0.855 ± 0.019 | 12% |
| All clients | Ours + FT | 0.008 ± 0.010 | 0.004 ± 0.005 | 1.186 ± 0.045 | 1% |
| All clients | Ours (rule) | 0.012 ± 0.009 | 0.006 ± 0.005 | 0.967 ± 0.147 | 1% |
| All clients | Naive + FT | 0.015 ± 0.018 | 0.006 ± 0.007 | 0.332 ± 0.029 | 6% |
| All clients | FedRecover | 0.029 ± 0.020 | 0.015 ± 0.008 | 0.510 ± 0.067 | 13% |
| All clients | Retrain | 0 | 0 | 1 | 0% |
