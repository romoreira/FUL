### Decision rule against fixed strategies (failure = accuracy gap > 0.05)

| Clients | Method | Acc. gap D_k (abs.) | MIA gap (abs.) | Time / retrain | Failures |
|---|---|---|---|---|---|
| Held-out clients | Ours (m = 3) | 0.010 ± 0.024 | 0.006 ± 0.011 | 0.851 ± 0.021 | 3% |
| Held-out clients | Ours + FT | 0.004 ± 0.007 | 0.002 ± 0.002 | 1.188 ± 0.048 | 0% |
| Held-out clients | Ours (rule) | 0.006 ± 0.007 | 0.003 ± 0.004 | 0.906 ± 0.097 | 0% |
| Held-out clients | Naive + FT | 0.006 ± 0.011 | 0.003 ± 0.003 | 0.337 ± 0.037 | 1% |
| Held-out clients | FedRecover | 0.007 ± 0.010 | 0.003 ± 0.004 | 0.434 ± 0.052 | 0% |
| Held-out clients | Retrain | 0 | 0 | 1 | 0% |
| All clients | Ours (m = 3) | 0.014 ± 0.030 | 0.008 ± 0.020 | 0.851 ± 0.021 | 6% |
| All clients | Ours + FT | 0.004 ± 0.007 | 0.002 ± 0.002 | 1.186 ± 0.048 | 0% |
| All clients | Ours (rule) | 0.006 ± 0.007 | 0.004 ± 0.004 | 0.911 ± 0.101 | 0% |
| All clients | Naive + FT | 0.006 ± 0.010 | 0.003 ± 0.003 | 0.335 ± 0.038 | 1% |
| All clients | FedRecover | 0.009 ± 0.013 | 0.003 ± 0.003 | 0.433 ± 0.051 | 2% |
| All clients | Retrain | 0 | 0 | 1 | 0% |
