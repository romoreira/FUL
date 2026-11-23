### Decision rule against fixed strategies (failure = accuracy gap > 0.05)

| Clients | Method | Acc. gap D_k (abs.) | MIA gap (abs.) | Time / retrain | Failures |
|---|---|---|---|---|---|
| All clients | Ours (m = 3) | 0.014 ± 0.030 | 0.008 ± 0.020 | 0.851 ± 0.021 | 6% |
| All clients | Ours + FT | 0.004 ± 0.007 | 0.002 ± 0.002 | 1.186 ± 0.048 | 0% |
| All clients | Ours (rule) | 0.005 ± 0.006 | 0.003 ± 0.003 | 0.952 ± 0.138 | 0% |
| All clients | Naive + FT | 0.006 ± 0.010 | 0.003 ± 0.003 | 0.335 ± 0.038 | 1% |
| All clients | FedRecover | 0.009 ± 0.013 | 0.003 ± 0.003 | 0.433 ± 0.051 | 2% |
| All clients | Retrain | 0 | 0 | 1 | 0% |
