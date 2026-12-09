## Main table

| Quantity | Paper | lr 0.01: ours (mean ± SE, n seeds) | lr 1e-4: ours (mean ± SE, n seeds) | verdict lr 0.01 | verdict lr 1e-4 |
|---|---|---|---|---|---|
| Scenario 1 DQN success probability (Fig. 1) | > 0.95 (text) | 0.958 ± 0.005 (5) | 0.967 ± 0.001 (5) | MATCH | MATCH |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs), No pretraining | 1.060 (± 0.230) | 1.215 ± 0.067 (5) | 1.537 ± 0.007 (5) | CLOSE | DIVERGENT |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs), Pretrained | 1.070 (± 0.260) | 0.722 ± 0.264 (5) | 1.507 ± 0.009 (5) | DIVERGENT | DIVERGENT |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs), PackNet | 1.120 (± 0.200) | 0.335 ± 0.022 (5) | 1.489 ± 0.003 (5) | DIVERGENT | DIVERGENT |
| Table V (Env 2 -> Env 1, frozen networks), No pretraining | 0.080 (± 0.226) | 0.053 ± 0.377 (5) | 0.216 ± 0.210 (5) | MATCH | CLOSE |
| Table V (Env 2 -> Env 1, frozen networks), Pretrained | 0.079 (± 0.451) | 1.078 ± 0.231 (5) | 0.851 ± 0.000 (5) | DIVERGENT | DIVERGENT |
| Table V (Env 2 -> Env 1, frozen networks), PackNet (Env 1 mask) | 0.829 (± 0.597) | 1.305 ± 0.284 (5) | 2.000 ± 0.000 (5) | CLOSE | DIVERGENT |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs), No pretraining | 1.367 (± 0.179) | 1.392 ± 0.095 (5) | 1.600 ± 0.006 (5) | MATCH | DIVERGENT |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs), Pretrained | 1.365 (± 0.124) | 0.861 ± 0.288 (5) | 1.617 ± 0.004 (5) | DIVERGENT | DIVERGENT |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs), PackNet | 1.405 (± 0.101) | 0.536 ± 0.109 (5) | 1.544 ± 0.065 (5) | DIVERGENT | DIVERGENT |

## Other learning rates (ours: mean ± SE (n seeds))

| Quantity | lr 1e-3 | lr 1e-5 |
|---|---|---|
| Scenario 1 success | 0.967 ± 0.001 | 0.966 ± 0.002 |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs), No pretraining | 1.543 ± 0.003 (5) | 1.428 ± 0.019 (5) |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs), Pretrained | 1.513 ± 0.012 (5) | 1.423 ± 0.005 (5) |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs), PackNet | 1.516 ± 0.004 (5) | 1.317 ± 0.021 (5) |
| Table V (Env 2 -> Env 1, frozen networks), No pretraining | -0.119 ± 0.000 (5) | 0.450 ± 0.145 (5) |
| Table V (Env 2 -> Env 1, frozen networks), Pretrained | -0.343 ± 0.224 (5) | 0.798 ± 0.053 (5) |
| Table V (Env 2 -> Env 1, frozen networks), PackNet | 2.000 ± 0.000 (5) | 2.000 ± 0.000 (5) |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs), No pretraining | 1.618 ± 0.002 (5) | 1.501 ± 0.011 (5) |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs), Pretrained | 1.623 ± 0.003 (5) | 1.610 ± 0.006 (5) |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs), PackNet | 1.151 ± 0.049 (5) | 1.543 ± 0.011 (5) |

## Reduced-budget re-run (check that the scripts run): lr 0.0001, 100 epochs per environment, Scenario 1 100 epochs, 5 seeds

| Quantity | No pretraining | Pretrained | PackNet |
|---|---|---|---|
| Scenario 1 success | 0.946 | | |
| Table IV (Env 1 -> Env 2, mean over the 500 epochs) | 1.258 | 1.184 | 1.115 |
| Table V (Env 2 -> Env 1, frozen networks) | 0.739 | 0.746 | 2.000 |
| Table VI (Env 2 -> Env 3, mean over the 500 epochs) | 1.327 | 1.370 | 1.390 |
