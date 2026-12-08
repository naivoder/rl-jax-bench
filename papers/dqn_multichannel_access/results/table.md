| Quantity (mean reward per slot, 1000 slots) | Paper | This reproduction (mean +- SE over seeds) | Reference policy | Verdict |
|---|---|---|---|---|
| VII-B, single good channel, round robin, p = 0.9 (Fig. 4) | equal to the optimal policy (Theorem 1: 0.8 per slot) | 0.784 +- 0.0002 (n = 5; lr 0.001) | 0.786 (random -0.876) | MATCH (gap +0.002) |
| VII-C, single good channel, arbitrary order 5, p = 0.9 (Fig. 6) | equal to the optimal policy (Theorem 1: 0.8 per slot) | 0.781 +- 0.0027 (n = 5; lr 0.001) | 0.780 (random -0.877) | MATCH (gap -0.002) |
| VII-D, 4 good channels per subset, arbitrary order, p = 0.9 (Fig. 8) | equal to the optimal policy (Theorem 1: 0.8 per slot) | 0.798 +- 0.0002 (n = 5; lr 0.001) | 0.798 (random -0.502) | MATCH (gap +0.001) |
| VIII-A, two sets of 8 channels, rho = -1 (Fig. 9, x-axis 4) | very close to the Myopic policy | 0.599 +- 0.0034 (n = 5; lr 0.001) | 0.605 (random 0.002) | MATCH (gap +0.006) |

| Real trace, Table II (accumulated discounted reward) | Paper | This reproduction, as stored / inverted reading (mean, n = 5) |
|---|---|---|
| DQN | 0.9473 | -4.668 / -0.239 (per-slot mean -0.482 / +0.003) |
| Random policy | -2.1697 | -8.321 / -6.212 (per-slot mean -0.835 / -0.613) |

| Re-run on CPU through these scripts (600 iterations, lr 1e-3, 5 seeds) | This re-run (mean +- SE) | Reference policy |
|---|---|---|
| VIIB_rr_p0.9 | 0.778 +- 0.0020 | 0.786 |
| VIID_arb_g4 | 0.798 +- 0.0003 | 0.798 |
