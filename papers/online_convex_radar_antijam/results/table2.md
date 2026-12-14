## Table II at the paper's trial count (1000 trials, 10000 pulses)

n3 = pulses until the trial-averaged SINR holds 3 dB (trailing 10-pulse mean, to the end of the run). Blocks: the 1000 trials split into 10 groups of 100; mean and standard error over the groups that hold 3 dB.

| Learner | Jammer | History | eta | Paper | n3, 1000 trials | n3 per block of 100 (mean +- SE, blocks holding) |
|---|---|---|---|---|---|---|
| OMD-IWE (Exp3) | stationary | - | 0.003 | 9e3 | 7685 | 8017 +- 26 (10/10) |
| OMD-AME | stationary | - | 0.03 | 1.5e3 | 707 | 728 +- 4 (10/10) |
| OMD-OME | stationary | no history | 30 | 8 | 10 | 10 +- 0 (10/10) |
| OMD-OME | SMSP (deterministic) | own previous pulse | 1 | 1.2e3 | 2051 | 2140 +- 16 (10/10) |
| OMD-OME | SMSP (deterministic) | own previous pulse | 3 | 1.2e3 | 790 | 835 +- 7 (10/10) |
| OMD-OME | SMSP (deterministic) | 2 (pulse, jam) pairs | 30 | 1.2e3 | not reached | 0/10 blocks hold 3 dB |
| OMD-OME | SNJ (stochastic) | own previous pulse | 1 | 2.2e3 | 3346 | 3483 +- 50 (10/10) |
| OMD-OME | SNJ (stochastic) | own previous pulse | 3 | 2.2e3 | 926 | 960 +- 15 (10/10) |
| OMD-OME | SNJ (stochastic) | 2 (pulse, jam) pairs | 30 | 2.2e3 | not reached | 0/10 blocks hold 3 dB |

## Step-size and history grids (100 trials, 10000 pulses)

Pulses to hold 3 dB at each step size eta ("-": not reached within 10000 pulses).

| Learner | History | Jammer | Paper | n3 by eta |
|---|---|---|---|---|
| OMD-IWE (Exp3) | - | stationary | 9e3 | 0.003: 8008; 0.01: 2743; 0.03: 1042; 0.1: 472 |
| OMD-IWE (Exp3) | - | SMSP (deterministic) | blank | 0.03: -; 0.1: - |
| OMD-IWE (Exp3) | - | SNJ (stochastic) | blank | 0.03: -; 0.1: - |
| OMD-AME | - | stationary | 1.5e3 | 0.01: 2250; 0.03: 730; 0.1: 224; 0.3: 74 |
| OMD-AME | - | SMSP (deterministic) | blank | 0.1: -; 0.3: - |
| OMD-AME | - | SNJ (stochastic) | blank | 0.1: -; 0.3: - |
| OMD-OME | no history | stationary | 8 | 1: 31; 3: 16; 10: 11; 30: 10 |
| OMD-OME | own previous pulse | stationary | 8 | 30: 75; 100: 73 |
| OMD-OME | 1 (pulse, jam) pair | SMSP (deterministic) | 1.2e3 | 1: -; 3: -; 10: 5585; 30: 4514 |
| OMD-OME | 1 (pulse, jam) pair | SNJ (stochastic) | 2.2e3 | 1: -; 3: 6500; 10: 2281; 30: 593 |
| OMD-OME | 2 (pulse, jam) pairs | SMSP (deterministic) | 1.2e3 | 1: -; 3: -; 10: -; 30: -; 100: -; 300: - |
| OMD-OME | 2 (pulse, jam) pairs | SNJ (stochastic) | 2.2e3 | 1: -; 3: -; 10: -; 30: -; 100: -; 300: - |
| OMD-OME | own 2 previous pulses | SMSP (deterministic) | 1.2e3 | 1: -; 3: -; 10: 8149; 30: 6598 |
| OMD-OME | own 2 previous pulses | SNJ (stochastic) | 2.2e3 | 1: -; 3: -; 10: 5259; 30: 3157 |
| OMD-OME | own previous pulse | SMSP (deterministic) | 1.2e3 | 1: 2153; 3: 851; 10: 398; 30: 270; 100: 263; 300: 263 |
| OMD-OME | own previous pulse | SNJ (stochastic) | 2.2e3 | 1: 3698; 3: 980; 10: 287; 30: 176; 100: 143; 300: 134 |

