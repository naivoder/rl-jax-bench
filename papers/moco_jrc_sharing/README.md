# Model-Based Online Learning for Resource Sharing in Joint Radar-Communication Systems
Petteri Pulkkinen and Visa Koivunen, ICASSP 2022. Paper: https://doi.org/10.1109/ICASSP43922.2022.9747269.
Official code: none released (the paper prints none).

## What this is
The paper proposes a model-based online learning (MBOL) framework for sharing spectrum among radar and
communication systems, and one algorithm built on it, MOCO (model-based online convex optimization). For each of N = 32
sub-channels MOCO fits a logistic model of next-slot occupancy to the last L = 5 noisy sensing outcomes and the last L
own actions, updates it online by gradient descent on an unbiased logistic-loss gradient, and transmits where the
predicted occupancy is below 1 - alpha (eqs. 3-8). The paper reports that MOCO has far lower cumulative regret than
sense-and-avoid (SAA), an online Baum-Welch HMM learner (OBW) and a direct policy learner (DP-OCO), on two
interference environments: independent two-state Markov chains, and an adversarial counter that reacts to the radio's
own accesses (Fig. 2). This folder reimplements both environments, MOCO and the three comparison methods in JAX, the
reference policies the regret is measured against, and the paper's regret experiment (100 Monte Carlo runs).

## Results
N = 32, alpha = 0.75, Pd = 0.9, Pfa = 0.001, 1000 slots, 100 runs, as in the paper. Regret is eq. 9 on the realized
occupancy, against the optimal policy (Markov) and the optimal myopic policy (counter), both computed with the true parameters.
The paper prints no table: its values are read by eye off Fig. 2 at slot 1000 (good to about 3 % of the axis range).
MATCH means within 25 % of that reading. The fourth column repeats the whole experiment in 5 independent
batches of 100 runs (seeds 0, 2, 4, 6, 8).

| Quantity (regret at slot 1000) | Paper | This reproduction (mean ± SE, 100 runs) | 5 batches (mean ± SE) | Verdict |
|---|---|---|---|---|
| Markov, SAA | ~3200 | 4110 ± 60 | 4150 ± 21 | HIGHER (+28 %) |
| Markov, OBW | ~450 | 112 ± 2 | 108 ± 1 | LOWER (-75 %) |
| Markov, DP-OCO | ~700 | 610 ± 16 | 604 ± 6 | MATCH (-13 %) |
| Markov, MOCO | ~230 | 178 ± 4 | 176 ± 1 | MATCH (-23 %), at or below the paper |
| Counter, SAA | ~5400 | 8041 ± 4 | 8035 ± 2 | HIGHER (+49 %) |
| Counter, OBW | ~5000 | 5607 ± 2 | 5607 ± 2 | MATCH (+12 %) |
| Counter, DP-OCO | ~4250 | 4226 ± 4 | 4225 ± 1 | MATCH (-1 %) |
| Counter, MOCO | ~430 | 456 ± 5 | 455 ± 2 | MATCH (+6 %) |

Overall: the paper's headline is reproduced. MOCO has the lowest regret of the four methods in the counter scenario
and the second lowest in the Markov scenario, with regret growing sub-linearly (the curves flatten, `results/fig_regret.png`).
The ranking in the counter scenario is the paper's (MOCO far below DP-OCO, then OBW, then SAA). Two
published baseline levels are not reproduced:
- SAA is 28 % (Markov) and 49 % (counter) above the figure.
- On the Markov chains our OBW is about four times better than the paper's, so MOCO is not ahead of it there:
  112 against 178. The paper has OBW above MOCO (~450 against ~230); why its OBW is weaker is not known.
So the claim "MOCO beats every baseline on Markov chains" holds in this reproduction against SAA and DP-OCO only. The
counter claim holds against all three.

A small check of the timing reading of the counter (see below), same seeds, 100 runs: if the counter is updated by the
same-slot action before the occupancy is drawn, regrets become SAA 6640 ± 5, OBW 3538 ± 3, DP-OCO 3278 ± 4,
MOCO 3592 ± 4, and MOCO is no longer close to the paper's ~430. That is why the default reading is the lagged one.

## What differs from the paper / known gaps
- The paper's reference values are read off a figure, not tabulated.
- SAA's level is unexplained. Alternative readings (a different alpha, an older observation, other scoring of the
  regret) were tried in the earlier version of this code and none fit both panels.
- OBW: the paper uses the online EM of its reference [20], which is not available here. The implementation is the
  standard recursive form (filter plus auxiliary statistics, M-step every slot after 10 slots, step (k+1)^-0.6, known
  Pd and Pfa, initial transition matrix [[0.6, 0.4], [0.4, 0.6]]). It is stronger than the paper's on Markov chains.
- Counter timing is our reading: the occupancy of slot k+1 is drawn from the counter before the action a[k], since the
  paper states that transitions do not depend on the recent action. It reproduces Fig. 2b for MOCO and DP-OCO (see above).
- Not stated in the paper, chosen here: MOCO starts from beta = 0 (predicted occupancy 0.5, so no access until it
  learns); the OGD step counter k starts at 1 at the first update; Markov transition probabilities p01, p10 are
  independent U(0, 1) per channel; the initial chain state is drawn from its stationary distribution; DP-OCO
  starts from access probability 0.5 with a projected step D/(G sqrt k), D/G = 1 and samples its access from it; SAA
  is a = 1 - z[k]. Pd and Pfa are known to MOCO, OBW and DP-OCO, as the paper assumes.
- The regret is computed from the realized occupancy and the policies' own actions; all methods and the reference see
  the same tasks and the same random keys. The paper's bands are 95 % intervals over runs; here the table gives the
  standard error over runs and the figure a 95 % band.
- The paper's other simulation cases, the non-myopic optimum in the counter scenario (it says it is hard to obtain) and
  the other values of alpha, Pd, Pfa, N, L and D/G were not run.

## Layout
- `src/env.py`: the two environments (Markov chains, adversarial counter), sensing with Pd and Pfa, the slot cost.
- `src/policies.py`: MOCO, SAA, OBW, DP-OCO; the optimal policy on Markov chains and the optimal myopic policy against
  the counter (the regret references); the jitted rollout.
- `src/configs/paper_fig2.json`: the values read off the paper's Fig. 2 (slot 1000 and four earlier slots).
- `scripts/regret.py`: the paper's regret experiment; writes mean curves, standard errors and final regrets.
- `scripts/report.py`: table (`results/table.md`) and figure (`results/fig_regret.png`) from the run files.
- `scripts/run_all.sh`: the five batches and the report, about 1 to 2 minutes on CPU.
- `results/`: the run files (`regret.json` is the paper's experiment, seed 0, with the same-slot counter variant;
  `regret_seed{2,4,6,8}.json` are the further batches), the table and the figure.

## Run it
From this folder, with the root environment (`uv sync` at the repository root). CPU is enough (`JAX_PLATFORMS=cpu`).

    uv run python scripts/regret.py --immediate --out runs/regret.json     # the experiment, about 20 s
    uv run python scripts/regret.py --runs 10 --K 200 --out runs/small.json # quick check
    uv run python scripts/report.py --runs-dir runs --out runs/report       # table and figure from runs/
    sh scripts/run_all.sh                                                    # everything, rewrites results/

Without arguments `scripts/report.py` regenerates the table and figure from the shipped `results/`.
Float32 throughout. Seeds are fixed (batch seed s uses s for the Markov tasks and s + 1 for the counter), so reruns
are identical.

## Tests
`uv run pytest` (13 tests, about 10 s on CPU, no external data):
- Markov chain stationary occupancy and transition rate, uniform draw of the transition probabilities.
- Counter dynamics, lagged and same-slot occupancy, the cost, sensing probabilities.
- The optimal Markov filter against a by-hand computation; the first MOCO update against a by-hand gradient step; the
  DP-OCO projected step; SAA's action; OBW's predictions are probabilities and its transition estimates approach a sticky
  chain's.
- The optimal myopic counter policy's action; shapes of the rollout and MOCO beating SAA in both scenarios.

## Checked against
No author code exists. The shipped code was compared with the earlier, longer version of this code on the paper's
setting (all four methods and both reference policies, Markov and both counter timings, 100 runs of 1000 slots, same
keys): the per-slot cost arrays are identical, bit for bit, in float32 on CPU, and identical in float64 on a smaller
set (20 runs, 300 slots). The results above equal that version's earlier regrets (178 ± 4, 456 ± 5 for MOCO; 4110,
112, 610 for SAA, OBW, DP-OCO on Markov).
