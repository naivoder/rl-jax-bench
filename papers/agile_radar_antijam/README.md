# Sample-Efficient Anti-Jamming Policy Learning for Frequency Agile Cognitive Radar via World Model-Based Reinforcement Learning
Xiaoying Chen and Ying Liu, IEEE Sensors Journal 26(22), 2026, pp. 35274-35287. Paper: https://doi.org/10.1109/JSEN.2026.3740264.
Official code: none released.

## What this is
**This folder does not contain the paper's headline method.** The paper proposes TWM-RPPO, recurrent PPO (RPPO)
whose policy is also trained on imagined rollouts from a Transformer world model (TWM). The TWM is not implemented
here. What is implemented is the paper's own ablation chain below it: its RPPO learner (shared MLP encoder, two
LSTMs, 1296-way softmax), its memoryless PPO baseline, and its uniform-random baseline, on the paper's radar and
jammer simulator (Tables I-II, eight jamming schedules MPJ_1-4 and SPJ_1-4). The paper's claim is that the world model
makes RPPO sample-efficient and lets it reach SJNR 3.13 dB with zero jammed subpulses everywhere. Because RPPO here is
trained for 33 to 164 times the paper's number of pulses, until its validation reward is flat, this folder tests what a
converged RPPO and PPO reach in a re-built simulator, not the world model's sample efficiency. Every verdict below is
about RPPO, PPO or random play, never about TWM-RPPO.

Labels: schedule 1-8 = MPJ_1-4, SPJ_1-4 (the paper's Table II). SJNR, JamNum (jammed subpulses per 64-pulse episode),
HopNum (frequency changes between consecutive subpulses) and FreqNum (distinct carriers used in the episode) are the
paper's Tables IV-VI metrics. Reward is the paper's eq. 10 per pulse.

## Results
Each run is one trained network (one seed) scored with its greedy policy on the paper setting of the schedule it was
trained on: phase 0, one deterministic 64-pulse episode. n = 5 seeds per schedule; the SE is over those seeds. The paper
gives one value per cell and no spread. RPPO and PPO networks were trained for 3.3 to 16.4 million pulses each (last
rows). Verdict rule, fixed in `scripts/report.py`: per schedule, SJNR MATCH within 0.5 dB and CLOSE within 1.5 dB;
FreqNum MATCH within 0.5 and CLOSE within 1.5 carriers; JamNum and HopNum MATCH within max(2, 15 %) and CLOSE within
max(5, 40 %) of the paper's value; otherwise DIVERGENT; a paper value inside our mean plus or minus 2 SE is a MATCH.
A row takes the worst verdict of its four schedules. `results/table.md` is the output of `scripts/report.py` on the
files in `results/`.

| Quantity (schedules 1-4 in order, values separated by /) | Paper | This reproduction (mean ± SE over runs, n runs) | Verdict |
|---|---|---|---|
| RPPO SJNR (dB), MPJ_1-4 | 3.13 / 3.13 / 3.13 / 1.57 | 2.97 ± 0.16 / 3.13 ± 0.00 / 2.89 ± 0.24 / 2.40 ± 0.73 (5) | MATCH |
| RPPO SJNR (dB), SPJ_1-4 | 3.13 / 3.13 / 3.13 / 2.13 | 3.13 ± 0.00 / 2.83 ± 0.30 / 2.18 ± 0.59 / 3.13 ± 0.00 (5) | CLOSE |
| RPPO JamNum, MPJ_1-4 | 0 / 0 / 0 / 8 | 1.6 ± 1.6 / 0.0 ± 0.0 / 1.6 ± 1.6 / 4.8 ± 4.8 (5) | MATCH |
| RPPO JamNum, SPJ_1-4 | 0 / 0 / 0 / 0 | 0.0 ± 0.0 / 2.0 ± 2.0 / 8.0 ± 4.4 / 0.0 ± 0.0 (5) | MATCH |
| RPPO HopNum, MPJ_1-4 | 31 / 21 / 17 / 28 | 43.6 ± 6.0 / 33.8 ± 1.8 / 16.4 ± 1.5 / 35.8 ± 4.3 (5) | DIVERGENT |
| RPPO HopNum, SPJ_1-4 | 127 / 127 / 127 / 150 | 149.2 ± 10.4 / 188.8 ± 17.5 / 157.6 ± 12.1 / 160.8 ± 9.0 (5) | DIVERGENT |
| RPPO FreqNum, MPJ_1-4 | 2 / 2 / 2 / 3 | 3.2 ± 0.4 / 3.6 ± 0.2 / 3.0 ± 0.3 / 4.2 ± 0.7 (5) | DIVERGENT |
| RPPO FreqNum, SPJ_1-4 | 2 / 2 / 2 / 4 | 4.4 ± 0.4 / 3.6 ± 0.4 / 3.2 ± 0.4 / 4.6 ± 0.5 (5) | DIVERGENT |
| PPO SJNR (dB), MPJ_1-4 | 3.13 / -3.17 / -6.35 / -7.31 | -7.11 ± 0.54 / -9.49 ± 1.67 / -6.77 ± 0.56 / -7.81 ± 0.66 (5) | DIVERGENT |
| PPO SJNR (dB), SPJ_1-4 | 2.63 / 2.13 / 1.47 / 1.4 | 3.13 ± 0.00 / 3.13 ± 0.00 / 2.70 ± 0.28 / 2.66 ± 0.22 (5) | CLOSE |
| PPO JamNum, MPJ_1-4 | 0 / 40 / 64 / 72 | 76.2 ± 12.2 / 112.4 ± 7.2 / 73.4 ± 11.5 / 94.4 ± 11.9 (5) | DIVERGENT |
| PPO JamNum, SPJ_1-4 | 0 / 0 / 5 / 6 | 0.0 ± 0.0 / 0.0 ± 0.0 / 4.4 ± 2.9 / 4.8 ± 2.2 (5) | MATCH |
| PPO HopNum, MPJ_1-4 | 31 / 28 / 34 / 41 | 68.6 ± 6.1 / 23.2 ± 7.0 / 77.4 ± 8.9 / 73.6 ± 6.8 (5) | DIVERGENT |
| PPO HopNum, SPJ_1-4 | 177 / 188 / 203 / 234 | 242.2 ± 12.8 / 203.8 ± 12.8 / 215.0 ± 14.8 / 215.6 ± 14.0 (5) | CLOSE |
| PPO FreqNum, MPJ_1-4 | 2 / 4 / 4 / 4 | 3.8 ± 0.2 / 2.8 ± 0.5 / 3.8 ± 0.4 / 3.8 ± 0.6 (5) | DIVERGENT |
| PPO FreqNum, SPJ_1-4 | 3 / 4 / 4 / 4 | 3.0 ± 0.0 / 3.0 ± 0.0 / 3.6 ± 0.4 / 4.4 ± 0.6 (5) | CLOSE |
| RPPO distinct carriers per pulse, MPJ_1-4 | not reported | 1.00 ± 0.00 / 1.00 ± 0.00 / 1.00 ± 0.00 / 1.00 ± 0.00 (5) | - |
| RPPO distinct carriers per pulse, SPJ_1-4 | not reported | 2.15 ± 0.10 / 2.59 ± 0.24 / 2.20 ± 0.20 / 2.00 ± 0.00 (5) | - |
| RPPO mean reward per pulse, MPJ_1-4 | not reported | 0.994 ± 0.006 / 1.000 ± 0.000 / 0.994 ± 0.006 / 0.981 ± 0.019 (5) | - |
| RPPO mean reward per pulse, SPJ_1-4 | not reported | 0.732 ± 0.012 / 0.645 ± 0.027 / 0.600 ± 0.061 / 0.750 ± 0.000 (5) | - |
| PPO distinct carriers per pulse, MPJ_1-4 | not reported | 1.45 ± 0.05 / 1.02 ± 0.01 / 1.47 ± 0.13 / 1.40 ± 0.04 (5) | - |
| PPO distinct carriers per pulse, SPJ_1-4 | not reported | 3.00 ± 0.00 / 3.00 ± 0.00 / 3.00 ± 0.00 / 3.00 ± 0.00 (5) | - |
| PPO mean reward per pulse, MPJ_1-4 | not reported | 0.607 ± 0.057 / 0.555 ± 0.028 / 0.576 ± 0.071 / 0.511 ± 0.052 (5) | - |
| PPO mean reward per pulse, SPJ_1-4 | not reported | 0.625 ± 0.000 / 0.625 ± 0.000 / 0.556 ± 0.045 / 0.550 ± 0.035 (5) | - |
| Random policy SJNR (dB), MPJ_3 / MPJ_4 / SPJ_3 / SPJ_4 | -12.73 / -12.77 / -6.1 / -6.71 | -3.07 / -3.14 / -1.00 / -0.89 (500 episodes each) | DIVERGENT |
| Random policy JamNum, MPJ_3 / MPJ_4 / SPJ_3 / SPJ_4 | 99 / 100 / 55 / 60 | 64.0 / 64.7 / 34.6 / 32.5 (500 episodes each) | DIVERGENT |
| Random policy HopNum, MPJ_3 / MPJ_4 / SPJ_3 / SPJ_4 | 210 / 211 / 215 / 209 | 212.4 / 212.4 / 212.4 / 212.4 (500 episodes each) | MATCH |
| Random policy FreqNum, MPJ_3 / MPJ_4 / SPJ_3 / SPJ_4 | 6 / 6 / 6 / 6 | 6.0 / 6.0 / 6.0 / 6.0 (500 episodes each) | MATCH |
| Random initial phase, SJNR (dB), MPJ_4 / SPJ_4 (paper: TWM-RPPO; ours: RPPO) | 0.48 / -0.46 | 0.99 ± 0.73 / -3.95 ± 0.51 (5, 512 phases each) | different method, not graded |
| Random initial phase, JamNum, MPJ_4 / SPJ_4 (paper: TWM-RPPO; ours: RPPO) | 20 / 27 | 17.4 ± 5.5 / 51.0 ± 3.4 (5, 512 phases each) | different method, not graded |
| Random initial phase, HopNum, MPJ_4 / SPJ_4 (paper: TWM-RPPO; ours: RPPO) | 25 / 158 | 35.4 ± 3.5 / 149.8 ± 9.2 (5, 512 phases each) | different method, not graded |
| Random initial phase, FreqNum, MPJ_4 / SPJ_4 (paper: TWM-RPPO; ours: RPPO) | 2 / 3 | 4.4 ± 0.6 / 4.4 ± 0.3 (5, 512 phases each) | different method, not graded |
| RPPO training pulses per run (millions), schedules 1-8 | at most 0.1 (x-axes of Figs. 6-7 end at 8e4 steps, Fig. 5 at 1e5) | 3.3 / 3.3 / 3.3 / 3.3 / 16.4 / 16.4 / 16.4 / 3.3 | more than the paper |
| PPO training pulses per run (millions), schedules 1-8 | at most 0.1 (x-axes of Figs. 6-7 end at 8e4 steps, Fig. 5 at 1e5) | 4.3 / 4.1 / 5.5 / 5.3 / 4.7 / 3.3 / 4.1 / 3.3 | more than the paper |
| RPPO parameters (millions) | 0.73 (Table VII) | 0.45 | widths are not printed in the paper |

Reduced-budget re-run through the shipped scripts (MPJ_1):

| Row | Runs | Iterations | Final validation reward per run | Greedy SJNR / JamNum / HopNum / FreqNum per run |
|---|---|---|---|---|
| RPPO on MPJ_1 | 2 | 150 | 1.000, 1.000 | 3.13 / 0.00 / 47.00 / 3.00; 3.13 / 0.00 / 47.00 / 3.00 |
| PPO on MPJ_1 | 2 | 150 | 0.471, 0.348 | -6.62 / 87.00 / 99.00 / 4.00; -7.96 / 111.00 / 109.00 / 4.00 |

Reading the table:
- **RPPO: CLOSE on avoiding the jammer, DIVERGENT on how it does it.** SJNR and JamNum agree with the paper's RPPO
  row within the spread of the runs (0-8 jammed subpulses per episode on most schedules; MPJ_1-4 mean reward
  0.98-1.00). It uses more carriers and hops than the paper's RPPO: FreqNum 3.0-4.6 against 2-4, HopNum 149-189 on SPJ
  against 127-150 and 16-44 on MPJ against 17-31. Neither is in the reward, so a zero-jam policy with more hops is not
  worse under eq. 10. See the gaps below for the SPJ carriers per pulse and the reward ceiling.
- **Memoryless PPO: MATCH on SPJ and on MPJ_3-4, DIVERGENT on MPJ_1-2.** Ours is jammed 76 and 112 subpulses on
  MPJ_1 and MPJ_2; the paper's is jammed 0 and 40, and its SJNR 3.13 dB on MPJ_1.
- **Random policy: DIVERGENT.** Ours reaches SJNR -3.1 to -0.9 dB and 32-65 jammed subpulses, the paper's -12.8 to -6.1
  dB and 55-100. HopNum and FreqNum are the same because they only count random action changes.
- **Random initial phase** (Table VI): the paper's row is for TWM-RPPO, ours for RPPO, so it is not graded. Both
  degrade strongly from the nominal setting; ours more on SPJ_4 (SJNR -3.95 dB against -0.46 dB).
- **Not run:** TWM-RPPO (the paper's Tables IV-VI, VIII rows and Figs. 5-9), Dyna-Q, KA-MBRL, BC and GAIL (Table VIII),
  the ablation of the world model (Tables IX-X), the learning-curve figures and the computational-cost table's latency.

Reduced-budget run through the shipped training script on two CPU cores (the full training set is a GPU job): MPJ_1,
seeds 0 and 1, 150 iterations of 128 episodes, 8 epochs. RPPO reaches reward 1.0 (no jammed subpulse, SJNR 3.13 dB)
by iteration 75 (the original GPU runs of the same seeds, by iteration 100); memoryless PPO stays at 0.35-0.69 validation reward
and is jammed in 87 and 111 subpulses. This only shows that the shipped scripts work and give the same behavior.

## What differs from the paper / known gaps
- **TWM-RPPO is not implemented** (tokenizer, block-causal Transformer, imagined rollouts with burn-in, the 20k-step
  warm-up). The paper's sample-efficiency claims (convergence 28.5 % and 48.7 % faster on MPJ_2 and MPJ_3, 21.2 % and
  46.2 % on SPJ_2 and SPJ_3) are not tested. Our RPPO and PPO get 3.3-16.4 million pulses per run against at most
  0.1 million in the paper's figures. The paper's own RPPO does not converge on MPJ_4 and SPJ_4 in its budget (its
  SJNR 1.57 dB with 8 jammed subpulses, and 2.13 dB with FreqNum 4); ours is trained until flat, so it is the better
  trained of the two on those cells (2.40 and 3.13 dB).
- **The simulator is a re-build from the paper's text, and two paper rows show it is not the authors' simulator.**
  (a) The memoryless PPO is jammed 76 and 112 subpulses per episode on MPJ_1 and MPJ_2 here; the paper's is 0 and 40.
  With the paper's fixed phase and its exact 3.13 dB on every unjammed pulse (flat SJNR), every unjammed pulse looks
  the same to a memoryless policy, so it must lose at least one pulse per jammer period and cannot reach 0 on
  MPJ_1. The authors' simulator must differ in a detail the text does not fix. (b) A uniformly random policy is
  jammed 64 subpulses on MPJ_3 here, which is the most a 3-of-6-channel barrage active on every transmit pulse can give
  (128 transmit subpulses x 3/6); the paper's random policy is jammed 99. Its SJNR is also far lower (-12.8 dB against
  -3.1 dB). The paper's jammer evidently covers more of the band or jams harder. Neither gap is resolved.
  `Task.rd = 1` selects the other reading of eq. 4 (echo and jamming scale with lambda = c / f_m, so the observed SJNR
  depends on the radar's carrier). It did not fix (a) in a one-seed, 300-iteration check at the paper setting
  (memoryless PPO jammed 64 120 64 76 on MPJ_1-4 against the paper's 0 40 64 72), and it moves the unjammed SJNR of
  RPPO to 3.24-3.35 dB on MPJ, away from the paper's exact 3.13 dB, so the flat reading (`rd = 0`) is the default
  and is used for every result. That check was run with the original implementation and is not repeated here.
- **Carriers and hops on SPJ.** The paper's RPPO uses 2 carriers per episode on SPJ_1-3 (FreqNum 2) and hops 127 times;
  ours uses 3.2-4.4 carriers per episode, 2.2-2.6 distinct carriers within a pulse (an I-T-T-T pulse needs 2) and hops
  149-189 times. The reward ceiling on SPJ is 0.75 (two carriers per pulse, no jamming; eq. 10 with our weights).
  RPPO reaches 0.75 on SPJ_4 in 5 of 5 runs and 0.73, 0.65, 0.60 on average on SPJ_1-3; 5 of 15 runs on SPJ_1-3 reach 0.75,
  and one SPJ_3 run (seed 3) is jammed 24 subpulses. Earlier runs of these three schedules stopped by the flat rule at
  400 iterations had settled on about 3 carriers per pulse (reward 0.60-0.68, hops 181-216); they were retrained for
  2,000 iterations without early stopping, and only those retrained runs are in `results/`. Memoryless PPO uses exactly 3 carriers per
  pulse on every SPJ schedule.
- **MPJ_1 and MPJ_3 are jammed 1.6 subpulses per episode on average** (in each, one run of five is jammed 8 subpulses),
  the paper's RPPO 0. MPJ_4 is jammed 4.8 (one run is jammed 24), the paper's 8.
- **PPO epochs: 8, not the paper's 20** (Table III). A one-seed epoch test on MPJ_4 (400 iterations of 128 x 64) gave
  validation reward 0.796 at 2 epochs, 1.000 from iteration 100 at 8 epochs and 1.000 from iteration 400 at 20
  epochs. It was run with the original implementation under the other echo reading and an earlier version of the
  simulator, so it justifies 8 only loosely. `--epochs` defaults to the paper's 20; every shipped result used 8.
- **Not printed in the paper and chosen here:** reward weights w_AJ = 1 and w_FA = 0.5 and threshold Gamma = 0 dB
  (any threshold between -5 and +3 dB gives the same rewards); the jammer's k (aggregate the latest run of consecutive
  I units, which reproduces Fig. 4) and memory M = 8 units; the barrage covers the intercepted center plus or minus 1
  channel (500 MHz over 200 MHz steps), ties go to the lowest center; pulse SJNR = mean of its subpulse SJNRs in dB;
  I_t = any subpulse jammed; the jam lands on the current pulse (Fig. 4); no jamming before the first intercept;
  noise set so that every unjammed subpulse is exactly 3.13 dB; jammed SJNR from J/S = 41.8 dB (Table I link budget with
  13 dB pulse-compression gain) diluted by the bandwidth ratio (SJ 0.5, BJ 0.02); encoder 128-128 tanh and LSTM 128
  (0.45 M parameters against 0.73 M in Table VII); 128 parallel episodes per iteration in 2 minibatches of whole
  episodes; Adam epsilon 1e-5; value targets scaled by 0.05.
- **Training stop rule:** RPPO on schedules 1-4 and 8 and PPO on all eight stop when validation reward moved less than
  0.005 over the last fifth of training, with at least 400 iterations (400 iterations for RPPO, 400-675 for PPO).
  RPPO on SPJ_1-3 runs 2,000 iterations. `scripts/train_all.sh` has the exact commands.
- **Evaluation:** greedy policy, one deterministic episode per run. The paper does not say whether its table values
  are greedy or sampled, nor over how many episodes or runs, so its single values carry unknown spread.
- **No trained networks are shipped.** The tables in `results/` were produced by `scripts/evaluate.py` from the 80
  trained networks (5 seeds x 8 schedules x RPPO and PPO) of the original implementation; the networks are not part
  of this folder. Re-training with `scripts/train_all.sh` gives similar but not bit-identical numbers: the training
  trajectories change at the last float bit with the number of runs vmapped together and with the device. The only
  training re-run through the shipped code is the reduced-budget MPJ_1 run above.

## Layout
- `src/env.py`: the radar-jammer simulator: Table II patterns, intercept memory, spot and barrage jamming rule, link
  budget, reward, the two echo readings.
- `src/agent.py`: RPPO and memoryless PPO networks, rollout, GAE, PPO loss, the vmapped training iteration, and the
  evaluation function with the paper's metrics.
- `src/tasks.py`: the paper setting of a schedule and the random-initial-phase sampler; validation and test seeds.
- `src/train.py`: training driver (all runs vmapped; flat-stop rule). Writes `runs/<tag>/train.json` and `params.pkl`.
- `src/eval.py`: evaluates checkpoints and the random policy; writes the per-run metrics.
- `scripts/train_rppo.py`, `scripts/evaluate.py`: command-line entry points of `src/train.py` and `src/eval.py`.
- `scripts/summarize_training.py`: iterations, pulses and final validation reward per run from the training logs.
- `scripts/report.py`: regenerates `results/table.md` from `results/`.
- `scripts/train_all.sh`: trains every RPPO and PPO run, evaluates them and rebuilds the table.
- `results/`: `eval_rppo.json`, `eval_ppo.json` (per run, paper setting), `eval_*_random_phase.json`, `eval_random.json`,
  `train_summary.json`, `check_*.json` (the reduced-budget run), `table.md`.

## Run it
From this folder with the root environment (`uv sync` at the repo root); set `JAX_PLATFORMS=cpu` on a machine without
a GPU. Outputs go to `runs/` (git-ignored).

    uv run python scripts/train_rppo.py --tag rppo_s0 --sched 0 --epochs 8 --flat_stop --min_iters 400   # 5 seeds, one schedule
    uv run python scripts/train_rppo.py --tag ppo_s0 --sched 0 --ff --epochs 8 --flat_stop --min_iters 400
    uv run python scripts/evaluate.py --ckpt runs/rppo_s0/params.pkl --out runs/eval_rppo_s0.json
    uv run python scripts/evaluate.py --random --n_tasks 500 --mean_only --out runs/eval_random.json   # seconds
    uv run python scripts/report.py                       # table from results/
    sh scripts/train_all.sh                               # everything; a GPU job (see the header of the script)

Cost: on one GPU a schedule (5 seeds at once) took 13-25 minutes for RPPO at 400 iterations, about 1.5 hours for the
2,000-iteration SPJ_1-3 runs and 9-21 minutes for PPO. On CPU one run is about 3 s per iteration per core (the
reduced run above, 2 runs x 150 iterations, took 16 minutes on one core for RPPO and 10 for PPO). Evaluation of all
checkpoints takes a few seconds; the random-phase evaluation and the random policy a few minutes.

## Tests
`python -m pytest -q` in this folder: 22 tests, all on CPU, about one minute, none skipped. `tests/test_env.py`
checks the simulator: a schedule-aware two-frequency evader (the behavior of the paper's Fig. 8) is never jammed on
any of the eight schedules and needs no more hops than the paper's TWM-RPPO HopNum; a constant carrier is
always jammed; barrage coverage of neighbor channels; SPJ intercept and jam inside one pulse; the MPJ_1 period; the
reward penalty for several carriers; exact 3.13 dB on unjammed pulses under the flat reading and carrier-dependent
SJNR under the other; a random phase breaks the fixed evader; action encoding. `tests/test_agent.py` checks the
parameter trees of RPPO and PPO, the parameter count scale against Table VII, GAE against a numpy loop, greedy rollout
determinism, that the memoryless policy ignores its history, that a training block changes the parameters and is
reproducible, the PPO clipped loss at ratio 1, the carrier counts, the evaluation outputs and the samplers.

## Checked against
There is no official code for this paper. The only oracle is the earlier, longer version of this code that trained the
networks. The shipped code was checked against it with numbers, not only by reading:
- Greedy evaluation of all 40 RPPO and all 40 PPO networks on the paper setting: reward, JamNum, SJNR and HopNum
  arrays (160 per method) are bit-identical between the original code and the shipped code on CPU.
- The uniform-random policy with the same key, all eight schedules: identical outputs.
- Training, six iterations of 16 episodes for three schedules and two seeds each (RPPO and PPO): the resulting
  parameters are bit-identical in 64-bit mode (largest difference 0.0). In 32-bit mode they differ by at most
  7.3e-7 (XLA compiles a smaller graph and rounds differently); the training returns and validation rewards are identical.
- The result files were first produced on GPU by the original code. Re-evaluating on CPU with the shipped code gives
  identical rewards, JamNum and HopNum; SJNR differs in the last float bit (at most 2.9e-6 dB).
- Every published number quoted above was read from the paper's PDF (Tables IV-VIII as rendered tables, Fig. 6-7
  axes).

