# Continual Deep Reinforcement Learning to Prevent Catastrophic Forgetting in Jamming Mitigation
Kemal Davaslioglu, Sastry Kompella, Tugba Erpek, Yalin E. Sagduyu, arXiv preprint 2024 (the first page prints no
venue). Paper: https://arxiv.org/abs/2410.10521 (v1). Official code: none released. The authors' simulator is ns-3 with
ns3-gym and their own jamming-pattern module; none of it is public. The environments here are rebuilt from the paper's
tables.

## What this is
A radio with four channels learns, by DQN, to pick a channel and a modulation-and-coding scheme in each slot so as
to avoid a jammer that cycles through a table of per-channel power levels. The paper shows that a DQN trained on
one jammer and then on the next forgets the first one (catastrophic forgetting), and that PackNet (freeze the
weights of earlier tasks, prune, fine-tune the freed weights) keeps it. This folder reimplements the three
environments (Env 1 sweep, Env 2 random-level table, Env 3 merged), the paper's DQN (6 fully connected layers of 256
units, AdamW) and its three continual-learning variants (No pretraining, Pretrained, PackNet), and reruns Scenario 1
(Fig. 1) and Tables IV, V and VI on CPU or GPU.

**Headline finding: at the paper's learning rate 0.01 our runs of the paper's network collapse, and only a smaller
rate reaches the paper's level.** See "Results" for the numbers.

## Results
Five seeds, the paper's budget (450 epochs in Scenario 1, 500 epochs per environment in the sequence
Env 1 -> Env 2 -> Env 3). An epoch is one game: it ends at game over (3 collisions in the last 10 slots) or after 100
slots. Tables IV and VI are the mean per-epoch reward over the 500 training epochs (epsilon-greedy). Table V is
the mean reward of the networks frozen at the end of Env 2, played greedily for 100 epochs on Env 1 under the
game-over rule; PackNet plays with the Env 1 mask. Verdict rule (fixed in `scripts/report.py`): MATCH within 0.05 of
the paper's number, CLOSE within the paper's own printed "+/-" of it, otherwise DIVERGENT. The paper's "+/-" is shown as
printed (it does not say whether it is a standard deviation); our uncertainty is the standard error over seeds.

| Quantity | Paper | lr 0.01 (the paper's rate): ours (mean ± SE, n seeds) | lr 1e-4: ours (mean ± SE, n seeds) | Verdict lr 0.01 | Verdict lr 1e-4 |
|---|---|---|---|---|---|
| Scenario 1 DQN success probability (Fig. 1) | > 0.95 (text) | 0.958 ± 0.005 (5) | 0.967 ± 0.001 (5) | MATCH | MATCH |
| Table IV (Env 2), No pretraining | 1.060 (± 0.230) | 1.215 ± 0.067 (5) | 1.537 ± 0.007 (5) | CLOSE | DIVERGENT |
| Table IV (Env 2), Pretrained | 1.070 (± 0.260) | 0.722 ± 0.264 (5) | 1.507 ± 0.009 (5) | DIVERGENT | DIVERGENT |
| Table IV (Env 2), PackNet | 1.120 (± 0.200) | 0.335 ± 0.022 (5) | 1.489 ± 0.003 (5) | DIVERGENT | DIVERGENT |
| Table V (Env 2 -> Env 1), No pretraining | 0.080 (± 0.226) | 0.053 ± 0.377 (5) | 0.216 ± 0.210 (5) | MATCH | CLOSE |
| Table V, Pretrained | 0.079 (± 0.451) | 1.078 ± 0.231 (5) | 0.851 ± 0.000 (5) | DIVERGENT | DIVERGENT |
| Table V, PackNet (Env 1 mask) | 0.829 (± 0.597) | 1.305 ± 0.284 (5) | 2.000 ± 0.000 (5) | CLOSE | DIVERGENT |
| Table VI (Env 3), No pretraining | 1.367 (± 0.179) | 1.392 ± 0.095 (5) | 1.600 ± 0.006 (5) | MATCH | DIVERGENT |
| Table VI, Pretrained | 1.365 (± 0.124) | 0.861 ± 0.288 (5) | 1.617 ± 0.004 (5) | DIVERGENT | DIVERGENT |
| Table VI, PackNet | 1.405 (± 0.101) | 0.536 ± 0.109 (5) | 1.544 ± 0.065 (5) | DIVERGENT | DIVERGENT |

Learning rates 1e-3 and 1e-5 are in `results/table.md`; at 1e-3 and 1e-4 the PackNet-versus-fine-tuning pattern of Table
V holds, at 1e-5 it holds with a milder forgetting.

What the numbers say, plainly:
- **At the paper's rate (0.01) our runs of the published network collapse.** After training, 95-100 % of the units in
  hidden layers 2-4 are never active on any snapshot (measured on the saved networks; the measurement script is not
  shipped). Pretrained and PackNet start from such a network and cannot relearn: Tables IV and VI are DIVERGENT for
  both (PackNet 0.335 and 0.536 against 1.12 and 1.405). No pretraining, which resets the network, is close (1.215
  against 1.06; 1.392 against 1.367). Table V at 0.01 does not show forgetting for Pretrained (1.078 against the
  paper's 0.079), because the collapsed network was already poor on Env 2.
- **At 1e-4 (and 1e-3) the network reaches the paper's qualitative picture but not its levels.** The three variants are
  level on Env 2 (Table IV about 1.5 each), fine-tuning forgets Env 1 (Table V at 1e-3: -0.119 and -0.343; at 1e-4 0.216
  and 0.851), PackNet with the Env 1 mask remembers it perfectly (2.000, the best possible per slot), and all variants
  reach a common level on Env 3. Our levels are higher than the paper's (about 1.5 against about 1.1 on Env 2; the best
  possible on Env 2 is 1.8 per slot), so the numeric verdicts at 1e-4 are DIVERGENT although the pattern agrees.
- **PackNet is not the best variant on Env 3 in our runs** (Table VI: 1.544 at 1e-4 and 1.151 at 1e-3, against about
  1.6 for the other two); with 50 % pruning per task it trains only a quarter of the weights on its third task.
- The learning rate 1e-4 is not the paper's; it was the best of {0.01, 1e-3, 1e-4, 1e-5} by the mean training reward over the
  Env 2 and Env 3 phases (0.84 at 0.01, 1.49 at 1e-3, 1.55 at 1e-4, 1.47 at 1e-5, averaged over the three variants),
  the rule does not look at the paper's numbers.

The numbers above come from the earlier, longer version of this code, trained on one GPU; the trained networks
(56 MB per rate) are not shipped. A re-run through the shipped scripts is a re-draw with the same seeds and
reproduces the same code path (see "Checked against"); `results/paper_lr<rate>.json` holds the per-rate output and
`scripts/report.py` regenerates `results/table.md` from them. The result files contain means, standard deviations over seeds and
per-epoch curves, not per-seed values.

Reduced-budget re-run through the shipped scripts (a check that they work; see `results/table.md`, last table):

Learning rate 1e-4, 100 epochs per environment and in Scenario 1 (a fifth of the paper's budget), 5 seeds, mean over seeds
(the mean over the 100 training epochs for Tables IV and VI), `results/check.json`; about 15 minutes on two CPU cores:

| Quantity | No pretraining | Pretrained | PackNet |
|---|---|---|---|
| Scenario 1 success probability | 0.946 | | |
| Table IV (Env 2) | 1.258 | 1.184 | 1.115 |
| Table V (Env 2 -> Env 1) | 0.739 | 0.746 | 2.000 |
| Table VI (Env 3) | 1.327 | 1.370 | 1.390 |

At this short budget the means are lower than the full-budget ones (the first epochs weigh more); PackNet with the Env 1
mask again earns the maximum 2.000 on Env 1 and fine-tuning does not.

## What differs from the paper / known gaps
- **Quantities the paper does not give**, with the value used and why: epoch = one game (the game-over rule is stated per
  epoch) with at most 100 slots; gamma 0.9 (the next table row is fully determined by the current snapshot, so any gamma works);
  epsilon 1 decaying by 0.995 per step to 0.1; replay 10,000, batch 64, target network copied every 200 updates, one
  update per slot, Huber loss; AdamW weight decay 0.01 (not printed); "6 layers" read as 5 hidden layers of 256 plus a linear
  output; PackNet prunes 50 % of the free weights of each layer per task (the paper allows 50 % or 75 %), zeroes the freed
  weights and trains them from zero on the next task, retrains the task's kept weights for 1,000 steps, freezes biases
  after task 1 and prunes the output layer too; the replay buffer is emptied at every task change; the jammer's phase
  at the start of an epoch is random.
- **Env 3 is a reading.** The paper says only that Env 3 "merges" Env 1 and Env 2. Here it is Env 1's four rows followed
  by Env 2's ten rows (period 14), which keeps the property that each snapshot identifies the next row.
- **Env 1 in the sequence uses 12 actions and the Table III reward** (full-power rows), as Sec. II-A describes Scenario
  3A; Scenario 1 uses four actions and a reward of +1 / -1.
- **Table V protocol.** The paper only says the networks are frozen. Table V here is greedy play for 100 epochs under the
  game-over rule; `results/paper_lr*.json` also holds the same evaluation with epsilon 0.1 (`eps0.1`). The paper's Table
  IV-VI "+/-" is not defined, so the verdicts compare means.
- **Learning rate.** See "Results": the paper's 0.01 collapses in our runs, and we cannot tell whether the paper's
  weight-decay setting (not printed) or other unprinted details avoid this.
- **Level of the numbers.** With a working learning rate our levels (about 1.5 on Env 2) exceed the paper's (about 1.1).
- **Not run.** SAC in Scenario 1 (Fig. 2); the paper uses DQN for every continual-learning result. The 75 % pruning
  option. Fig. 3 and Fig. 4 are reproduced only as per-epoch mean curves in `results/paper_lr*.json` (no plots shipped).
  Fig. 1's curve is stored; the roughly 0.93 plateau read off the figure is a reading, not a published number.
- **The runs behind the table were not made with the shipped scripts.** They used the earlier, longer version of this
  code on one GPU; the shipped code was checked to give identical results on a small job (below), but the full-budget
  re-run through `scripts/` was not done (it takes about 70 minutes per rate on two CPU cores).
- **Statistics.** n = 5 seeds. The standard error is computed from the stored standard deviation over seeds
  (sd / sqrt(n - 1)), because the result files hold summaries, not per-seed values.

## Layout
- `src/env.py`: the three jammer environments (Tables I and II, Env 3), Table III reward, collision rule, rollout and
  the game-over metric.
- `src/nets.py`: the 6-layer, 256-unit ReLU network.
- `src/dqn.py`: per-slot DQN training (replay, target network, epsilon-greedy), the three variants (No pretraining,
  Pretrained, PackNet with pruning, masks and retraining), the sequence runner, frozen-network evaluation.
- `scripts/run_paper.py`: Scenario 1 and the sequence Env 1 -> Env 2 -> Env 3, all variants and seeds vmapped; writes
  `paper.json` and `params.pkl` under `runs/`.
- `scripts/report.py`: builds `results/table.md` from `results/`.
- `scripts/train_all.sh`: the full reproduction at the four learning rates, then the table.
- `results/`: `paper_lr0.01.json`, `paper_lr1e-3.json`, `paper_lr1e-4.json`, `paper_lr1e-5.json` (full-budget runs),
  `check.json` (reduced-budget re-run), `table.md`.

## Run it
From this folder, with the root environment (`uv sync` at the repo root); `JAX_PLATFORMS=cpu` works.

    uv run python scripts/run_paper.py --lr 1e-4 --epochs 100 --s1_epochs 100 --seeds 5 --out runs/check   # about 15 min on two CPU cores
    uv run python scripts/run_paper.py --lr 0.01 --out runs/dqn_lr0.01                                    # the paper's budget
    uv run python scripts/report.py                                                                      # table from results/
    sh scripts/train_all.sh                                                                              # everything, four rates

At the paper's budget one rate takes about an hour on one GPU. On two CPU cores it is about 70 minutes per rate (the reduced run
above is one fifth of the epochs and took 15 minutes). Outputs go to `runs/` (git-ignored).

## Tests
`uv run pytest` (about 30 s on CPU, 15 tests, none skipped, no external data):
- `test_env.py`: Table III rewards and the collision threshold, Table II rows have four distinct levels, Env 3 is Env 1's rows
  then Env 2's, the Env 2 cycle and reward, the Env 1 sweep, a dodging policy earns 2.0 per slot on Env 1, the game-over metric.
- `test_dqn.py`: network shape, seed-stream labels, PackNet pruning fractions (50 % then 25 %) and masks, training leaves the
  weights of earlier tasks and the biases unchanged, AdamW's decoupled decay, a tiny three-variant sequence run, frozen
  evaluation.
- `test_report.py`: the report script builds the table from result files.

## Checked against
No official code exists. The shipped code was checked against the earlier, longer version of this code on a small job
(lr 1e-4, 2 seeds, Scenario 1 for 8 epochs, the three-variant sequence for 6 epochs per environment, Table V evaluation on 20
epochs at epsilon 0 and 0.1): 151 arrays (training logs, final parameters and replay buffers, the parameters after each task
including the PackNet masks, the evaluations), all bit-identical, on CPU in 64-bit and in 32-bit mode. The full-budget GPU
runs behind the table are not bit-reproducible on CPU.
The seed streams are keyed by integer labels (`SEQ_STREAM`, `S1_STREAM` in `src/dqn.py`) that are arbitrary but fixed, so
that the shipped code draws the same random numbers as the runs behind the table.
