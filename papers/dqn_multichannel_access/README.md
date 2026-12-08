# Deep Reinforcement Learning for Dynamic Multichannel Access in Wireless Networks
Shangxing Wang, Hanpeng Liu, Pedro Henrique Gomes, Bhaskar Krishnamachari, arXiv preprint 2018 (extended version of
their ICNC conference paper). Paper: https://arxiv.org/abs/1802.06958 (v1). Official code: none released for the
learner. The authors' repository
[ANRGUSC/MultichannelDQN-channelModel](https://github.com/ANRGUSC/MultichannelDQN-channelModel) (commit `a59051d`)
holds only the channel-model settings and the real data trace; the settings are transcribed in `src/env.py`.

## What this is
A user with N = 16 channels picks one channel per slot, sees only whether that channel was good (+1) or bad (-1), and
must learn to follow a hidden Markov channel process without knowing its statistics. The paper trains a DQN (last 16
observations in, 16 Q-values out) and reports that it reaches the optimal policy on fixed-pattern channel switching
(Theorem 1 gives the optimum in closed form), comes very close to the Myopic policy on perfectly correlated channels,
and beats a Whittle-index heuristic and a random policy on a real 802.15.4 trace. This folder reimplements the channel
models of the paper's settings, the paper's DQN with its Table I recipe (double-Q target, replay, epsilon-greedy),
the known-model reference policy (Theorem 1 / Myopic), and the evaluation. It reruns four of the paper's fixed
settings and the real-trace comparison on CPU.

Labels used here: VII-B, VII-C, VII-D, VIII-A name the paper's sections; the setting keys in
`env.paper_settings()` follow them (`VIIB_rr_p0.9` is round robin at p = 0.9, `VIIC_arb5` the fifth arbitrary order,
`VIID_arb_g4` four good channels per subset, `VIIIA_neg1` two sets of 8 perfectly anti-correlated channels, the fifth case of Fig. 9).

## Results
Rows 1-4: the DQN is trained on one setting and frozen, then run greedily on 16 fresh worlds of 1000 slots from a
random initial state. The mean is over 5 training seeds; the SE is over those seeds only (the 16 test worlds are
shared by all policies). Reference policy: the model-knowing belief-myopic policy on the same worlds. On disjoint
subsets it is Theorem 1's optimal policy; on correlated channels it is the paper's Myopic policy. It starts from a
uniform belief, which is why it earns 0.786 and not exactly the stationary 2p - 1 = 0.8.

| Quantity (mean reward per slot) | Paper | This reproduction (mean ± SE, n seeds) | Reference policy (random policy) | Verdict |
|---|---|---|---|---|
| VII-B round robin, p = 0.9 (Fig. 4) | same as the optimal policy (Theorem 1: 0.8 per slot) | 0.784 ± 0.0002 (5) | 0.786 (-0.876) | MATCH |
| VII-C arbitrary order 5, p = 0.9 (Fig. 6) | same as the optimal policy | 0.781 ± 0.0027 (5) | 0.780 (-0.877) | MATCH |
| VII-D 4 good channels per subset, arbitrary order, p = 0.9 (Fig. 8) | same as the optimal policy | 0.798 ± 0.0002 (5) | 0.798 (-0.502) | MATCH |
| VIII-A two sets of 8 channels, rho = -1 (Fig. 9, x-axis 4) | "very close to the Myopic policy" | 0.599 ± 0.0034 (5) | 0.605 (0.002) | MATCH (gap 0.006) |
| Table II real trace, DQN (accumulated discounted reward) | 0.9473 | -4.67 / -0.24 (as stored / inverted reading, 5) | | DIVERGENT |
| Table II real trace, random policy | -2.1697 | -8.32 / -6.21 (5) | | DIVERGENT |
| Table II real trace, Whittle index | 0.7673 | not implemented | | NOT RUN |

Re-run through the shipped scripts on 2 CPU cores (600 iterations instead of 3000, learning rate 1e-3 only, 5 seeds,
about 18 minutes per setting; same evaluation worlds). Training stops before the validation reward is fully flat:

| Setting | Re-run, mean reward per slot (mean ± SE, 5) | Reference policy | Full-budget row above |
|---|---|---|---|
| VII-B round robin, p = 0.9 | 0.778 ± 0.0020 | 0.786 | 0.784 |
| VII-D 4 good channels, arbitrary order | 0.798 ± 0.0003 | 0.798 | 0.798 |

`results/table.md` is the output of `scripts/report.py` (the tables above, from the files in `results/`; the re-run is
`results/eval_rerun.json`). The trace rows use
a discounted metric (mean over start slots of the gamma = 0.9 discounted sum over the next 100 slots, about ten times
the per-slot mean); the paper does not define its "accumulated discounted reward" precisely, and its random-policy
value (-2.17) is not reproduced under either reading of the trace file (see below). The DQN beats the random policy on
the trace under both readings, but its level is far below the paper's 0.947 (it is negative). Per-seed training spread
on the trace is large (inverted reading: per-slot means from -0.07 to +0.05), so the DQN row is ±0.05 per slot.

Rows 1-4 were trained for 3000 iterations (49.2M slots) at the learning rate chosen on validation worlds of the same
setting (see below); the trained networks are not shipped (5.7 MB per setting), `results/eval_settings.json` holds the
frozen-network evaluation, and `results/train_summary.json` the validation reward per learning rate. The evaluation
was re-run on CPU from the saved networks; the training runs themselves used a GPU.

## What differs from the paper / known gaps
- **Only 4 of the paper's 27 fixed settings were trained** (VII-B at p = 0.9 only; Fig. 4 has five values of p, Fig. 6
  eight orders, Fig. 8 eight cases, Fig. 9 six cases). The other settings are in `env.paper_settings()` and
  `scripts/train_dqn.py --setting <key>` runs them, but they were not run. Fig. 10 (Q-values), Sec. IX (adaptive
  DQN, Fig. 13) and Sec. X (multi-user) are not implemented.
- **Training recipe is not the paper's per-slot one.** The paper (Table I) takes a minibatch of 32 transitions from a
  1,000,000-transition replay, epsilon fixed at 0.1, Adam at 1e-4. Here, each iteration plays 128 whole trials of 128
  slots (replay of 8192 trials = 1,048,576 transitions), then takes 2 Adam steps on 128 stored trials (16,384
  transitions per step); epsilon is annealed linearly from 1 to 0.1 over the first 300 iterations, then fixed at 0.1; the
  target network is a hard copy every 200 gradient steps (the paper gives no copy period); gradients are clipped to
  global norm 10; 3000 iterations. The paper does not state its training length.
- **Learning rate.** The paper's rate is 1e-4 (Sec. VII; 1e-5 for the re-tuned network of Sec. VIII). Here the rate was
  picked from {1e-5, 1e-4, 1e-3} by the greedy validation reward on the setting itself (last fifth of training); 1e-3 was
  chosen for all four settings. The 1e-4 validation rewards are close (VII-B 0.662 vs 0.676, VII-C 0.665 vs 0.679,
  VII-D 0.780 vs 0.780, VIII-A 0.5995 vs 0.6006), but the 1e-4 networks were not evaluated on the 1000-slot test.
- **Network.** The Sec. VII network (2 x 200 ReLU) is used for every row, including the correlated setting VIII-A,
  where the paper re-tuned to 3 x 50 units with lr 1e-5 (footnote 4 says the Sec. VII network "does not perform
  well" there). Here it matches the Myopic policy anyway (0.599 against 0.605).
- **Metric and reference.** Reported as mean reward per slot over 1000 slots. The paper's figures show the average
  discounted reward; its plotted values were not read, only the text claims ("same optimal performance", "very close
  to the Myopic policy") and the Theorem 1 value. The reference policy is computed here, not read from the paper. The
  paper's Whittle-index baseline (MLE of per-channel transition matrices from 10,000 slots) is not implemented.
- **Real trace (Table II) is DIVERGENT.** The paper keeps the 8 channels left after dropping the 8 "significantly
  better" ones but does not name them; here the 8 with the highest good rate are dropped. The trace file has no
  legend; reading 1 as good gives a random-policy discounted reward of -8.3, reading 1 as bad gives -6.2, against the
  paper's -2.17 (in neither case equal; the paper's normalization of "accumulated discounted reward" is unknown). The
  DQN here is trained online on the first 60 % of the slots (20 passes, one gradient step per slot, Table I recipe,
  epsilon 0.1) and run greedily on the last 40 %; the paper trains and evaluates on the same trace.
- **Seeds and uncertainty.** n = 5 training seeds, one evaluation world set. The tiny SE on VII-B and VII-D reflects
  that all five networks learn the same policy; the 16 test worlds contribute no variance to the SE.
- **Code revision.** The four training runs came from an earlier revision of `src/train.py` whose exploration schedule
  annealed epsilon over the first 10 % of the run (= 300 iterations at 3000 iterations). The shipped default
  `--eps_iters 300` is the same schedule; the runs' own records do not store the value. For this learner the only
  later change is that the schedule is given in iterations instead of as a fraction of the run. Training on a GPU
  is not bit-reproducible on CPU.

## Layout
- `src/env.py`: channel models (TABLE fixed-pattern switching, CORR perfectly correlated channels), the 27 fixed
  settings of the paper (`paper_settings`), the known-model belief-myopic reference policy, the observation vector.
- `src/agents.py`: the 2 x 200 ReLU Q-network, the 16-slot window features, epsilon-greedy / random / reference
  rollouts.
- `src/train.py`: double-DQN training with whole-trial replay on one fixed setting (vmapped over seeds and learning
  rates), validation curve, parameter file.
- `src/eval.py`: frozen-network evaluation on shared worlds next to the reference and random policies.
- `src/realtrace.py`: the real-data trace (loading, online DQN training, rollout, discounted metric).
- `scripts/train_dqn.py`, `scripts/eval_settings.py`, `scripts/summarize_training.py`, `scripts/trace_table.py`,
  `scripts/report.py`: command-line drivers; `scripts/train_all.sh` runs the reproduction end to end.
- `scripts/official/setup.sh`: fetches the authors' channel-model repository and the trace.
- `results/`: `eval_settings.json`, `eval_rerun.json`, `train_summary.json`, `trace_table.json`, `table.md`.

## Run it
From this folder, with the root environment (`uv sync` at the repo root); `JAX_PLATFORMS=cpu` works.

    uv run python scripts/train_dqn.py --setting VIID_arb_g4 --lrs 1e-3 --seeds 5 --iters 600 --tag dqn_VIID_arb_g4
    uv run python scripts/eval_settings.py --settings VIID_arb_g4        # reads runs/, writes runs/eval_settings.json
    sh scripts/official/setup.sh && uv run python scripts/trace_table.py   # trace table, about 15 min on 2 CPU cores
    uv run python scripts/report.py                                        # table from results/
    sh scripts/train_all.sh                                                # everything above at the full budget

One CPU core trains about 0.2 s per iteration per seed, so the full budget (3000 iterations, 5 seeds, one rate) is
roughly an hour per setting on a core; with the three learning rates it is a GPU job (20-30 minutes per setting).
Outputs go to `runs/` (git-ignored). `setup.sh` was written but not run in this folder.

## Tests
`uv run pytest` (about 1 min on CPU, 14 tests, no external data, none skipped):
- `test_env.py`: transition rate of the table chain, channel masks of the settings from the authors' file, Theorem 1's
  Algorithm 1 earns 2p - 1 and Algorithm 2 earns 1 - 2p per slot, correlated channels copy or complement their
  independent channel, the reference policy reaches the Theorem 1 value at p = 0.9 and 0.75, observation windows
  agree between the training features and the rollout, network shapes.
- `test_train_eval.py`: rollout reproducibility, a tiny end-to-end training + evaluation run, evaluation world keys,
  the real-trace pipeline on a synthetic trace.

## Checked against
No official learning code exists. The shipped code was checked for exact agreement against the original, unrefactored
implementation of the same logic, at the same seeds on CPU: rollouts (epsilon-greedy, random and reference policies) on
seven settings, a short vmapped training run on two settings (final parameters, target parameters, replay buffers,
losses, validation rewards), and the real-trace training and rollouts (a 20-epoch trace training of two seeds and a
3-epoch one): 106 arrays, all bit-identical. The four trained networks' evaluation (per-seed means) was identical to
the original evaluation to the last bit; the reference policy's mean differed by up to 1.3e-4 (VII-B) and the random
policy's by 3e-7, from float32 tie-breaking and summation order in a differently compiled program.
The authors' repository supplies the settings (transcribed and unit-tested) and the trace.
