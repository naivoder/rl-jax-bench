# RFRL Gym: A Reinforcement Learning Testbed for Cognitive Radio Applications
Daniel Rosen, Illa Rochez, Caleb McIrvin, Joshua Lee, Kevin D'Alessandro, Max Wiecek, Nhan Hoang, Ramzy Saffarini,
Sam Philips, Vanessa Jones, Will Ivey, Zavier Harris-Smart, Zavion Harris-Smart, Zayden Chin, Amos Johnson, Alyse M.
Jones, William C. Headley, arXiv preprint 2023 (arXiv:2401.05406v1, eess.SP, 20 Dec 2023). Paper:
https://arxiv.org/abs/2401.05406. Official code: [vtnsiSDD/rfrl-gym](https://github.com/vtnsiSDD/rfrl-gym) (footnote 1
of the paper; the environment was checked against its commit `dd9aa13`).

## What this is
The paper presents the RFRL Gym, an OpenAI-Gym environment of the radio-frequency spectrum. A learning radio shares
10 channels with scripted entities (constant, fixed-hop, stochastic-hop, agile and jammer types), senses the spectrum
in detect or classify mode, and is rewarded either for finding free channels (dynamic spectrum access, DSA) or for
transmitting on a target entity's channel (jamming). The paper shows the environment with a tabular Q-learning agent
on four scenarios (S1-S4, its Table III): S1 is solved within five episodes, S2 (a hopper whose next channel is not a
function of the current observation) stays sub-optimal at 33 out of 100, S3 is solved, and S4 (an agile entity) stays
noisy. This folder reimplements the environment and the four scenarios in JAX and the paper's tabular Q-learner, and
reruns S1-S4.

The folder reproduces the testbed paper. The deep learners and one scenario come from its multi-agent follow-up
(Vangaru, Rosen, Green, Rodriguez, Wiecek, Johnson, Jones, Headley, arXiv:2410.21521v2, 2 Dec 2024; its code link is
https://github.com/vtnsi/rfrl-gym): its RLlib DQN and PPO, and its Scenario 2 (two agents jam a hopper through
channels 1-8). They appear as clearly labeled extra rows with their own reference line. Both papers were read from the
PDFs. The follow-up's numbers are the second table below; everything in the first table is from the testbed paper.

Scenario labels: S1-S4 are the testbed paper's Scenarios 1-4. MA2 is this folder's name for a single-agent version of
the follow-up's Scenario 2 (one of the two jammers).

## Results
Each number is the mean over 5 training seeds of the learning rate (for the tabular learner, the step size alpha) that
scored best on the training curves; the SE is over those seeds. A seed's number is the mean return of its final
policy over 1,000 fresh episodes of 100 steps (greedy for tabular Q and DQN, sampled for PPO). The maximum return is
100. Verdict rule (fixed in `scripts/report.py`): MATCH within 5 of the paper's number, CLOSE within 15. All numbers
below come from `scripts/train_all.sh`, rerun on 2 CPU cores (about 20 minutes of training); `results/table.md` is the
output of `scripts/report.py` on the files in `results/`.

Testbed paper (Rosen et al.), tabular Q-learning on its own scenarios:

| Quantity | Paper | This reproduction (mean ± SE, n seeds) | Verdict |
|---|---|---|---|
| S1, return of the greedy policy before the first training episode (Fig. 3) | about -75 (read off the figure) | -75.4 ± 2.0 (5) | MATCH |
| S1, first episode from which the greedy return stays 100 | within the first five episodes | 1.0 ± 0.0 (5), latest 1 | MATCH |
| S1 constant entity, jamming (Fig. 3), return after 100 episodes | 100, optimal | 100.0 ± 0.0 (5) | MATCH |
| S2 hopper 4,4,5, jamming (non-Markov), return after 100 episodes | 33, sub-optimal | 32.8 ± 0.2 (5) | MATCH |
| S3 three entities, DSA, detect, return after 100 episodes | optimal | 100.0 ± 0.0 (5) | MATCH |
| S4 as S3 plus Agile entity, classify (Fig. 7), return after 100 episodes | noisy, about 85-100 | 83.0 ± 0.4 (5) | CLOSE |

Extra rows, the follow-up paper's deep learners (this folder's JAX versions of its DQN and PPO), 32 iterations of 64 episodes = 2,048 training episodes per agent:

| Quantity | Reference | This reproduction (mean ± SE, n seeds) | Verdict |
|---|---|---|---|
| S1, DQN | none published | 100.0 ± 0.0 (5) | no reference |
| S1, PPO | none published | 98.0 ± 0.4 (5) | no reference |
| S2, DQN | 33, the testbed paper's tabular value (the follow-up did not run S2) | 34.0 ± 0.0 (5) | MATCH |
| S2, PPO | 33, the testbed paper's tabular value (the follow-up did not run S2) | 32.9 ± 0.2 (5) | MATCH |
| S3, DQN | none published | 100.0 ± 0.0 (5) | no reference |
| S3, PPO | none published | 91.5 ± 0.8 (5) | no reference |
| S4, DQN | none published | 96.2 ± 0.7 (5) | no reference |
| S4, PPO | none published | 85.1 ± 0.7 (5) | no reference |
| Follow-up Scenario 2, one jammer of the linear hopper, DQN | 93.0 per agent (186.0 of 200 for two agents, last 50 episodes of its Scenario 2) | 100.0 ± 0.0 (5) | CLOSE |
| Follow-up Scenario 2, one jammer of the linear hopper, PPO | 91.0 per agent (182.1 of 200 for two agents, last 50 episodes of its Scenario 2) | 91.0 ± 0.5 (5) | MATCH |
| Follow-up Scenario 2, one jammer of the linear hopper, tabular Q | none published | 100.0 ± 0.0 (5) | no reference |

Reference lines. Testbed paper: S1 "converge to an optimal policy quickly within the first five episodes" and the
plotted return of -75 at episode 0 and about 97-99 afterwards (Fig. 3; values read off the figure); S2 a sub-optimal
reward of 33 (100 x 1/3 + 0 x 2/3, Sec. IV-B); S3 "an optimal policy" (Sec. IV-C); S4 "noisy, non-stabilizing", plotted
between about 75 and 101 after the first twenty episodes (Fig. 7; read off the figure). Follow-up: the reference for
its Scenario 2 is the authors' released results file (`results_from_paper.json`, branch `marl-dev`, commit `9435b2d`):
the mean episode reward of the last 50 episodes is 185.98 for DQN and 182.08 for PPO, out of 200 for two agents;
halved here. The PDF itself shows these only as the curves of its Fig. 4 and says that DQN converged to an optimal
policy and later dropped. The follow-up has no S1-S4 numbers, so those deep-learner rows have no reference. The S2
reference of 33 is the testbed paper's tabular value, used here only as a benchmark for the deep learners.

Caveats:
- The paper's learning curves are not defined precisely. This reproduction plots the return of the greedy policy
  before each training episode (which reproduces the -75 at episode 0: an untrained agent with random tie-breaks
  scores about -73). The paper's S4 curve may be a training-episode curve with exploration, which would sit lower, so
  the S4 comparison is only approximate. The tabular S4 return is 83.0, just below the plotted range.
- Seed spread is larger than the SE suggests. An earlier run of the same logic with other seeds gave 85.0 for tabular
  S4, 97.6 for DQN on S4 and 89.5 for PPO on follow-up Scenario 2 (here 83.0, 96.2 and 91.0), so differences of one to
  two points between runs are not meaningful.
- DQN reaches 100 on the single-agent version of the follow-up's Scenario 2, seven points above the follow-up's
  93 per agent. The follow-up trains two agents at once with RLlib defaults that its PDF does not state; this
  is a simpler problem (see below).

## What differs from the paper / known gaps
- **Learner settings are ours where the paper is silent.** The testbed paper gives 10 channels, 100-step episodes, 100
  training episodes, epsilon-greedy exploration and MushroomRL, but not alpha, gamma or epsilon. Here epsilon is 0.1
  during training, gamma 0.9, alpha is chosen from {0.1, 0.3, 0.5}, Q starts at 0 and ties break at random. The state is
  a hash of the observation vector into 65,536 slots. The learning rate is chosen on the training curves
  (mean greedy return of the last 20 episodes), not on separate validation episodes.
- **Scenario details the paper does not state.** S1's constant entity is on channel 3. The S3 and S4 hopper visits the
  channels in the order 3,6,8,1,4,2,5,7,0,9 ("moving through all channels non-sequentially"), the constant entity of
  S3/S4 is on channel 5 (the paper's text), the stochastic hopper uses channels 0 and 9
  with equal weights, and the agile entity starts on a uniformly drawn channel. The S2 pattern 4,4,5 follows the text
  (two steps on channel 4, one on channel 5). The authors' repository does not contain the single-agent paper's
  scenario files.
- **Deep learners are not RLlib.** The follow-up's PDF gives no network sizes or learning rates. Here: DQN with a
  256-256 ReLU MLP, dueling head, double-Q target, Huber loss, uniform replay of whole episodes (2,048 episodes),
  16 episodes x 100 steps per gradient step, 8 gradient steps per 64 collected episodes, hard target copy every 100
  gradient steps, epsilon 1 to 0.02 over the first fifth, gamma 0.99; PPO with separate 256-256 tanh policy and value
  networks, GAE(0.99, 0.95), clip 0.2, 4 epochs x 4 minibatches, entropy 0.01; Adam, gradient-norm clip 10. The
  budget is 2,048 training episodes (32 iterations of 64); the follow-up trained 1,500-4,000 episodes. The network input
  is the one-hot occupancy or label of each channel, a channel-valid mask and the radio's own mission settings (reward
  mode, observation mode, target label), padded to 16 channels and 6 entities.
- **MA2 is a single-agent stand-in.** Only one of the follow-up's two jammers is simulated, in classify mode (the
  follow-up has one detect and one classify agent), so there is no second learner on the channels. The reference is
  per agent, halved from the two-agent sum.
- **Not implemented:** the reward dampening of the paper's Eq. 3 (the authors' code does not have it, and all four
  published scenarios use "No"), the IQ environment, rendering and GUI, hardware interfaces, the follow-up's
  multi-agent environment, its other scenarios (1, 3, 4, 5) and its APPO and IMPALA learners, and the Stable-Baselines
  agents the testbed paper mentions.
- **Verdicts on S4 and MA2 are CLOSE, not MATCH.** See the caveats above.

## Layout
- `src/env.py`: the single-agent environment as arrays (entity types, on/off cycles, start/stop, detect and classify
  observations, DSA and jamming rewards), vmappable over scenarios.
- `src/scenarios.py`: scenarios S1-S4 and MA2 as dicts in the authors' JSON format, and a test-only scenario that uses
  every entity type.
- `src/tabular.py`: the paper's tabular Q-learner.
- `src/agents.py`: the follow-up's DQN and PPO in JAX (vmapped over seeds and learning rates), the shared rollout.
- `src/train.py`: training driver for all three learners; writes `runs/<tag>/curve.json` and `params.pkl`.
- `src/eval.py`: 1,000-episode evaluation of trained agents, learning-rate choice.
- `scripts/train_agents.py`, `scripts/evaluate_agents.py`: command-line wrappers of the two above.
- `scripts/train_all.sh`: everything, then the table. `scripts/report.py`: table from `results/`.
- `scripts/official/setup.sh`: fetches the authors' repository; `scripts/official/oracle.py`: drives its environment
  with scripted random numbers for the differential test.
- `results/`: `eval_<algo>_<scenario>.json` (per-seed mean return, transmit, success and failure rates),
  `curve_<algo>_<scenario>.json` (training curves; the tabular ones hold the greedy return before every episode) and
  `table.md`.

## Run it
From this folder, with the root environment (`uv sync` at the repo root); `JAX_PLATFORMS=cpu` is enough.

    uv run python scripts/train_agents.py --algo tabq --scenario S2       # ~5 s per scenario: 3 alphas x 5 seeds
    uv run python scripts/train_agents.py --algo dqn --scenario S2        # ~1 min on 2 CPU cores (15 agents)
    uv run python scripts/train_agents.py --algo ppo --scenario S2        # ~2 min on 2 CPU cores
    uv run python scripts/evaluate_agents.py                              # every folder under runs/
    uv run python scripts/report.py                                       # table from results/
    sh scripts/train_all.sh                                               # all of it, about 20 min on 2 CPU cores

Outputs go to `runs/` (git-ignored; `RUNS_DIR` overrides it). `scripts/report.py runs/results` reads the copies that
`train_all.sh` makes. Seeds derive from the run tag, so the same tag gives the same agents.

## Tests
`uv run pytest` (about 1 minute on CPU, 14 tests without the oracle):
- `test_env.py`: rewards in {-1, +1}, nothing on padded channels, a constant target is jammed by staying on its
  channel (100), silence earns 0, the S2 hopper repeats 4,4,5, detect and classify observations.
- `test_features.py`: the mission settings and the target label reach the deep learners' input.
- `test_learners.py`: tabular Q reaches 100 on S1 from the second episode and stops near 33 on S2; DQN and PPO train
  and evaluate end to end on a tiny budget.
- `test_oracle.py` (24 cases): needs the authors' repository, so it is skipped until `sh scripts/official/setup.sh`
  has run (set `OFFICIAL_ROOT` to use another location). It runs the authors' environment and this one on the same
  scenarios, actions and random numbers (S1-S4, MA2, and three scenarios that cover every entity type, both jammer
  modes, on/off cycles and start/stop) and requires identical occupancy, observation integers and rewards at every step.

## Checked against
The authors' repository, `vtnsiSDD/rfrl-gym`, branch `master`, commit `dd9aa132ff12a05ff3d936fdf551a022c17bde9c`
(13 Jan 2025, later than the paper's v1), run unmodified except that PyQt6 and the renderers are stubbed. The
oracle test passes: 24 of 24 cases match step for step. The authors' repository ships no learning code for the testbed
paper, so no learner has an oracle. `setup.sh` is untested in this form; the oracle test was run on a local copy of the
same commit. The follow-up's Scenario 2 file (`scenarios/test_scenario_marl_8.json`) and its results file are on the
branch `marl-dev` (commit `9435b2d`), which is not needed to run anything here.
