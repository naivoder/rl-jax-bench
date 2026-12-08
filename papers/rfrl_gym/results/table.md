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
