# Training an RL Agent
DQN, two ablations, REINFORCE and PPO written from scratch on CartPole, with the same budget and three seeds each.

## Setup
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Run
Open lab09.ipynb, select the python environment, ensure you have installed all the librearies, and run all the cells from top to bottom. Sections are organized under the headers.

## Hardware
GPU: Tesla T4
Total: Time: 672.52 seconds

## Prediction (written before running piece 3)
For each ablation: whether it hurts, roughly how much, what the Q-values will do, and why.

## Prediction
Without a target network, I expect the average final return to decrease by around 10–30 points because the bootstrap targets change with every update. I expect the Q-values to fluctuate more and potentially exceed 100.
Without a replay buffer, I expect the average final return to decrease by around 20–40 points because consecutive transitions are correlated and previous experiences cannot be reused. I also expect the Q-values to be less stable.

## Decision rule (written before looking at the table)
I will consider a difference between two configurations real if their per-seed ranges do not overlap. If the they do, there is not enough evidence to establish a difference. Runs that never reach 150 are treated as infinity when comparing steps to 150.

## Results
### Checks
**Bootstrap cases:** Terminal = 1.0, non-terminal = 7.3, and truncated = 7.3. Non-terminal and truncated transitions must bootstrap. Bootstrapping after termination would overestimate Q-values, while not bootstrapping after truncation would underestimate them.

**Huber loss:**
| Error | Implemented | Formula | PyTorch |
|---:|---:|---:|---:|
| 0.5 | 0.125 | 0.125 | 0.125 |
| 3 | 2.5 | 2.5 | 2.5 |
| -3 | 2.5 | 2.5 | 2.5 |

**Fixed point:** With a target network, the Q-value reached 9.980941. Without a target network, it reached 9.999994. Both converged close to the true value of 10. Removing the target network did not cause instability in this simple experiment.

**Clipped objective:** The calculated objectives were [1.2, -1.3, 0.7, -0.8], matching the hand calculations.

**Return-to-go:** The expected returns are [1.75, 1.5, 1.0].

### DQN:
| Seed | Final return | Steps to 150 |
|---:|---:|---:|
| 0 | 94.3810 | 12000 |
| 1 | 58.9143 | 10000 |
| 2 | 29.5278 | 7000 |

### Ablations
| Configuration | Seed | Final return | Steps to 150 | Max absolute Q |
|---|---:|---:|---:|---:|
| DQN | 0 | 94.3810 | 12000 | 60.0559 |
| DQN | 1 | 58.9143 | 10000 | 66.2031 |
| DQN | 2 | 29.5278 | 7000 | 59.4607 |
| No target | 0 | 9.6298 | Never | 9.108151e+07 |
| No target | 1 | 9.6298 | Never | 7.336198e+07 |
| No target | 2 | 9.6058 | Never | 6.338307e+07 |
| No replay | 0 | 9.6425 | Never | 539.8645 |
| No replay | 1 | 9.6154 | Never | 468.7554 |
| No replay | 2 | 9.6473 | Never | 405.0219 |
| Small replay | 0 | 131.8000 | 13000 | 56.5119 |
| Small replay | 1 | 179.3636 | 7000 | 56.7786 |
| Small replay | 2 | 135.2143 | Never | 56.1714 |

**No target network:** Performance decreased as predicted. None of the seeds reached 150, and the Q-values greatly exceeded the bound of 100, showing unstable learning.

**No replay buffer:** Performance also decreased as predicted. None of the seeds reached 150, and the Q-values exceeded 100.

**Small replay buffer:** A smaller buffer improved the final return for all three seeds and kept Q-values below 100. However, this does not tell us whether random sampling or experience reuse is more important, since the smaller buffer still uses both. Removing replay also reduced the number of training updates.

![Q-value measurements](results/q_values.png)

### Policy gradient
| Configuration | Seed | Final return | Steps to 150 | Training seconds |
|---|---:|---:|---:|---:|
| REINFORCE | 0 | 187.5455 | 14500 | 8.5553 |
| REINFORCE | 1 | 198.6000 | 12500 | 6.3441 |
| REINFORCE | 2 | 163.4167 | 10000 | 12.5912 |
| PPO | 0 | 167.5000 | 12000 | 16.1817 |
| PPO | 1 | 193.5000 | 13000 | 14.0388 |
| PPO | 2 | 131.6000 | 10000 | 14.0198 |

Both REINFORCE and PPO reached 150 for all three seeds. REINFORCE achieved higher final returns for every seed and took less time to train. However, their final return and steps-to-150 ranges overlap, so there is not enough evidence to establish a difference in these measurements. Their training time ranges do not overlap, meaning REINFORCE was faster under the decision rule.

### Comparison: the full table, and which comparisons pass the decision rule.
## Comparison:
| Configuration 1 | Configuration 2 | Final return | Steps to 150 | Training time |
|---|---|---|---|---|
| DQN | No target | DQN | DQN | No difference |
| DQN | No replay | DQN | DQN | No replay |
| DQN | Small replay | Small replay | No difference | Small replay |
| DQN | REINFORCE | REINFORCE | No difference | REINFORCE |
| DQN | PPO | PPO | No difference | PPO |
| No target | No replay | No difference | No difference | No replay |
| No target | Small replay | Small replay | No difference | Small replay |
| No target | REINFORCE | REINFORCE | REINFORCE | REINFORCE |
| No target | PPO | PPO | PPO | PPO |
| No replay | Small replay | Small replay | No difference | No replay |
| No replay | REINFORCE | REINFORCE | REINFORCE | No replay |
| No replay | PPO | PPO | PPO | No replay |
| Small replay | REINFORCE | No difference | No difference | REINFORCE |
| Small replay | PPO | No difference | No difference | PPO |
| REINFORCE | PPO | No difference | No difference | REINFORCE |

Each cell shows the configuration that performed better according to the decision rule. "No difference" means the ranges overlap and there is insufficient evidence to establish a difference.

**Final return:** Small replay, REINFORCE, and PPO performed better than standard DQN and both removal ablations. Standard DQN also performed better than both removal ablations. All other comparisons failed the decision rule.

**Steps to 150:** Standard DQN, REINFORCE, and PPO performed better than no target and no replay. All other comparisons failed the decision rule.

**Training time:** No replay was the fastest, followed by REINFORCE, PPO, and small replay. All training time comparisons passed the decision rule except standard DQN versus no target.

![Learning curves of all agents](results/all_learning_curves.png)

## Conclusion
I would choose DQN with a small replay buffer for value-based learning because it performed better than standard DQN and kept Q-values below 100. However, one seed never reached 150.

I would choose REINFORCE for fast training because it achieved high final returns and trained faster than PPO. However, their final return ranges overlap.

I would choose PPO when controlled policy updates are important. All three seeds reached 150, but it was slower than REINFORCE and did not show a clear performance improvement.

Removing the target network or replay buffer reduced performance and caused Q-values to exceed 100, showing their importance in this experiment.

These results show which agents performed better on CartPole under the same step budget. However, with only three seeds, one small task, small networks, and fixed hyperparameters, we cannot conclude that one agent is better for all reinforcement learning tasks.

## Known limitations
Standard DQN did not maintain high returns by the end of training, and both removal ablations failed to learn effectively. Removing replay also reduced the number of training updates, making it difficult to isolate the effects of replay.

With more time, I would test more seeds, different replay buffer sizes, longer training budgets, and different hyperparameters. I would also test the agents on more complex environments to see whether the results generalize beyond CartPole.