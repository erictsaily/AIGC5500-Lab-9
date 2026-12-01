# Training an RL Agent
DQN, two ablations, REINFORCE and PPO written from scratch on CartPole, with the same budget and three seeds each.

## Setup
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Run
Open lab09.ipynb, select the python environment, ensure you have installed all the librearies, and run all the cells from top to bottom. Sections are organized under the headers.

## Hardware=
GPU: Tesla T4
Total: Time: _ seconds

## Prediction (written before running piece 3)
For each ablation: whether it hurts, roughly how much, what the Q-values will do, and why.

## Prediction
Without a target network, I expect the average final return to decrease by around 10–30 points because the bootstrap targets change with every update. I expect the Q-values to fluctuate more and potentially exceed 100.
Without a replay buffer, I expect the average final return to decrease by around 20–40 points because consecutive transitions are correlated and previous experiences cannot be reused. I also expect the Q-values to be less stable.

## Decision rule (written before looking at the table)
What I will count as a real difference between two configurations.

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

Policy gradient: every seed, wall-clock time.
Comparison: the full table, and which comparisons pass the decision rule.

## Conclusion
Which agent for which job, from my own figures, with the measurements that argue against each choice, and what these measurements do and do not establish.

## Known limitations
Anything you are aware of that does not work, or that you would improve with more time.