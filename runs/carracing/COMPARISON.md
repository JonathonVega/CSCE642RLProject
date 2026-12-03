# CarRacing held-out comparison

Frozen best-validation policies evaluated on tracks 20000–20029. Three independent training seeds per algorithm; 30 episodes per seed and limit. These results are separate from the earlier validation-track diagnostics.

| Algorithm | Episode limit | Mean return | SD across three seed means | Completed laps | Mean coverage |
|---|---:|---:|---:|---:|---:|
| NEAT | 1000 | 267.53 | 124.98 | 0/90 | 36.8% |
| NEAT | 2500 | 249.50 | 258.06 | 4/90 | 49.6% |
| DQN baseline | 1000 | 83.97 | 58.90 | 0/90 | 18.4% |
| DQN baseline | 2500 | -64.87 | 56.97 | 0/90 | 18.5% |
| DQN tuned | 1000 | 88.45 | 44.00 | 0/90 | 18.8% |
| DQN tuned | 2500 | -20.43 | 67.87 | 0/90 | 23.0% |
| PPO | 1000 | 8.16 | 6.48 | 0/90 | 11.0% |
| PPO | 2500 | -126.44 | 18.79 | 0/90 | 11.3% |

## Individual runs

| Algorithm | Seed | Actual training steps | Validation steps | Return at 1,000 | Return at 2,500 | Laps at 2,500 |
|---|---:|---:|---:|---:|---:|---:|
| NEAT | 0 | 259,377 | 109,360 | 341.10 | 490.74 | 4/30 |
| NEAT | 1 | 260,114 | 109,244 | 338.25 | 280.37 | 0/30 |
| NEAT | 2 | 260,384 | 108,673 | 123.23 | -22.61 | 0/30 |
| DQN baseline | 0 | 252,000 | 104,013 | 100.23 | -49.77 | 0/30 |
| DQN baseline | 1 | 252,000 | 103,508 | 18.64 | -127.86 | 0/30 |
| DQN baseline | 2 | 252,000 | 105,000 | 133.03 | -16.97 | 0/30 |
| DQN tuned | 0 | 251,183 | 99,825 | 138.81 | -10.85 | 0/30 |
| DQN tuned | 1 | 250,975 | 100,083 | 57.41 | -92.59 | 0/30 |
| DQN tuned | 2 | 252,000 | 102,714 | 69.14 | 42.14 | 0/30 |
| PPO | 0 | 251,505 | 105,000 | 15.54 | -123.26 | 0/30 |
| PPO | 1 | 251,469 | 105,000 | 5.56 | -109.44 | 0/30 |
| PPO | 2 | 251,397 | 105,000 | 3.38 | -146.62 | 0/30 |

## Interpretation and limits

- Training target was 250,000 interactions; actual counts differ because complete generations/rounds were evaluated. Validation interactions are reported separately.
- Return depends on the episode limit. Compare algorithms within each limit, not across limits as evidence of learning.
- SD is the sample standard deviation of three training-seed means, not the episode-level SD or a confidence interval. The 90 episodes do not constitute 90 independently trained agents.
- Tuned DQN is separate from baseline DQN. PPO tuning selected its original configuration; its existing baseline runs are reused, not counted as additional independent evidence.
- Hyperparameter tuning and development effort were not identical across algorithms. Report that limitation; these results do not establish universal algorithm superiority.
- NEAT evaluations used the original saved checkpoints without training or test-based selection. Their provenance files include checkpoint hashes.
- Gymnasium version is 1.2.3 for these runs. NumPy and learning-library versions differ between computers and are recorded in each training run.json.

Machine-readable per-seed results: [comparison_summary.json](comparison_summary.json).
