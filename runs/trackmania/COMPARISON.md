# Trackmania comparison

Frozen best-validation policies on the same tmrl-train map and reference reward path. Three independent training seeds, five evaluation attempts per seed at each limit.

| Algorithm | Mean return at 1,000 steps | SD across seed means | Laps at 2,500 steps | Mean return at 2,500 steps |
|---|---:|---:|---:|---:|
| NEAT | 91.52 | 29.35 | 0/15 | 165.99 |
| DQN | 152.16 | 39.13 | 8/15 | 283.20 |
| PPO | 91.98 | 23.59 | 0/15 | 131.87 |

## Per-seed results

| Algorithm | Seed | Training steps | Validation steps | Return at 1,000 | Return at 2,500 | Laps at 2,500 |
|---|---:|---:|---:|---:|---:|---:|
| NEAT | 0 | 251,095 | 110,649 | 83.41 | 130.26 | 0/5 |
| NEAT | 1 | 250,926 | 99,774 | 67.08 | 173.81 | 0/5 |
| NEAT | 2 | 251,564 | 150,761 | 124.07 | 193.89 | 0/5 |
| DQN | 0 | 250,676 | 38,977 | 144.64 | 244.77 | 2/5 |
| DQN | 1 | 253,988 | 40,558 | 117.34 | 282.54 | 3/5 |
| DQN | 2 | 251,113 | 44,758 | 194.50 | 322.28 | 3/5 |
| PPO | 0 | 253,417 | 52,217 | 99.05 | 123.15 | 0/5 |
| PPO | 1 | 250,118 | 52,339 | 65.67 | 142.86 | 0/5 |
| PPO | 2 | 255,275 | 43,715 | 111.22 | 129.61 | 0/5 |

## Scope and limitations

- Training used a 250,000-step target and 1,000-step episodes. Actual interaction counts differ because training finishes whole generations/rounds. Validation steps are separate.
- All attempts use the training map. Evaluation seed labels do not select new Trackmania maps; these results measure repeatability, not held-out-map generalization.
- The 1,000-step limit is nominally 50 seconds at 20 Hz; 2,500 steps is nominally 125 seconds. Timing delays can alter elapsed wall time. Early no-progress termination remains enabled.
- Only five attempts per policy were used. SD above is across three independently trained seed means, not across fifteen independent policies.
- Evaluations were collected on different computers and dates. DQN/PPO seeds 1 and 2 were evaluated locally in one batch using a persistent controller. Native resets, rewards, observations, and actions were preserved. Seed 0 results are the existing partner evaluations.
- Each new batch output has a provenance file with an unchanged checkpoint hash. Replay saving was disabled. No training or model selection occurred during evaluation.
- Treat baseline NEAT separately from the exploratory linear-output NEAT pilot. These results do not establish universal algorithm superiority.

Machine-readable results: [comparison_summary.json](comparison_summary.json).
