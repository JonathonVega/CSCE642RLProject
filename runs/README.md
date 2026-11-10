# Experiment runs

Use one folder per environment and algorithm. Each folder holds multiple training seeds and evaluations.

| Environment | NEAT | PPO | DQN |
| --- | --- | --- | --- |
| CartPole | [Runs](cartpole/neat/README.md) | [Runs](cartpole/ppo/README.md) | [Runs](cartpole/dqn/README.md) |
| CarRacing | [Runs](carracing/neat/README.md) | [Runs](carracing/ppo/README.md) | [Runs](carracing/dqn/README.md) |
| Trackmania | [Runs](trackmania/neat/README.md) | [Runs](trackmania/ppo/README.md) | [Runs](trackmania/dqn/README.md) |

For a new experiment, choose an output path such as `runs/carracing/neat/s0_train`.
Use a separate output path for evaluation, such as `runs/carracing/neat/s0_val_limit2500`.
Use a distinct path for each training seed or configuration. When resuming, keep
the original output path. Save the selected checkpoint before a resume if you
need that exact version later.

Commit run logs, configs, checkpoints and recordings at experiment milestones.
Keep virtual environments and secrets outside run folders. Load pickle checkpoints
only from trusted sources.

## Earlier experiments

Existing output directories stay at their original paths because saved checkpoint
metadata and previous commands refer to those paths. The NEAT folders above link
to them. The [CartPole random baseline](random_cartpole/) is shared by all algorithms.
