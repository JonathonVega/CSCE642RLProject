# Working together

Ownership is flexible: either partner can implement NEAT, PPO or DQN. Assign one
active owner per algorithm branch so you do not edit the same learning loop at once.
This repository implements NEAT, DQN and PPO on CartPole and CarRacing. Trackmania is not yet implemented. See CARRACING.md for the racing contract.

## Boundaries

| Location | Responsibility |
|---|---|
| algorithms/neat_agent.py | NEAT evolution, fitness aggregation and checkpoint format |
| algorithms/ppo.py | PPO rollout collection, advantages, updates |
| algorithms/dqn.py | DQN replay, exploration, updates |
| algorithms/torch_common.py | DQN/PPO rounds, validation, selection, checkpoints, resume |
| algorithms/__init__.py | Checkpoint dispatch for the shared evaluator |
| configs/dqn_*.json, configs/ppo_*.json | DQN/PPO-only hyperparameters |
| environments/ | Shared state/action/reward adapters and completion definitions |
| configs/cartpole.json | Shared benchmark defaults and disjoint seed ranges |
| configs/neat_cartpole.ini | NEAT-only hyperparameters |
| evaluation/ | Common episodes, frozen evaluation and test metrics |
| experiments/ | Common artifact and logging helpers |

Do not force PPO and DQN into NEAT's population loop. Each algorithm owns its training
loop. All use the same environment factory and return a frozen policy compatible
with evaluation. The shared modules (environments/, evaluation/, experiments/) must
not import PyTorch or neat-python. DQN and PPO share one round-based trainer so their
seeds, validation cadence, model selection and budget rule match NEAT's; each keeps
its own learning rule. See "Matched protocol" in README.md.

## Policy interface

A policy is a callable: `action_index = policy(observation)`. An optional `reset()`
clears recurrent state before each episode. Actions must be valid integers for the
adapter's discrete action space. Evaluation policies must disable learning and random
exploration; agree on deterministic argmax evaluation for categorical PPO as well.

Example integration for any other agent:

```python
from pathlib import Path
from environments.cartpole import SPEC, make_environment
from evaluation.evaluate import evaluate_policy

# frozen_policy = your algorithm's loaded policy callable
# For PyTorch: model.eval(), inference/no_grad context, then return an int action.
summary = evaluate_policy(
    frozen_policy, algorithm="PPO", out=Path("runs/ppo_s0_test"),
    seeds=range(SPEC.test_seed_start, SPEC.test_seed_start + SPEC.test_episodes),
    env_factory=make_environment,
)
```

For episode-based training, `run_episode(..., on_transition=callback)` supplies
copied state/action/reward/next-state and separate `terminated` / `truncated` flags.
DQN can add these to replay. PPO may collect its own fixed-length rollouts directly
from the shared environment; retain terminal observations and distinguish true
termination from time-limit truncation when computing value targets and advantages.

## Experimental agreement

Use the shared observations, actions, rewards and limits. Configuration changes need
both partners' review. Preserve actual environment interactions, including all NEAT
genome evaluations. Validation interactions are separate. Before final runs, agree
on comparable validation allowance/frequency and a budget-overshoot rule: NEAT currently
finishes a whole generation, so nominal requested budgets are not exact matched budgets.

Training CSV rows share `env_seed, return_, steps, success, terminated, truncated`.
Add cumulative `training_steps` and algorithm-specific fields (NEAT genome/generation,
DQN loss/epsilon, PPO loss/update) as needed. Frozen evaluation writes identical
`episodes.csv` and `summary.json` schemas for all algorithms. Preserve run seed,
hyperparameters, dependency versions, protocol and checkpoint path in run metadata.
Do not mix evaluation episodes into training; do not choose models using test return.

Checkpoint formats may differ. Each algorithm provides a loader returning the common
policy callable. Existing NEAT pilot policies and completed population checkpoints
remain supported. Interrupted-generation resume limitations are in README.md.

## GitHub workflow

1. Connect the folder to the GitHub repository you choose and commit the starter.
2. Use branches such as `feature/ppo`, `feature/dqn` and `feature/neat`.
3. Make small commits; pull shared changes before editing environment or evaluation code.
4. Review shared-contract changes together through pull requests.
5. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` before merging.

Commit source, configs, tests, documentation and experiment outputs. Follow the [run layout](runs/README.md) for logs, checkpoints and videos. Keep virtual environments and secrets excluded.
No algorithm owner is fixed in the code or project structure.

For CarRacing evaluation, pass env_factory=carracing.make_environment, success_fn=carracing.success and protocol=carracing.SPEC.to_dict() to evaluate_policy. The same NEAT training loop now accepts an adapter argument.
