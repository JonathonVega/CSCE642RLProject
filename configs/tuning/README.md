# DQN/PPO tuning on CarRacing v2 (validation only)

These are **tuning candidates** for DQN and PPO only. The untuned settings remain in
`configs/dqn_carracing_v2.json` and `configs/ppo_carracing_v2.json` and their runs are
kept unchanged, so either untuned or tuned results can be reported. NEAT is not tuned here.

Plan, fixed before any tuning result was seen:

- Candidates: A = untuned control; B-D change only the values listed below.
- Environment, inputs, actions, rewards, 1,000-step training limit, 12 episodes per
  round and 5 validation tracks are identical to the comparison runs.
- Tuning seeds 100 and 101 (separate from final seeds 0-2); 125,000 training steps
  (half of the 250,000 comparison budget).
- Selection: highest mean, over the two tuning seeds, of each run's `best_validation`
  (validation tracks 10000-10004). Test tracks (20000+) are never used.
- The winner is copied to `configs/{dqn,ppo}_carracing_v2_tuned.json` and retrained on
  seeds 0-2 at 250,000 steps with `--run-label tuned`.

| Candidate | DQN change | PPO change |
|---|---|---|
| A | none (untuned control) | none (untuned control) |
| B | learning_rate 0.0001 | entropy_coef 0.001 |
| C | learning_rate 0.00025, target_sync_every 5000 | entropy_coef 0.001, rollout_steps 4096, minibatch_size 256 |
| D | learning_rate 0.0001, target_sync_every 5000, epsilon_decay_steps 50000 | entropy_coef 0.001, learning_rate 0.0001, update_epochs 5 |

Runs: `runs/carracing/{dqn,ppo}/tuning/<candidate>_s<seed>/`. Every run's `run.json` and
`summary.json` record `run_label` (`tuning-A` ... `tuning-D`) and `hyperparameter_file`.

## Result (best_validation, validation tracks 10000-10004)

| Candidate | DQN s100 | DQN s101 | DQN mean | PPO s100 | PPO s101 | PPO mean |
|---|---|---|---|---|---|---|
| A | 172.2 | -32.9 | 69.7 | 77.7 | 40.0 | **58.9** |
| B | -58.7 | 257.9 | **99.6** | 47.7 | 25.5 | 36.6 |
| C | 84.1 | 87.1 | 85.6 | -54.3 | -33.8 | -44.0 |
| D | -29.9 | -71.2 | -50.6 | -3.0 | -4.1 | -3.6 |

- DQN winner: **B** (learning_rate 0.0001), copied to `configs/dqn_carracing_v2_tuned.json`.
  Note the large seed spread for B (-58.7 vs 257.9); C was the most consistent candidate.
- PPO winner: **A, the untuned control**, copied to `configs/ppo_carracing_v2_tuned.json`
  (identical to `configs/ppo_carracing_v2.json`). Training is deterministic, so retraining
  seeds 0-2 would reproduce the untuned runs exactly; the untuned PPO runs `s0-2_train`
  therefore are also the tuned PPO result and no separate `tuned_s*` PPO runs were made.
