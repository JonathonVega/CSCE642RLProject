# carracing DQN runs

Trained fresh in this repository with the matched NEAT protocol (see the top-level
README, "Matched protocol for DQN and PPO"). No earlier-project results are used.
Training: CarRacing v2 adapter, 250,000-step budget, 1,000-step episodes, 12 episodes
per round, 5 validation tracks. Extended evaluation: up to 2,500 steps per attempt on
validation tracks 10000-10004, as in NEAT's archived extended evaluation.

## Untuned runs (original hyperparameters, `configs/dqn_carracing_v2.json`)

- `s0_train`..`s2_train`: **untuned** training (no `run_label` field; recorded before labels existed).
- `s0_val_limit2500`..`s2_val_limit2500`: **untuned** 2,500-step evaluation of each `best_policy.pkl`.

## Tuning (`tuning/`)

Candidate runs `tuning/<A-D>_s<100|101>/`, 125,000 steps, labelled `tuning-A`..`tuning-D`.
Plan and candidates: [configs/tuning/README.md](../../../configs/tuning/README.md).

## Tuned runs (`configs/dqn_carracing_v2_tuned.json`)

Tuning selected candidate B (learning_rate 0.0001; mean best_validation 99.6). See `configs/tuning/README.md`.

- `tuned_s0_train`..`tuned_s2_train`: **tuned** training, `run_label: tuned`.
- `tuned_s0_val_limit2500`..`tuned_s2_val_limit2500`: **tuned** 2,500-step evaluation.

### Tuned vs untuned results (validation tracks 10000-10004)

| Seed | Untuned best_validation (1,000 steps) | Tuned best_validation | Untuned 2,500-step mean | Tuned 2,500-step mean |
|---|---|---|---|---|
| 0 | 188.2 | 244.8 | 38.2 | 94.8 |
| 1 | 6.9 | 107.6 | -143.1 | -42.4 |
| 2 | 119.7 | 99.5 | -30.3 | 74.7 |
| Mean | 104.9 | 150.6 | -45.1 | 42.4 |

No policy finished a lap (0/15 in both). These tracks were also used for tuning and for
choosing best_policy, so they are optimistic; unbiased numbers need the test tracks (20000+).

## Test tracks (20000-20029, 30 episodes, never used for training, tuning or selection)

Folders: `<run>_test` (1,000-step benchmark limit) and `<run>_test_limit2500` (2,500-step extended evaluation).

| Run | 1,000-step mean (sd) | 2,500-step mean (sd) | Coverage (2,500) | Laps |
|---|---|---|---|---|
| untuned s0 | 100.2 (107.9) | -49.8 (107.9) | 0.200 | 0/30 |
| untuned s1 | 18.6 (71.1) | -127.9 (77.2) | 0.122 | 0/30 |
| untuned s2 | 133.0 (137.8) | -17.0 (137.8) | 0.233 | 0/30 |
| **untuned mean** | **83.9** | **-64.9** | | 0/90 |
| tuned s0 | 138.8 (161.6) | -10.9 (161.9) | 0.239 | 0/30 |
| tuned s1 | 57.4 (85.0) | -92.6 (85.0) | 0.157 | 0/30 |
| tuned s2 | 69.1 (75.1) | 42.1 (120.5) | 0.292 | 0/30 |
| **tuned mean** | **88.4** | **-20.5** | | 0/90 |

Returns fall at 2,500 steps because cars that stop progressing keep paying -0.1 per step until the limit.
Each `sN_train` folder has `best_policy.pkl` (selected by validation mean), `rounds.csv`
(validation curve) and `training_state.pkl` (resume).
