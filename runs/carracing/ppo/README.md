# carracing PPO runs

Trained fresh in this repository with the matched NEAT protocol (see the top-level
README, "Matched protocol for DQN and PPO"). No earlier-project results are used.
Training: CarRacing v2 adapter, 250,000-step budget, 1,000-step episodes, 12 episodes
per round, 5 validation tracks. Extended evaluation: up to 2,500 steps per attempt on
validation tracks 10000-10004, as in NEAT's archived extended evaluation.

## Untuned runs (original hyperparameters, `configs/ppo_carracing_v2.json`)

- `s0_train`..`s2_train`: **untuned** training (no `run_label` field; recorded before labels existed).
- `s0_val_limit2500`..`s2_val_limit2500`: **untuned** 2,500-step evaluation of each `best_policy.pkl`.

## Tuning (`tuning/`)

Candidate runs `tuning/<A-D>_s<100|101>/`, 125,000 steps, labelled `tuning-A`..`tuning-D`.
Plan and candidates: [configs/tuning/README.md](../../../configs/tuning/README.md).

## Tuned runs (`configs/ppo_carracing_v2_tuned.json`)

Tuning selected **candidate A, the untuned control** (mean best_validation 58.9 vs 36.6, -44.0, -3.6;
see `configs/tuning/README.md`). `configs/ppo_carracing_v2_tuned.json` therefore holds the same
values as the untuned config, and because training is deterministic a retrain of seeds 0-2 would
reproduce `s0_train`..`s2_train` exactly. **The untuned runs above are also the tuned PPO result**;
no separate `tuned_s*` folders were created.

## Test tracks (20000-20029, 30 episodes, never used for training, tuning or selection)

Folders: `<run>_test` (1,000-step benchmark limit) and `<run>_test_limit2500` (2,500-step extended evaluation).
These are both the untuned and the tuned PPO result (tuning kept the original settings).

| Run | 1,000-step mean (sd) | 2,500-step mean (sd) | Coverage (2,500) | Laps |
|---|---|---|---|---|
| s0 | 15.5 (51.9) | -123.3 (77.8) | 0.127 | 0/30 |
| s1 | 5.6 (23.4) | -109.4 (78.0) | 0.110 | 0/30 |
| s2 | 3.4 (47.6) | -146.6 (47.6) | 0.103 | 0/30 |
| **mean** | **8.2** | **-126.4** | | 0/90 |
Each `sN_train` folder has `best_policy.pkl` (selected by validation mean), `rounds.csv`
(validation curve) and `training_state.pkl` (resume).
