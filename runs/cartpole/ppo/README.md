# cartpole PPO runs

Trained fresh in this repository with the matched NEAT protocol (see the top-level
README, "Matched protocol for DQN and PPO"). No earlier-project results are used.

- `sN_train/`: training seed N. `best_policy.pkl` is selected by validation mean;
  `rounds.csv` is the per-round validation curve; `training_state.pkl` resumes training.
- `sN_test/`: frozen evaluation of `sN_train/best_policy.pkl` on the test seeds.

Save new runs here with a separate directory per seed and evaluation.
