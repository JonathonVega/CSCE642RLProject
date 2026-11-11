# carracing DQN runs

Trained fresh in this repository with the matched NEAT protocol (see the top-level
README, "Matched protocol for DQN and PPO"). No earlier-project results are used.

- `sN_train/`: training seed N. `best_policy.pkl` is selected by validation mean;
  `rounds.csv` is the per-round validation curve; `training_state.pkl` resumes training.
- `sN_test/`: frozen evaluation of `sN_train/best_policy.pkl` on the test seeds.

**Status: pilot runs.** `s0_train`..`s2_train` (250,000 steps, 12 episodes per round,
5 validation tracks, 1,000-step episode limit) are pilots until the partners agree on
the CarRacing training budget. CarRacing test seeds have not been run.

Save new runs here with a separate directory per seed and evaluation.
