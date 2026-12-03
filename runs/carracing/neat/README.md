# carracing NEAT runs

Save new runs under runs/carracing/neat/, with a separate directory per seed and evaluation.

## Existing runs

These links point to the original folders used by the existing checkpoints and commands.

- Stage 1 was the original v1 pilot in [neat_carracing_s0_pilot](../../neat_carracing_s0_pilot/).
- Stages 2 and 3 share [neat_carracing_v2_s0_pilot](../../neat_carracing_v2_s0_pilot/). Stage 3 resumed the stage 2 population.
- Stage 3 finished 2 of 5 validation laps at 2,500 steps per attempt. Results are split across the two extended diagnostic folders below.

- [carracing_diagnostics](../../carracing_diagnostics/)
- [carracing_diagnostics_10001](../../carracing_diagnostics_10001/)
- [carracing_integration_check](../../carracing_integration_check/)
- [carracing_v2_smoke](../../carracing_v2_smoke/)
- [carracing_v2_verified_smoke](../../carracing_v2_verified_smoke/)
- [carracing_video_preview](../../carracing_video_preview/)
- [neat_carracing_s0_pilot](../../neat_carracing_s0_pilot/)
- [neat_carracing_s0_video](../../neat_carracing_s0_video/)
- [neat_carracing_s0_watch](../../neat_carracing_s0_watch/)
- [neat_carracing_s0_watch2](../../neat_carracing_s0_watch2/)
- [neat_carracing_v2_250k_diagnostics_10001](../../neat_carracing_v2_250k_diagnostics_10001/)
- [neat_carracing_v2_250k_diagnostics_10001_limit2500](../../neat_carracing_v2_250k_diagnostics_10001_limit2500/)
- [neat_carracing_v2_250k_diagnostics_remaining_limit2500](../../neat_carracing_v2_250k_diagnostics_remaining_limit2500/)
- [neat_carracing_v2_s0_diagnostics](../../neat_carracing_v2_s0_diagnostics/)
- [neat_carracing_v2_s0_pilot](../../neat_carracing_v2_s0_pilot/)

## Held-out test suite

The original v2 best-validation policies are evaluated on 30 tracks, seeds
20000–20029, for each training seed 0–2. No further training or policy selection
uses these test results.

- `s0_test`, `s1_test`, `s2_test`: 1,000-step benchmark evaluations.
- `s0_test_limit2500`, `s1_test_limit2500`, `s2_test_limit2500`: separate 2,500-step evaluations.
- Each folder contains episode results, a summary, and evaluation provenance with
  the exact command and SHA-256 of the unchanged policy checkpoint.
- Seed 0's original checkpoint remains in `runs/neat_carracing_v2_s0_pilot`;
  seeds 1 and 2 remain in their `s1_train` and `s2_train` folders.

See [the held-out comparison](../COMPARISON.md) for NEAT, baseline/tuned DQN and PPO.
Regenerate that report from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m experiments.summarize_carracing
```
