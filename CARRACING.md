# NEAT on CarRacing

CarRacing uses the same NEAT trainer, episode runner, logging and checkpoint selection
as CartPole. PPO/DQN should use `environments.carracing.make_environment` and its
`success` function to get the identical task. CartPole commands remain unchanged.

## Representation to agree with your partner

The shared adapter exposes **14 inputs**: 13 visual road-range samples and speed.
Ranges are measured in the native 96x96 screenshot, not world-space meters. We classify
gray road pixels with channel spread <20 and intensity between 50 and 200, cast rays
from image coordinate (48,65) over a forward 180-degree fan, and find the first non-road
sample at distances 5..60 pixels. Distances are divided by 60. This heuristic can mistake
curbs, shadows, scenery or the car for a road boundary. It is a baseline to validate on
training/validation tracks, not a guaranteed accurate road detector.

Speed is the simulator hull's velocity magnitude divided by 100 and clipped to [0,1].
This is **telemetry**, not inferred from pixels. All compared algorithms must get exactly
this same feature. No position, upcoming track coordinates or progress is given to the
policy. There is no observation history in this initial 14-input baseline. Keep the
representation fixed for all algorithms; if changed later, start new runs and update
the feature-version string in `configs/carracing.json`.

Nine actions are ordered as three steering values (-1 left, 0 center, +1 right), each
combined with coast, gas or brake. Indices: 0 left/coast, 1 left/gas, 2 left/brake,
3 center/coast, 4 center/gas, 5 center/brake, 6 right/coast, 7 right/gas, 8 right/brake.
Native controls use full gas or full brake and never both. One action equals one native
simulation step; no action repeat, early-stall stopping or custom reward shaping is used.

## Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Box2D is required in addition to the CartPole packages. A Windows source build of
box2d-py may require SWIG and C++ build tools. The configured project environment is
verified during setup; do not copy another person's `.venv` into your checkout.

## Short integration run

```powershell
.\.venv\Scripts\python.exe neat_carracing.py train --steps 1000 --population 4 --episodes-per-genome 1 --validation-episodes 1 --out runs/neat_carracing_smoke
```

The trainer completes an entire generation, so this can use up to 4,000 training
steps plus validation. This only checks integration; it is not a performance experiment.
Add `--render` to watch training and validation live. Rendering slows the run.
Per-genome logs show progress during a generation.

## Baseline and training

```powershell
.\.venv\Scripts\python.exe neat_carracing.py baseline --out runs/random_carracing
.\.venv\Scripts\python.exe neat_carracing.py train --steps 1000000 --seed 0 --out runs/neat_carracing_s0
```

Starting settings: 30 genomes, 3 training tracks per genome, 5 validation tracks per
generation, 1,000 native steps per episode. These are pilot choices, not tuned settings
or a guarantee of successful driving. Expect a much longer run than CartPole. Review
validation curves and runtime before deciding on the final comparison budget.

Same-generation genomes share sampled training seeds from 0..99. Validation uses
10000..10004; default final evaluation uses 20000..20029. All population evaluation
steps count. Validation is recorded separately. A final generation may overshoot the
budget by up to one population evaluation; compare actual costs.

## Watch validation before final testing

```powershell
.\.venv\Scripts\python.exe neat_carracing.py evaluate --checkpoint runs/neat_carracing_s0/best_policy.pkl --seed-start 10000 --episodes 5 --render --out runs/neat_carracing_s0_watch
```

After freezing settings, test on held-out tracks:

```powershell
.\.venv\Scripts\python.exe neat_carracing.py evaluate --checkpoint runs/neat_carracing_s0/best_policy.pkl --out runs/neat_carracing_s0_test
```

Use seeds 1 and 2 in separate training folders for independent repetitions. Resume a
normally completed run with `--resume runs/neat_carracing_s0/population.pkl`, the same
output folder, and a larger total `--steps` target. Resume uses saved hyperparameters.
Interrupted partial-generation log handling has the same limitations documented in README.

## Results

Training/validation CSVs, `generations.csv`, policy checkpoints and `summary.json` follow
the CartPole layout. CarRacing adds coverage (visited tile fraction) and completion steps
to episode logs. Evaluation includes mean coverage and mean steps among successful laps.
Coverage comes from simulator metadata for reporting only. Success comes from Gymnasium's
`lap_finished` flag: a timeout or out-of-bounds failure is not completion. The native
95% lap-completion setting is retained; completion is not defined solely by a tile fraction.
The provisional validation-return threshold is 700, distinct from lap completion.

The already collected CartPole results remain separate. No CartPole checkpoint can be
loaded as a racing policy. Record both the configuration and Git commit for final runs.

## Inspect the agent inputs

Add `--record-video --diagnostics` to an evaluation command to export an annotated
MP4 and a per-step `*-trace.csv` alongside it. The video shows the game, the exact
96x96 image used by the adapter, its road mask and ray endpoints, speed, last applied
action, return and coverage. Displayed observations are post-step and inform the next
action; the action label is the action that produced that frame. Diagnostics do not
change rewards, input features, weights, or checkpoint compatibility. `--render` still
shows the normal game; overlays are in the exported MP4.

```powershell
.\.venv\Scripts\python.exe neat_carracing.py evaluate --checkpoint runs/neat_carracing_s0_pilot/best_policy.pkl --seed-start 10000 --episodes 1 --record-video --diagnostics --out runs/carracing_diagnostics
```
