# CarRacing recovery observations v2

The v1 rays stop at the first non-road pixel. On grass, all thirteen readings can
collapse to their minimum even when road is visible elsewhere in the image. V2 keeps
the original rays and adds features describing disconnected visible road. This supplies
recovery information; it does not guarantee that NEAT will learn to use it.

## Exact shared input contract

66 normalized inputs, in order:

- 0..12: original thirteen screen-space road rays.
- 13..60: road occupancy in a 6-row by 8-column grid, flattened row-major. The
  top 84 image rows are split into 14x12-pixel cells; HUD rows 84..95 are excluded.
- 61..64: nearest visible road pixel x/95, y/83, Euclidean screen distance from
  (48,65)/120, and a road-present flag. If no road pixels exist, all four are zero.
- 65: original simulator speed magnitude /100, clipped to [0,1].

Nearest means nearest classified pixel, not the correct route direction. No track
coordinates, nearest-world-centerline information, or hidden progress enters the input.
The recovery mask excludes the car region (x=43..53, y=67..83), as well as the HUD,
so gray vehicle pixels do not masquerade as nearest road. The original ray features
are unchanged. Remaining classifier errors and the lack of off-screen information
remain limitations. Nine controls, unmodified rewards, seed splits and episode limits
are unchanged. No recovery action is forced and no extra recovery reward is added.

Your partner should import `environments.carracing_v2` for PPO/DQN v2 comparisons.
Pass its factory, success function and SPEC to the shared evaluator. Do not compare
v1 NEAT directly with v2 PPO/DQN as an algorithm-only comparison.

## Versioning and commands

`neat_carracing.py` remains v1, so existing policies, videos and commands still work.
`neat_carracing_v2.py` is the new version. It requires fresh training with 66 inputs;
the loader rejects v1/v2 checkpoint mixing. CartPole is unchanged.

Start a development pilot with fewer genomes and one training track per genome so
the budget allows more generations. All genomes in a generation still share that track;
the sampled track changes between generations. This has noisier fitness than three
tracks per genome and is a development setting, not a final comparison protocol.

```powershell
.\.venv\Scripts\python.exe neat_carracing_v2.py train --steps 100000 --population 12 --episodes-per-genome 1 --seed 0 --out runs/neat_carracing_v2_s0_pilot
```

At most about 12,000 training steps per generation, plus 5,000 validation steps, rather
than 90,000 training steps per generation in the original pilot. Full-generation budget
overshoot still applies. More frequent validation has its own cost. Record actual totals.
Both representation and pilot population settings have changed: this is exploratory
development, not an isolated ablation proving that the new features improve return.

Watch validation performance and the added information:

```powershell
.\.venv\Scripts\python.exe neat_carracing_v2.py evaluate --checkpoint runs/neat_carracing_v2_s0_pilot/best_policy.pkl --seed-start 10000 --episodes 1 --record-video --diagnostics --out runs/neat_carracing_v2_s0_diagnostics
```

Diagnostic videos add a blue occupancy grid and green nearest-road marker. Trace CSVs
include all 48 grid features and the four nearest-road fields. Keep final test seeds
untouched until the representation and tuning choices are frozen. Full final comparisons
need the same representation, agreed training/validation budgets, and multiple seeds.
