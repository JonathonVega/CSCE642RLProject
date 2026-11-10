# RL Final Project

Fresh implementation based on the supplied October proposal and November literature survey.
Scope: **DQN, PPO, NEAT** on **CartPole-v1, CarRacing-v3, Trackmania 2020**.
Implemented milestones: **NEAT on CartPole and CarRacing**. See [CARRACING.md](CARRACING.md) for racing setup, the shared 14-input/nine-action adapter and commands. Trackmania, PPO and DQN remain future milestones.

## Collaboration layout

- `algorithms/neat_agent.py`: NEAT evolution and policy loading. Add `ppo.py` and
  `dqn.py` here when implemented; ownership can change without changing shared code.
- `environments/cartpole.py`: shared environment construction and protocol checks.
- `configs/cartpole.json`: shared CartPole settings; `configs/neat_cartpole.ini`: NEAT only.
- `evaluation/episodes.py`: algorithm-independent episode runner with an optional
  transition callback; `evaluation/evaluate.py`: frozen evaluation and common summaries.
- `experiments/artifacts.py`: output protection, CSV logging and atomic checkpoint writes.
- `cli.py`: command dispatch; `neat_cartpole.py`: compatible old entry point.
- `tests/`: integration and shared-interface tests.

See [CONTRIBUTING.md](CONTRIBUTING.md) before adding PPO or DQN. Those algorithms
are not implemented yet. Changes to shared observations, seeds, actions or rewards
must be agreed by both partners. No GitHub repository has been initialized or published.

The original root `neat_cartpole.ini` is retained only as an archived compatibility
reference; training now reads `configs/neat_cartpole.ini`.

## Setup

Run PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

NEAT runs on CPU; no PyTorch or CUDA installation is needed for this milestone.

## First experiment

```powershell
.\.venv\Scripts\python.exe neat_cartpole.py baseline --out runs/random_cartpole
.\.venv\Scripts\python.exe neat_cartpole.py train --steps 200000 --seed 0 --out runs/neat_cartpole_s0
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/neat_cartpole_s0/best_policy.pkl --out runs/neat_cartpole_s0_test
```

The 200,000-step budget is a starting configuration, not a finalized comparison budget.
Train seeds 1 and 2 into separate folders for independent repetitions. All runs use
the same environment seed pools. Do not tune parameters based on final test results.

Watch a frozen policy (does not train):

```powershell
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/neat_cartpole_s0/best_policy.pkl --episodes 5 --render --out runs/neat_cartpole_s0_watch
```

Resume a normally completed run with a larger TOTAL target:

```powershell
.\.venv\Scripts\python.exe neat_cartpole.py train --steps 400000 --resume runs/neat_cartpole_s0/population.pkl --out runs/neat_cartpole_s0
```

Resume restores the original population, evolutionary RNG, settings and counters;
other training flags do not replace the saved settings. Checkpoints commit at generation
boundaries. Ctrl+C can leave partial-generation CSV records; automatic resume rejects
those mismatched logs instead of mixing duplicated experience into the reported results.
Keep such runs as interrupted pilots until their logs are recovered. Load pickle files only
from trusted sources. New experiments require an empty output directory.

## Protocol and outputs

- Native four-dimensional observations, two discrete actions, unchanged rewards.
- Feedforward tanh NEAT, initially fully connected input-to-output, no hidden nodes.
- Each genome gets the same three randomly sampled training seeds per generation;
  fitness is their mean return. The training seed pool is 0..99.
- Validate the generation's fitness winner on seeds 10000..10009. Select `best_policy.pkl`
  by validation mean; never select on test results. `last_policy.pkl` is the latest candidate.
- Default frozen test suite: seeds 20000..20029. The random baseline uses the same suite.
- All genome steps count as training interactions; validation steps are counted separately.
- Finish the entire generation crossing the requested budget so fitness is comparable.
  Actual steps can exceed the target by up to one generation (population size times
  episodes per genome times 500). Use actual counts in comparisons and agree on a
  common overshoot policy before final DQN/PPO experiments.
- Episode success means lasting 500 steps without physical termination. Validation
  mean return >=475 is the provisional performance threshold, not a statistical claim
  of solving the benchmark. First observed crossing is recorded in `summary.json`.
- `training_episodes.csv`, `validation_episodes.csv`, `generations.csv` record raw
  returns, success, interactions, topology and runtime. `run.json` and `neat_config.ini`
  preserve settings; `population.pkl` is the resumable population.
- Evaluation produces `episodes.csv` and `summary.json`. Episode standard deviation
  describes variability within a test run, not uncertainty across independent training runs.

## Next milestones

1. Confirm NEAT exceeds the random baseline on CartPole across independent runs.
2. Agree with the partner on budgets, validation allowance and shared interfaces for DQN/PPO.
3. Validate and train the implemented CarRacing adapter with 14 inputs and nine steering/throttle actions.
4. Add Trackmania through TMRL with the same nine abstract actions. Finalize whether
   its 77 primary lidar/speed features need additional action history for real-time delays.
5. Test held-out tracks; leave recurrence and reduced visibility for later experiments.

The literature survey describes earlier experiments and named source files that are not
part of this fresh implementation. Those results are not evidence for this new run, and
are not copied into its results. The earlier seven-action Trackmania and five-action
CarRacing scripts do not meet the new proposal's nine-action comparison design.

## Presentation videos

Both `neat_cartpole.py evaluate` and `neat_carracing.py evaluate` accept
`--record-video`. This also works with the random `baseline` command. Each episode
is saved under the fresh output folder's `videos/` directory as an H.264 MP4 named
by episode index and environment seed. `summary.json` maps videos to seeds.
Videos use the environment's native rendering resolution and simulation frame rate
(50 FPS for these environments), contain no audio, and do not update the policy.
Frames are streamed to the encoder to keep memory use bounded. Install the updated
requirements on your partner's machine; the FFmpeg executable comes with imageio-ffmpeg.

Use `--record-video` alone to export without a visible game window. Add `--render`
to watch while recording (slower). Recording wall time is not a training speed metric.
Use a new output folder for each invocation. Compare saved policies on the same
validation seeds for progress clips; do not tune on held-out test videos.

```powershell
.\.venv\Scripts\python.exe neat_carracing.py evaluate --checkpoint runs/neat_carracing_s0_pilot/best_policy.pkl --seed-start 10000 --episodes 5 --record-video --out runs/neat_carracing_s0_video
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/neat_cartpole_s0/best_policy.pkl --seed-start 10000 --episodes 5 --record-video --out runs/neat_cartpole_s0_video
```

## CarRacing recovery version

See [CARRACING_V2.md](CARRACING_V2.md) for the new 66-input recovery representation and fresh-training commands. The old neat_carracing.py entry point remains v1; neat_carracing_v2.py selects v2. Use the same version for all compared algorithms.

