# RL Final Project

This CSCE 642 project compares NEAT, PPO and DQN across CartPole, CarRacing and
Trackmania 2020. The current checkout runs **NEAT, DQN and PPO on CartPole-v1 and
CarRacing-v3**. Trackmania is a planned experiment.

The runnable entry points are `neat_cartpole.py`, `neat_carracing_v2.py`,
`dqn_cartpole.py`, `dqn_carracing_v2.py`, `ppo_cartpole.py` and `ppo_carracing_v2.py`.
The commands below show how to execute each one with Python 3.11 or 3.12. [CarRacing v2](CARRACING_V2.md) uses 66 inputs and nine discrete actions.

## Collaboration layout

- `algorithms/neat_agent.py`: NEAT evolution and policy loading.
- `algorithms/dqn.py`, `algorithms/ppo.py`: DQN and PPO learning rules.
  `algorithms/torch_common.py`: their round-based trainer that applies NEAT's
  protocol (see [Matched protocol](#matched-protocol-for-dqn-and-ppo)).
  `algorithms/__init__.py` loads any algorithm's checkpoint for the shared evaluator.
- `configs/dqn_*.json`, `configs/ppo_*.json`: DQN/PPO hyperparameters only.
- `environments/cartpole.py`: shared environment construction and protocol checks.
- `configs/cartpole.json`: shared CartPole settings; `configs/neat_cartpole.ini`: NEAT only.
- `evaluation/episodes.py`: algorithm-independent episode runner with an optional
  transition callback; `evaluation/evaluate.py`: frozen evaluation and common summaries.
- `experiments/artifacts.py`: output protection, CSV logging and atomic checkpoint writes.
- `cli.py`: command dispatch for all algorithms; `neat_cartpole.py`: compatible old entry point.
- `tests/`: integration and shared-interface tests.

See [CONTRIBUTING.md](CONTRIBUTING.md) before changing shared code. Changes to shared observations, seeds, actions or rewards
must be agreed by both partners.

The original root `neat_cartpole.ini` is retained only as an archived compatibility
reference; training now reads `configs/neat_cartpole.ini`.

## Setup

Run PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

All three algorithms run on CPU. DQN and PPO need PyTorch from `requirements.txt`;
no CUDA installation is needed. NEAT-only commands never import PyTorch.

## Quick start with saved policies

After setup, run these commands in PowerShell from the repository root.
Each command evaluates a committed NEAT checkpoint for one validation episode.
The demos run on CPU without opening a game window or retraining the policies.

```powershell
$demo = "runs/grader_demo_$([guid]::NewGuid().ToString('N'))"
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/neat_cartpole_s0/best_policy.pkl --seed-start 10000 --episodes 1 --out "$demo/cartpole"
.\.venv\Scripts\python.exe neat_carracing_v2.py evaluate --checkpoint runs/neat_carracing_v2_s0_pilot/best_policy.pkl --seed-start 10003 --episodes 1 --out "$demo/carracing"
```

Each output directory contains `summary.json` and `episodes.csv`. The unique output
path lets the demo run repeatedly alongside the archived results. The CarRacing
command uses the configured 1,000-step episode limit. For the separate 2,500-step
diagnostic, see the [archived results and recordings](runs/carracing/neat/README.md).
The archived CarRacing policy finished two of five validation laps under that
extended limit.

## Train a fresh CartPole policy

```powershell
.\.venv\Scripts\python.exe neat_cartpole.py baseline --out runs/cartpole/random_new
.\.venv\Scripts\python.exe neat_cartpole.py train --steps 200000 --seed 0 --out runs/cartpole/neat/s0_train
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/cartpole/neat/s0_train/best_policy.pkl --out runs/cartpole/neat/s0_test
```

The 200,000-step budget is a starting configuration, not a finalized comparison budget.
Train seeds 1 and 2 into separate folders for independent repetitions. All runs use
the same environment seed pools. Do not tune parameters based on final test results.

Watch a frozen policy (does not train):

```powershell
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/cartpole/neat/s0_train/best_policy.pkl --episodes 5 --render --out runs/cartpole/neat/s0_watch
```

Resume a normally completed run with a larger TOTAL target:

```powershell
.\.venv\Scripts\python.exe neat_cartpole.py train --steps 400000 --resume runs/cartpole/neat/s0_train/population.pkl --out runs/cartpole/neat/s0_train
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

## Matched protocol for DQN and PPO

DQN and PPO are trained fresh in this repository. No checkpoints, logs or results
from earlier projects are used. They follow the NEAT rules above so the comparison
stays neutral:

- Same adapters, observations, nine (CarRacing) or two (CartPole) actions, unmodified
  rewards, episode limits, success definitions and `performance_threshold` from
  `configs/cartpole.json` / `configs/carracing_v2.json`.
- Training episodes draw seeds from the training pool 0..99 only, with a per-round
  stream derived from `--seed`, as NEAT draws per generation.
- A **round** holds as many training episodes as one NEAT generation
  (`--episodes-per-round` = population x episodes per genome). After every round,
  the greedy policy is validated on the same validation seeds (10000..) with the same
  `--validation-episodes`, so validation frequency and allowance match NEAT.
- `best_policy.pkl` is selected by validation mean only; `last_policy.pkl` is the
  latest round. Test seeds 20000..20029 are never used during training or selection.
- Budget overshoot: the round crossing `--steps` is finished, as NEAT finishes the
  generation crossing it. Report actual `training_steps` from `summary.json`.
- All training interactions count, including DQN warmup and any PPO rollout left
  unfinished at the end; validation steps are counted separately.
- Frozen evaluation is greedy: DQN argmax Q, PPO argmax logits, no exploration or
  learning. The same `evaluate` command and output schema serve all algorithms.
- Hyperparameters are fixed in `configs/{dqn,ppo}_{cartpole,carracing_v2}.json` and
  copied into each run folder. They are untuned starting values; any tuning must use
  validation returns only.

Train and test (CartPole defaults match NEAT: 200,000 steps, 150 episodes per round,
10 validation episodes):

```powershell
.\.venv\Scripts\python.exe dqn_cartpole.py train --seed 0 --out runs/cartpole/dqn/s0_train
.\.venv\Scripts\python.exe dqn_cartpole.py evaluate --checkpoint runs/cartpole/dqn/s0_train/best_policy.pkl --out runs/cartpole/dqn/s0_test
.\.venv\Scripts\python.exe ppo_cartpole.py train --seed 0 --out runs/cartpole/ppo/s0_train
```

CarRacing v2 settings matching the archived NEAT v2 pilot (12 genomes x 1 track per
generation, 5 validation tracks, 250,000 steps):

```powershell
.\.venv\Scripts\python.exe dqn_carracing_v2.py train --steps 250000 --episodes-per-round 12 --validation-episodes 5 --seed 0 --out runs/carracing/dqn/s0_train
.\.venv\Scripts\python.exe ppo_carracing_v2.py train --steps 250000 --episodes-per-round 12 --validation-episodes 5 --seed 0 --out runs/carracing/ppo/s0_train
```

Run outputs: `training_episodes.csv` (adds `round`, `episode`, DQN `epsilon` or PPO
`rollouts`, `gradient_updates`, `mean_loss`), `validation_episodes.csv`, `rounds.csv`
(the counterpart of NEAT's `generations.csv`), `run.json`, `hyperparameters.json`,
`summary.json`, and `training_state.pkl` (resumable network, optimizer, replay/rollout
buffer and RNG states). Resume works like NEAT's: `--resume OUT/training_state.pkl --out OUT`
with a larger total `--steps`. Training uses one CPU thread per run for deterministic
results, so independent seeds can run in parallel.

## Next milestones

1. Confirm NEAT exceeds the random baseline on CartPole across independent runs.
2. Confirm the matched protocol above with the partner, especially the CarRacing budget
   and episodes per round, before final runs.
3. Compare the algorithms on CarRacing v2 across three seeds each. NEAT v2 currently
   has seed 0 only; seeds 1 and 2 need the same pilot settings.
4. Add Trackmania through TMRL with the same nine abstract actions. Finalize whether
   its 77 primary lidar/speed features need additional action history for real-time delays.
5. Test held-out tracks; leave recurrence and reduced visibility for later experiments.

The literature survey describes earlier experiments and named source files that are not
part of this fresh implementation. Those results are not evidence for this new run, and
are not copied into its results. The earlier seven-action Trackmania and five-action
CarRacing scripts do not meet the new proposal's nine-action comparison design.

## Presentation videos

`neat_cartpole.py evaluate` and `neat_carracing_v2.py evaluate` accept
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
.\.venv\Scripts\python.exe neat_carracing_v2.py evaluate --checkpoint runs/neat_carracing_v2_s0_pilot/best_policy.pkl --seed-start 10003 --episodes 1 --record-video --out runs/carracing/neat/s0_demo_video
.\.venv\Scripts\python.exe neat_cartpole.py evaluate --checkpoint runs/neat_cartpole_s0/best_policy.pkl --seed-start 10000 --episodes 1 --record-video --out runs/cartpole/neat/s0_demo_video
```

## CarRacing recovery version

See [CARRACING_V2.md](CARRACING_V2.md) for the new 66-input recovery representation and fresh-training commands. The old neat_carracing.py entry point remains v1; neat_carracing_v2.py selects v2. Use the same version for all compared algorithms.


## Trackmania setup

See [TRACKMANIA.md](TRACKMANIA.md) for the separate TMRL environment, game setup,
shared nine-action adapter and NEAT smoke-run commands. The Trackmania integration
has package/interface checks. Live driving must be verified with the game running.