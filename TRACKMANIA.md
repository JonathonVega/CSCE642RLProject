# Trackmania NEAT setup

Windows, Trackmania 2020, Openplanet, TMRL 0.7.1 and a working virtual Xbox gamepad
are required. NEAT uses CPU. TMRL imports PyTorch even for NEAT. Use a separate
Python 3.11 environment so the Gymnasium experiments retain their dependencies.

## Existing installation on Jonathon's computer

The earlier project already has a working package installation. From RL Final Project,
use this interpreter for the commands below:

```powershell
$tm = "C:\Users\JFVeg\Desktop\TexasA&M\CSCE 642 - RL\.venv-trackmania\Scripts\python.exe"
& $tm trackmania_setup.py doctor
```

## Installation on another computer

```powershell
py -3.11 -m venv .venv-trackmania
.\.venv-trackmania\Scripts\python.exe -m pip install -r requirements-trackmania.txt
.\.venv-trackmania\Scripts\python.exe -m tmrl --install
$tm = ".\.venv-trackmania\Scripts\python.exe"
```

Install Trackmania, Openplanet and the virtual gamepad driver. TMRL's installer
provides game plugins and resources. Doctor checks files and packages, not actual
live telemetry or controller response. On another computer the game, map and recorded
reward path need setup as well. Never copy a virtual environment between machines.

## Prepare the game

1. Launch Trackmania and load tmrl-train from My Maps. If missing, copy
   `%USERPROFILE%\TmrlData\resources\tmrl-train.Map.Gbx` to the game's Maps\My Maps.
   Jonathon's game documents are under OneDrive\Documents\Trackmania.
2. Use windowed mode and camera 3 with the car hidden. Hide ghosts and overlays.
   Load TMRL Grab Data and Save Ghost in Openplanet, then hide its overlay.
3. Keep the game visible, unobstructed and focused during interaction. Stop other
   training processes that control this game. Prevent Windows sleep/lock during runs.

Configure shared lidar capture, 20 Hz controls, two buffered actions and replay saving:

```powershell
& $tm trackmania_setup.py configure --run-name tm_final_neat_01 --profile smoke --observations lidar --save-replays
& $tm trackmania_setup.py doctor
```

Use a fresh configure run name if that name already has saved SAC artifacts. The helper
prints SAC configuration details because it was adapted from the earlier SAC launcher.
The command that trains NEAT in this project is neat_trackmania.py. Its --steps controls
the training budget independently of the helper's smoke profile.

If the existing tmrl-train recording matches your loaded map, reuse it. Otherwise record
one complete manual reference lap. Focus the game during the eight-second countdown:

```powershell
& $tm trackmania_setup.py record --track tmrl-train
& $tm trackmania_setup.py check --track tmrl-train
```

The recording defines the environment's progress reward. It supplies no action labels
to NEAT. The check command lets you verify live observations while manually driving.
Exit that check before starting training.

## Short live integration run

```powershell
& $tm neat_trackmania.py train --steps 1000 --population 4 --episodes-per-genome 1 --validation-episodes 1 --seed 0 --out runs/trackmania/neat/s0_smoke
```

Focus the loaded map during the eight-second countdown. The game is always visible
and the agent drives automatically. Four genome attempts and one validation attempt
may take over four minutes if each reaches the 1,000-step cap. Poor driving is expected.
The full generation completes even if the requested training budget is exceeded.

Review training_episodes.csv, validation_episodes.csv, generations.csv and summary.json.
best_policy.pkl is selected by validation return. population.pkl resumes a completed
generation using the same checkpoint/log protocol as CartPole and CarRacing.

## Longer pilot and evaluation

After confirming live control and resets, start a fresh experiment:

```powershell
& $tm neat_trackmania.py train --steps 50000 --population 12 --episodes-per-genome 1 --validation-episodes 2 --seed 0 --out runs/trackmania/neat/s0_train
& $tm neat_trackmania.py evaluate --checkpoint runs/trackmania/neat/s0_train/best_policy.pkl --episodes 5 --out runs/trackmania/neat/s0_val
```

50,000 training steps alone take at least about 42 minutes at 20 Hz. All genome
interactions count; validation, resets and evolution add time. Initial train and
evaluation episode limits are 1,000 steps, with early termination from TMRL's progress
failure rule. A 2,500-step comparison limit remains to be piloted and agreed.

The native game can save .Replay.Gbx attempts under Trackmania\Replays\My Replays.
Those are game replays, not MP4s. The Gymnasium --record-video option does not support
the live Trackmania window. Use replay playback or screen capture for presentation clips.

## Shared comparison contract

Import environments.trackmania for all three algorithms. The 83 normalized inputs
are speed (1), four 19-ray lidar frames (76), and two previous controls (6). This retains
the proposal's 77 primary lidar/speed features plus control history for real-time delays.
Actions follow the same nine abstract steering/pedal combinations as CarRacing.
TMRL's controller order is gas, brake, steering. Brake can engage reverse in Trackmania.
Finish success is read from telemetry field 8, not inferred from a large reward.

Trackmania reset seeds do not generate maps. Train/validation seed labels in the shared
logs identify attempts; by default all use the manually loaded map. Validation here
means repeated frozen-policy trials on the training map, not held-out tracks. The
separate algorithm seed controls evolution. Held-out-map testing requires another map,
its reward recording and a separately agreed protocol. The recording hash is saved and
checked on resume/evaluation. A track label cannot prove which map is loaded in-game.

Old seven-action checkpoints are incompatible. Final PPO/DQN comparisons need this same
adapter, reward recording, timing config and agreed training/evaluation episode rules.
Live integration must be verified in the game before scheduling overnight training.

## Longer evaluation diagnostic

Use `neat_trackmania.py evaluate --checkpoint runs/trackmania/neat/s2_train/best_policy.pkl --episodes 5 --max-episode-steps 2500 --out runs/trackmania/neat/s2_val_250k_limit2500`. This overrides the live environment limit only for this evaluation. The summary records the effective limit and original benchmark limit. Checkpoint checks and training settings stay unchanged. Early failure termination still applies.

## Linear-output NEAT pilot

Use `--neat-profile linear-output` only when starting a fresh training run. This uses
`configs/neat_trackmania_linear.ini` and `algorithms.neat_genomes.LinearOutputGenome`.
Nine output nodes use identity activation so argmax compares unbounded action scores;
hidden nodes keep tanh. Output activation is enforced after creation, crossover and
mutation. All other NEAT settings match the baseline. The run metadata records the
profile and the checkpoint preserves its genome type. Evaluation automatically loads
that type; resume restores it and rejects an explicit profile switch.

Example: `neat_trackmania.py train --neat-profile linear-output --steps 50000 --population 12 --episodes-per-genome 1 --validation-episodes 2 --seed 0 --out runs/trackmania/neat/linear_s0_pilot`

This is a new algorithm configuration pilot. It preserves the existing environment,
action mapping, reward and 1,000-step training episode cap. Keep baseline runs and
report the extra tuning effort. Identity outputs avoid tanh score saturation but do
not guarantee improved driving or use of every action. Do not resume a baseline
population into this profile.
