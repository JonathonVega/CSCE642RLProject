"""Shared nine-action CarRacing adapter with 13 visual ranges and vehicle speed."""
import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import numpy as np


class RacingSpec(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


SPEC = RacingSpec(**json.loads((Path(__file__).resolve().parents[1] /
                               'configs/carracing.json').read_text()))
# Gymnasium native control order is steering, gas, brake.
CONTROLS = np.array([(steer, gas, brake) for steer in [-1, 0, 1]
                     for gas, brake in [(0, 0), (1, 0), (0, 1)]], dtype=np.float32)
ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 13)
DISTANCES = np.arange(5, 61)
RAY_X = np.rint(48 + np.sin(ANGLES[:, None]) * DISTANCES).astype(int)
RAY_Y = np.rint(65 - np.cos(ANGLES[:, None]) * DISTANCES).astype(int)
VALID = (RAY_X >= 0) & (RAY_X < 96) & (RAY_Y >= 0) & (RAY_Y < 84)


def features(image, speed):
    """Screen-space road ranges, not physical lidar; no track coordinates used."""
    rgb = np.asarray(image, dtype=np.float32)
    if rgb.shape != (96, 96, 3):
        raise ValueError(f'Expected 96x96 RGB observation, got {rgb.shape}')
    road = (np.ptp(rgb, axis=2) < 20) & (rgb.mean(axis=2) > 50) & (rgb.mean(axis=2) < 200)
    hits = road[np.clip(RAY_Y, 0, 95), np.clip(RAY_X, 0, 95)] & VALID
    # The first non-road sample ends a ray; all-road rays saturate at 60 pixels.
    stop = np.where((~hits).any(axis=1), (~hits).argmax(axis=1), len(DISTANCES) - 1)
    ranges = DISTANCES[stop].astype(np.float32) / 60.0
    return np.concatenate([ranges, [np.clip(speed / 100.0, 0, 1)]]).astype(np.float32)


class RacingAdapter(gym.Wrapper):
    def __init__(self, render=False, *, render_mode=None):
        super().__init__(gym.make('CarRacing-v3', continuous=True, domain_randomize=False,
                        lap_complete_percent=SPEC.lap_complete_percent,
                        max_episode_steps=SPEC.max_episode_steps,
                        render_mode=render_mode if render_mode is not None else ('human' if render else None)))
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(0, 1, shape=(14,), dtype=np.float32)

    def encode(self, image):
        speed = float(np.linalg.norm(self.unwrapped.car.hull.linearVelocity))
        state = features(image, speed)
        self.diagnostic_image = image.copy()
        self.diagnostic_state = state.copy()
        self.diagnostic_speed = speed
        return state

    def reset(self, *, seed=None, options=None):
        self.diagnostic_step = 0
        self.diagnostic_action = None
        self.diagnostic_return = 0.0
        self.diagnostic_coverage = 0.0
        image, info = self.env.reset(seed=seed, options=options)
        return self.encode(image), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid discrete racing action: {action}')
        image, reward, terminated, truncated, info = self.env.step(CONTROLS[int(action)].copy())
        info = dict(info)
        # Coverage is evaluation metadata only, never a policy feature or custom reward.
        info['coverage'] = self.unwrapped.tile_visited_count / len(self.unwrapped.track)
        self.diagnostic_step += 1
        self.diagnostic_action = int(action)
        self.diagnostic_return += float(reward)
        self.diagnostic_coverage = info['coverage']
        return self.encode(image), reward, terminated, truncated, info

    def diagnostic_data(self):
        return dict(image=self.diagnostic_image, state=self.diagnostic_state,
                    speed=self.diagnostic_speed, step=self.diagnostic_step,
                    action=self.diagnostic_action, return_=self.diagnostic_return,
                    coverage=self.diagnostic_coverage)


def make_environment(render=False, *, render_mode=None):
    return RacingAdapter(render, render_mode=render_mode)


def success(steps, terminated, truncated, info):
    return bool(info.get('lap_finished', False))


def check_protocol(checkpoint):
    if checkpoint.get('protocol') != SPEC.to_dict():
        raise ValueError('CarRacing checkpoint protocol does not match configs/carracing.json.')
