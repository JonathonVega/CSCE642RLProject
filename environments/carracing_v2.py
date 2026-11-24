"""Versioned recovery observations; v1 controls, physics and rewards are unchanged."""
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from environments import carracing as v1

INPUT_SIZE = 66
NEAT_CONFIG = 'neat_carracing_v2.ini'
SPEC = v1.RacingSpec(**json.loads((Path(__file__).resolve().parents[1] /
                                  'configs/carracing_v2.json').read_text()))
success = v1.success


def recovery_mask(image):
    scene = np.asarray(image, dtype=np.float32)[:84]
    road = (np.ptp(scene, axis=2) < 20) & (scene.mean(axis=2) > 50) & (scene.mean(axis=2) < 200)
    # Fixed camera centers the car here; its gray pixels are not road.
    road[67:84, 43:54] = False
    return road


def recovery_features(image):
    """Visible-road occupancy + nearest visible road, including disconnected pixels.

    No hidden simulator geometry is used. HUD pixels are explicitly excluded.
    Empty scene: zero coordinates/distance and a zero presence flag.
    """
    road = recovery_mask(image)
    grid = road.reshape(6, 14, 8, 12).mean(axis=(1, 3)).ravel()
    ys, xs = np.nonzero(road)
    nearest = np.zeros(4, dtype=np.float32)
    if len(xs):
        distances = (xs - 48)**2 + (ys - 65)**2
        index = np.argmin(distances)
        nearest[:] = [xs[index] / 95, ys[index] / 83,
                      min(float(np.sqrt(distances[index])) / 120, 1), 1]
    return np.concatenate([grid, nearest]).astype(np.float32)


def features(image, speed):
    legacy = v1.features(image, speed)
    return np.concatenate([legacy[:13], recovery_features(image), legacy[-1:]]).astype(np.float32)


class RacingAdapter(v1.RacingAdapter):
    def __init__(self, render=False, *, render_mode=None, max_episode_steps=None):
        # Explicit v2 protocol construction; do not silently inherit editable v1 limits.
        # max_episode_steps overrides the limit only for extended evaluation, never training.
        gym.Wrapper.__init__(self, gym.make(SPEC.environment, continuous=True,
            domain_randomize=False, lap_complete_percent=SPEC.lap_complete_percent,
            max_episode_steps=max_episode_steps or SPEC.max_episode_steps,
            render_mode=render_mode if render_mode is not None else ('human' if render else None)))
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(0, 1, shape=(INPUT_SIZE,), dtype=np.float32)

    def encode(self, image):
        speed = float(np.linalg.norm(self.unwrapped.car.hull.linearVelocity))
        state = features(image, speed)
        self.diagnostic_image = image.copy()
        self.diagnostic_state = state.copy()
        self.diagnostic_speed = speed
        return state

    def diagnostic_data(self):
        data = super().diagnostic_data()
        data['recovery_mask'] = recovery_mask(data['image'])
        values = data['state']
        data['recovery'] = dict(nearest_x=float(values[61]), nearest_y=float(values[62]),
                               nearest_distance=float(values[63]), road_visible=float(values[64]))
        data['recovery'].update({f'grid_{i}': float(v) for i, v in enumerate(values[13:61])})
        return data


def make_environment(render=False, *, render_mode=None, max_episode_steps=None):
    return RacingAdapter(render, render_mode=render_mode, max_episode_steps=max_episode_steps)


def check_protocol(checkpoint):
    if checkpoint.get('protocol') != SPEC.to_dict():
        raise ValueError('This command requires a v2 checkpoint matching configs/carracing_v2.json. '
                         'Use neat_carracing.py for old v1 checkpoints; start fresh for v2.')
