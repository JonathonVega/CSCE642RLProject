"""Shared CartPole contract. Keep algorithm choices out of this module."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import gymnasium as gym


@dataclass(frozen=True)
class CartPoleSpec:
    environment: str
    max_episode_steps: int
    observation: str
    actions: list
    reward: str
    train_seed_start: int
    train_seed_count: int
    validation_seed_start: int
    validation_episodes: int
    test_seed_start: int
    test_episodes: int
    training_steps: int
    performance_threshold: float

    def to_dict(self):
        return asdict(self)


SPEC = CartPoleSpec(**json.loads((Path(__file__).resolve().parents[1] /
                                'configs/cartpole.json').read_text()))
if SPEC.environment != 'CartPole-v1' or SPEC.actions != ['left', 'right']:
    raise ValueError('This adapter supports only native CartPole left/right actions.')
if min(SPEC.max_episode_steps, SPEC.train_seed_count, SPEC.validation_episodes,
       SPEC.test_episodes, SPEC.training_steps) <= 0:
    raise ValueError('Episode limits, seed counts and budgets must be positive.')
if not (0 <= SPEC.train_seed_start < SPEC.train_seed_start + SPEC.train_seed_count
        <= SPEC.validation_seed_start < SPEC.validation_seed_start + SPEC.validation_episodes
        <= SPEC.test_seed_start):
    raise ValueError('Training, validation and test seed ranges must be disjoint.')


def make_environment(render=False, *, render_mode=None):
    return gym.make(SPEC.environment, max_episode_steps=SPEC.max_episode_steps,
                    render_mode=render_mode if render_mode is not None else ('human' if render else None))


def success(steps, terminated, truncated, info):
    """Survive the agreed time limit without physical failure."""
    return steps == SPEC.max_episode_steps and not terminated


def check_protocol(checkpoint):
    """Reject incompatible observations/episode rules, including old pilot changes."""
    saved = checkpoint.get('protocol')
    if saved is None:
        # Legacy starter checkpoints have exactly this environment contract.
        if SPEC.environment != 'CartPole-v1' or SPEC.max_episode_steps != 500:
            raise ValueError('Legacy checkpoint requires original CartPole protocol.')
        return
    if saved != SPEC.to_dict():
        raise ValueError('Checkpoint protocol differs from configs/cartpole.json; restore its original settings.')
