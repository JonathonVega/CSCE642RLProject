"""Episode execution shared by NEAT, future gradient agents and evaluation."""
from dataclasses import dataclass
from typing import Callable, Protocol
import numpy as np
from environments.cartpole import success as cartpole_success


class Policy(Protocol):
    def __call__(self, observation: np.ndarray) -> int: ...


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool


def run_episode(env, policy: Policy, seed, *, on_transition: Callable | None = None,
                success_fn=cartpole_success):
    """Callbacks are for training only; evaluation never installs one.

    Optional policy.reset() clears recurrent state at each episode boundary.
    Termination and truncation remain separate so trainers can bootstrap correctly.
    The environment adapter must impose its episode time limit.
    """
    state, _ = env.reset(seed=int(seed))
    if hasattr(policy, 'reset'):
        policy.reset()
    total, steps = 0.0, 0
    while True:
        action = int(policy(state))
        if not env.action_space.contains(action):
            raise ValueError(f'Policy returned invalid action: {action}')
        previous = np.array(state, copy=True) if on_transition is not None else None
        next_state, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += float(reward)
        if on_transition is not None:
            on_transition(Transition(previous, action, float(reward),
                          np.array(next_state, copy=True), bool(terminated), bool(truncated)))
        state = next_state
        if terminated or truncated:
            result = dict(env_seed=int(seed), return_=total, steps=steps,
                        success=bool(success_fn(steps, terminated, truncated, info)),
                        terminated=bool(terminated), truncated=bool(truncated))

            if 'coverage' in info:
                result['coverage'] = float(info['coverage'])
                result['completion_steps'] = steps if result['success'] else None
            return result
