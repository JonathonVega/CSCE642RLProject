"""Checkpoint dispatch. Algorithm modules load lazily, so NEAT-only use never imports torch."""
import pickle
from pathlib import Path


def load_policy(path, adapter):
    """Load a trusted frozen policy; returns (callable(observation) -> action, algorithm name)."""
    with Path(path).open('rb') as f:
        saved = pickle.load(f)
    # NEAT checkpoints predate the algorithm field.
    algorithm = saved.get('algorithm', 'NEAT') if isinstance(saved, dict) else None
    if algorithm == 'NEAT':
        from algorithms.neat_agent import policy_from_checkpoint
    elif algorithm in ('DQN', 'PPO'):
        from algorithms.torch_common import policy_from_checkpoint
    else:
        raise ValueError(f'Unrecognized checkpoint: {path}')
    return policy_from_checkpoint(saved, adapter), algorithm
