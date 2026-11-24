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
        # NEAT's own loader, unchanged (owned by the NEAT partner).
        from algorithms.neat_agent import load_policy as load_neat
        return load_neat(path, adapter=adapter), algorithm
    if algorithm in ('DQN', 'PPO'):
        from algorithms.torch_common import policy_from_checkpoint
        return policy_from_checkpoint(saved, adapter), algorithm
    raise ValueError(f'Unrecognized checkpoint: {path}')
