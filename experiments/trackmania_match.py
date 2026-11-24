"""Read-only check that this computer's TMRL setup equals the recorded NEAT runs'.

Run directly before training: python -m experiments.trackmania_match
DQN/PPO training also calls require_match and refuses to start on a mismatch.
"""
import hashlib
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / 'runs/trackmania/neat/s2_train/run.json'


def flatten(data, prefix=''):
    for key, value in data.items():
        if isinstance(value, dict):
            yield from flatten(value, f'{prefix}{key}.')
        else:
            yield prefix + key, value


def differences(environment, digest, reference):
    local, shared = dict(flatten(environment)), dict(flatten(reference['tmrl_environment']))
    found = [f'{key}: this computer {local.get(key)!r}, NEAT {shared.get(key)!r}'
             for key in sorted(set(local) | set(shared)) if local.get(key) != shared.get(key)]
    if digest != reference['reward_sha256']:
        found.append(f'reward.pkl sha256: this computer {digest}, NEAT {reference["reward_sha256"]}')
    return found


def require_match(environment, digest):
    found = differences(environment, digest, json.loads(REFERENCE.read_text()))
    if found:
        raise ValueError('Trackmania setup differs from the NEAT runs:\n  ' + '\n  '.join(found))


if __name__ == '__main__':
    data = Path.home() / 'TmrlData'
    config = json.loads((data / 'config/config.json').read_text())
    digest = hashlib.sha256((data / 'reward/reward.pkl').read_bytes()).hexdigest()
    issues = differences(config['ENV'], digest, json.loads(REFERENCE.read_text()))
    if not config.get('VIRTUAL_GAMEPAD'):
        issues.append('VIRTUAL_GAMEPAD must be true')
    if not (data / 'reward/project_recording.json').is_file():
        issues.append('reward/project_recording.json is missing')
    print('MATCH' if not issues else 'MISMATCH\n  ' + '\n  '.join(issues))
    raise SystemExit(bool(issues))
