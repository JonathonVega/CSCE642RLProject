"""DQN/PPO on a fake Trackmania adapter; the live game is not exercised."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import gymnasium as gym
import numpy as np
from algorithms import load_policy, torch_common
from experiments.trackmania_match import differences


class FakeEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (83,), np.float32)
    action_space = gym.spaces.Discrete(9)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.zeros(83, np.float32), {}

    def step(self, action):
        self.t += 1
        return np.full(83, self.t / 100, np.float32), float(action == 4), self.t % 37 == 0, False, {}


def fake_adapter():
    from environments import trackmania
    return SimpleNamespace(__name__='environments.trackmania', SPEC=trackmania.SPEC,
                           live_config=lambda: ({'ENV': {}}, 'hash'), success=trackmania.success,
                           check_protocol=trackmania.check_protocol,
                           make_environment=lambda render=False, **_: FakeEnv())


class TrackmaniaGradientChecks(unittest.TestCase):
    def test_train_load_and_reward_hash(self):
        for name in ('dqn', 'ppo'):
            with tempfile.TemporaryDirectory() as folder, \
                    patch('experiments.trackmania_match.require_match'):
                out, adapter = Path(folder) / 'run', fake_adapter()
                args = SimpleNamespace(out=out, resume=None, seed=0, steps=2500,
                                       episodes_per_round=12, validation_episodes=2)
                torch_common.train(args, adapter, name)
                _, algorithm = load_policy(out / 'best_policy.pkl', adapter)
                self.assertEqual(algorithm, name.upper())
                args.resume, args.steps = out / 'training_state.pkl', 2700
                adapter.live_config = lambda: ({'ENV': {}}, 'other')
                with self.assertRaisesRegex(ValueError, 'Reward recording'):
                    load_policy(out / 'best_policy.pkl', adapter)
                with self.assertRaisesRegex(ValueError, 'Reward recording'):
                    torch_common.train(args, adapter, name)

    def test_ppo_updates_only_between_episodes(self):
        hp = dict(torch_common.load_hyperparameters('ppo', fake_adapter()), rollout_steps=4,
                  episode_end_slack=10, minibatch_size=4, update_epochs=1)
        agent = torch_common.make_agent('ppo', 83, 9, hp, 0)
        x = np.zeros(83, np.float32)
        for step in range(7):
            action = agent.act(x)
            agent.observe(SimpleNamespace(observation=x, action=action, reward=1.0, next_observation=x,
                                          terminated=step == 6, truncated=False))
            self.assertEqual(agent.rollouts, int(step == 6))

    def test_mismatch_is_reported(self):
        ref = dict(tmrl_environment={'A': {'B': 1}}, reward_sha256='x')
        self.assertEqual(differences({'A': {'B': 1}}, 'x', ref), [])
        self.assertEqual(len(differences({'A': {'B': 2}}, 'y', ref)), 2)


if __name__ == '__main__':
    unittest.main()
