import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import gymnasium as gym

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.cartpole import SPEC, make_environment
from evaluation.episodes import run_episode
from evaluation.evaluate import evaluate_policy


class TinyEnvironment:
    action_space = gym.spaces.Discrete(2)

    def reset(self, seed):
        self.state = np.zeros(4)
        self.count = 0
        return self.state, {}

    def step(self, action):
        self.state[:] += 1
        self.count += 1
        return self.state, 1.0, False, self.count == 2, {}


class SharedChecks(unittest.TestCase):
    def test_transition_copies_and_truncation(self):
        transitions = []
        result = run_episode(TinyEnvironment(), lambda state: 0, 1,
                             on_transition=transitions.append)
        self.assertTrue(result['truncated'])
        self.assertFalse(result['terminated'])
        self.assertEqual(result['steps'], 2)
        self.assertTrue(transitions[-1].truncated)
        self.assertFalse(transitions[-1].terminated)
        np.testing.assert_array_equal(transitions[0].observation, np.zeros(4))
        np.testing.assert_array_equal(transitions[0].next_observation, np.ones(4))

    def test_recurrent_reset_and_invalid_action(self):
        class Policy:
            resets = 0
            def reset(self): self.resets += 1
            def __call__(self, state): return 0
        act = Policy()
        run_episode(TinyEnvironment(), act, 0)
        run_episode(TinyEnvironment(), act, 0)
        self.assertEqual(act.resets, 2)
        with self.assertRaises(ValueError):
            run_episode(TinyEnvironment(), lambda state: 5, 0)

    def test_other_algorithm_can_use_shared_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = evaluate_policy(lambda state: int(state[2] > 0),
                algorithm='interface-test', out=Path(folder) / 'eval', seeds=[20000, 20001])
            self.assertEqual(summary['algorithm'], 'interface-test')
            self.assertEqual(summary['episodes'], 2)
            self.assertGreater(summary['evaluation_steps'], 0)

    def test_adapter_shape_and_time_limit(self):
        env = make_environment()
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs.shape, (4,))
            self.assertEqual(env.action_space.n, 2)
            self.assertEqual(env.spec.max_episode_steps, SPEC.max_episode_steps)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
