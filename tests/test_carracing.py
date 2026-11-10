import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.carracing import CONTROLS, features, make_environment, success


class RacingChecks(unittest.TestCase):
    def test_nine_actions(self):
        self.assertEqual(len(set(map(tuple, CONTROLS))), 9)
        self.assertEqual(set(CONTROLS[:, 0]), {-1, 0, 1})
        self.assertEqual(set(map(tuple, CONTROLS[:, 1:])), {(0, 0), (1, 0), (0, 1)})

    def test_features_and_completion(self):
        road = np.full((96, 96, 3), 100, dtype=np.uint8)
        grass = np.full_like(road, [0, 200, 0])
        road_features = features(road, 50)
        self.assertEqual(road_features.shape, (14,))
        self.assertEqual(road_features[-1], 0.5)
        self.assertTrue(np.all(road_features[:13] > features(grass, 50)[:13]))
        self.assertFalse(success(1000, False, True, {}))
        self.assertFalse(success(5, True, False, {'lap_finished': False}))
        self.assertTrue(success(500, True, False, {'lap_finished': True}))

    def test_real_environment_controls_and_seed_reproducibility(self):
        env = make_environment()
        try:
            a, _ = env.reset(seed=12)
            self.assertTrue(env.observation_space.contains(a))
            first = [env.step(4) for _ in range(20)]
            b, _ = env.reset(seed=12)
            second = [env.step(4) for _ in range(20)]
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(first[-1][0], second[-1][0])
            self.assertEqual(first[-1][1], second[-1][1])
            self.assertGreater(first[-1][0][-1], 0)
            self.assertIn('coverage', first[-1][4])
            for action in range(9):
                obs, *_ = env.step(action)
                self.assertTrue(env.observation_space.contains(obs))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
