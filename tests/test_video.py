import sys
import csv
from pathlib import Path
import tempfile
import unittest
import gymnasium as gym
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments import cartpole, carracing
from evaluation.evaluate import evaluate_policy


class VideoChecks(unittest.TestCase):
    def test_both_adapters_preserve_results_and_encode_each_episode(self):
        for adapter in (cartpole, carracing):
            with self.subTest(environment=adapter.SPEC.environment):
                def factory(**kwargs):
                    return gym.wrappers.TimeLimit(adapter.make_environment(**kwargs), 20)
                action = 0 if adapter is cartpole else 4
                with tempfile.TemporaryDirectory() as directory:
                    common = dict(algorithm='test', seeds=[10000, 10001], env_factory=factory,
                                  success_fn=adapter.success, protocol=adapter.SPEC.to_dict())
                    root = Path(directory)
                    plain = evaluate_policy(lambda obs: action, out=root/'plain', **common)
                    video = evaluate_policy(lambda obs: action, out=root/'video', record_video=True, **common)
                    for key in ['mean_return', 'success_rate', 'evaluation_steps']:
                        self.assertEqual(plain[key], video[key])
                    self.assertEqual((root/'plain/episodes.csv').read_text(),
                                     (root/'video/episodes.csv').read_text())
                    self.assertEqual(len(video['videos']), 2)
                    with (root/'video/episodes.csv').open() as stream:
                        episodes = list(csv.DictReader(stream))
                    for item, episode in zip(video['videos'], episodes):
                        reader = imageio.get_reader(root/'video'/item['file'])
                        try:
                            self.assertEqual(reader.count_frames(), int(episode['steps']) + 1)
                            self.assertEqual(reader.get_meta_data()['fps'], 50)
                            self.assertEqual(reader.get_data(0).shape[2], 3)
                        finally:
                            reader.close()


if __name__ == '__main__':
    unittest.main()
