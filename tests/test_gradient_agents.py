"""DQN/PPO integration checks on real CartPole episodes, mirroring the NEAT checks."""
import csv
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class GradientAgentChecks(unittest.TestCase):
    def run_cli(self, script, *args, ok=True):
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                                capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def check_algorithm(self, name):
        script = f'{name}_cartpole.py'
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            base = Path(folder)
            continuous, resumed = base / 'continuous', base / 'resumed'
            flags = ['--episodes-per-round', 8, '--validation-episodes', 2, '--seed', 0]
            self.run_cli(script, 'train', *flags, '--steps', 3000, '--out', continuous)
            self.run_cli(script, 'train', *flags, '--steps', 1500, '--out', resumed)
            self.run_cli(script, 'train', '--steps', 3000, '--resume',
                         resumed / 'training_state.pkl', '--out', resumed)
            # Same learning trajectory, even when split into two invocations.
            for log in ['training_episodes.csv', 'validation_episodes.csv']:
                self.assertEqual((continuous / log).read_text(), (resumed / log).read_text())
            summary = json.loads((resumed / 'summary.json').read_text())
            self.assertEqual(summary['algorithm'], name.upper())
            self.assertGreaterEqual(summary['training_steps'], 3000)
            for log, counter in [('training_episodes.csv', 'training_steps'),
                                 ('validation_episodes.csv', 'validation_steps')]:
                with (resumed / log).open() as f:
                    self.assertEqual(sum(int(row['steps']) for row in csv.DictReader(f)), summary[counter])
            with (resumed / 'training_episodes.csv').open() as f:
                rows = list(csv.DictReader(f))
            # Every training episode uses a seed from the shared training pool.
            self.assertTrue(all(0 <= int(r['env_seed']) < 100 for r in rows))
            with (resumed / 'validation_episodes.csv').open() as f:
                seeds = {int(r['env_seed']) for r in csv.DictReader(f)}
            self.assertEqual(seeds, {10000, 10001})
            checkpoint = resumed / 'best_policy.pkl'
            before = checkpoint.read_bytes()
            self.run_cli(script, 'evaluate', '--checkpoint', checkpoint, '--episodes', 3, '--out', base / 'eval')
            self.assertEqual(before, checkpoint.read_bytes())
            evaluation = json.loads((base / 'eval/summary.json').read_text())
            self.assertEqual(evaluation['algorithm'], name.upper())
            self.assertEqual(evaluation['seeds'], [20000, 20001, 20002])
            # Any entry point evaluates any algorithm's checkpoint with the same evaluator.
            self.run_cli('neat_cartpole.py', 'evaluate', '--checkpoint', checkpoint,
                         '--episodes', 1, '--out', base / 'eval_shared')
            # Existing results are protected; training state is not a policy.
            self.run_cli(script, 'train', *flags, '--steps', 3000, '--out', resumed, ok=False)
            self.run_cli(script, 'evaluate', '--checkpoint', resumed / 'training_state.pkl',
                         '--episodes', 1, '--out', base / 'bad', ok=False)

    def test_dqn(self):
        self.check_algorithm('dqn')

    def test_ppo(self):
        self.check_algorithm('ppo')

    def test_greedy_policy_rejects_other_environment(self):
        from algorithms.torch_common import policy_from_checkpoint
        from environments import carracing_v2
        saved = dict(kind='policy', environment='CartPole-v1')
        with self.assertRaises(ValueError):
            policy_from_checkpoint(saved, carracing_v2)


if __name__ == '__main__':
    unittest.main()
