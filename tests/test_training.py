"""Integration checks using real CartPole episodes, without rendering."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TrainingChecks(unittest.TestCase):
    def run_cli(self, *args, ok=True):
        result = subprocess.run([sys.executable, str(ROOT / 'neat_cartpole.py'),
                                 *map(str, args)], capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_counting_resume_and_frozen_evaluation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            base = Path(folder)
            continuous, resumed = base / 'continuous', base / 'resumed'
            flags = ['--population', 6, '--episodes-per-genome', 2,
                     '--validation-episodes', 3, '--seed', 0]
            self.run_cli('train', *flags, '--steps', 2000, '--out', continuous)
            self.run_cli('train', *flags, '--steps', 1000, '--out', resumed)
            self.run_cli('train', '--steps', 2000, '--resume', resumed / 'population.pkl', '--out', resumed)
            # Same evolutionary trajectory, even when split into two invocations.
            for name in ['training_episodes.csv', 'validation_episodes.csv']:
                self.assertEqual((continuous / name).read_text(), (resumed / name).read_text())
            summary = json.loads((resumed / 'summary.json').read_text())
            for name, counter in [('training_episodes.csv', 'training_steps'),
                                  ('validation_episodes.csv', 'validation_steps')]:
                with (resumed / name).open() as f:
                    self.assertEqual(sum(int(row['steps']) for row in csv.DictReader(f)), summary[counter])
            checkpoint = resumed / 'best_policy.pkl'
            before = checkpoint.read_bytes()
            self.run_cli('evaluate', '--checkpoint', checkpoint, '--episodes', 5, '--out', base / 'eval')
            self.assertEqual(before, checkpoint.read_bytes())
            evaluation = json.loads((base / 'eval/summary.json').read_text())
            self.assertEqual(evaluation['episodes'], 5)
            self.assertGreater(evaluation['evaluation_steps'], 0)
            # Existing results are protected.
            self.run_cli('train', *flags, '--steps', 2000, '--out', resumed, ok=False)


if __name__ == '__main__':
    unittest.main()
