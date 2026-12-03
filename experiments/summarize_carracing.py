"""Summarize the existing held-out CarRacing runs without selecting policies."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/carracing'

def main():
    groups = [('NEAT', 'neat', ''), ('DQN baseline', 'dqn', ''),
              ('DQN tuned', 'dqn', 'tuned_'), ('PPO', 'ppo', '')]
    records = []
    reference = None
    for label, algorithm, prefix in groups:
        for seed in range(3):
            training = BASE / algorithm / f'{prefix}s{seed}_train'
            if algorithm == 'neat' and seed == 0:
                training = ROOT / 'runs/neat_carracing_v2_s0_pilot'
            train = json.loads((training / 'summary.json').read_text())
            for limit, suffix in [(1000, ''), (2500, '_limit2500')]:
                folder = BASE / algorithm / f'{prefix}s{seed}_test{suffix}'
                d = json.loads((folder / 'summary.json').read_text())
                assert d['episodes'] == 30 and d['seeds'] == list(range(20000, 20030)), folder
                assert d['protocol']['max_episode_steps'] == limit, folder
                shared = {k:d['protocol'][k] for k in ('environment','observation','actions','reward','lap_complete_percent')}
                if reference is None: reference = shared
                assert shared == reference, f'Protocol mismatch: {folder}'
                records.append(dict(algorithm=label,seed=seed,limit=limit,
                    actual_training_steps=train['training_steps'],
                    validation_steps=train['validation_steps'],
                    mean_return=d['mean_return'], episode_return_std=d['episode_return_std'],
                    success_rate=d['success_rate'],completed_laps=round(d['success_rate']*30),
                    mean_coverage=d.get('mean_coverage'),
                    source=str(folder.relative_to(ROOT)).replace('\\','/')))
    lines=['# CarRacing held-out comparison', '',
           'Frozen best-validation policies evaluated on tracks 20000–20029. Three independent training seeds per algorithm; 30 episodes per seed and limit. These results are separate from the earlier validation-track diagnostics.', '',
           '| Algorithm | Episode limit | Mean return | SD across three seed means | Completed laps | Mean coverage |',
           '|---|---:|---:|---:|---:|---:|']
    for label,_,_ in groups:
        for limit in (1000,2500):
            rs=[r for r in records if r['algorithm']==label and r['limit']==limit]
            means=[r['mean_return'] for r in rs]
            lines.append(f"| {label} | {limit} | {statistics.mean(means):.2f} | {statistics.stdev(means):.2f} | {sum(r['completed_laps'] for r in rs)}/90 | {statistics.mean(r['mean_coverage'] for r in rs):.1%} |")
    lines += ['', '## Individual runs', '', '| Algorithm | Seed | Actual training steps | Validation steps | Return at 1,000 | Return at 2,500 | Laps at 2,500 |', '|---|---:|---:|---:|---:|---:|---:|']
    for label,_,_ in groups:
        for seed in range(3):
            short,long=[next(r for r in records if r['algorithm']==label and r['seed']==seed and r['limit']==limit) for limit in (1000,2500)]
            lines.append(f"| {label} | {seed} | {short['actual_training_steps']:,} | {short['validation_steps']:,} | {short['mean_return']:.2f} | {long['mean_return']:.2f} | {long['completed_laps']}/30 |")
    lines += ['', '## Interpretation and limits', '',
        '- Training target was 250,000 interactions; actual counts differ because complete generations/rounds were evaluated. Validation interactions are reported separately.',
        '- Return depends on the episode limit. Compare algorithms within each limit, not across limits as evidence of learning.',
        '- SD is the sample standard deviation of three training-seed means, not the episode-level SD or a confidence interval. The 90 episodes do not constitute 90 independently trained agents.',
        '- Tuned DQN is separate from baseline DQN. PPO tuning selected its original configuration; its existing baseline runs are reused, not counted as additional independent evidence.',
        '- Hyperparameter tuning and development effort were not identical across algorithms. Report that limitation; these results do not establish universal algorithm superiority.',
        '- NEAT evaluations used the original saved checkpoints without training or test-based selection. Their provenance files include checkpoint hashes.',
        '- Gymnasium version is 1.2.3 for these runs. NumPy and learning-library versions differ between computers and are recorded in each training run.json.',
        '', 'Machine-readable per-seed results: [comparison_summary.json](comparison_summary.json).', '']
    (BASE/'comparison_summary.json').write_text(json.dumps(records,indent=2))
    (BASE/'COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
