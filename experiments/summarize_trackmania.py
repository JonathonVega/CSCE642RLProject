"""Summarize the matched Trackmania evaluations already saved in runs/."""
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/trackmania'

def main():
    records=[]
    reference=json.loads((BASE/'neat/s2_train/run.json').read_text())
    for algorithm in ('neat','dqn','ppo'):
        for seed in range(3):
            training=json.loads((BASE/algorithm/f's{seed}_train/summary.json').read_text())
            metadata=json.loads((BASE/algorithm/f's{seed}_train/run.json').read_text())
            assert metadata['reward_sha256']==reference['reward_sha256']
            assert metadata['tmrl_environment']==reference['tmrl_environment']
            for limit in (1000,2500):
                if algorithm=='neat':
                    folder=f's{seed}_val_250k_limit{limit}'
                    if seed==2 and limit==1000: folder='s2_val_250k'
                else:
                    folder=f's{seed}_eval_250k'+('' if limit==1000 else '_limit2500')
                path=BASE/algorithm/folder
                d=json.loads((path/'summary.json').read_text())
                assert d['episodes']==5 and d['seeds']==list(range(20000,20005)),path
                assert d['protocol']['max_episode_steps']==limit,path
                for key in ('actions','observation','reward','track'):
                    assert d['protocol'][key]==reference['protocol'][key],(path,key)
                records.append(dict(algorithm=algorithm.upper(),seed=seed,limit=limit,
                    mean_return=d['mean_return'],episode_return_std=d['episode_return_std'],
                    completed_laps=round(d['success_rate']*5),actual_training_steps=training['training_steps'],
                    validation_steps=training['validation_steps'],source=str(path.relative_to(ROOT)).replace('\\','/')))
    lines=['# Trackmania comparison', '',
        'Frozen best-validation policies on the same tmrl-train map and reference reward path. Three independent training seeds, five evaluation attempts per seed at each limit.', '',
        '| Algorithm | Mean return at 1,000 steps | SD across seed means | Laps at 2,500 steps | Mean return at 2,500 steps |',
        '|---|---:|---:|---:|---:|']
    for name in ('NEAT','DQN','PPO'):
        short=[r for r in records if r['algorithm']==name and r['limit']==1000]
        long=[r for r in records if r['algorithm']==name and r['limit']==2500]
        means=[r['mean_return'] for r in short]
        lines.append(f"| {name} | {statistics.mean(means):.2f} | {statistics.stdev(means):.2f} | {sum(r['completed_laps'] for r in long)}/15 | {statistics.mean(r['mean_return'] for r in long):.2f} |")
    lines+=['', '## Per-seed results', '', '| Algorithm | Seed | Training steps | Validation steps | Return at 1,000 | Return at 2,500 | Laps at 2,500 |', '|---|---:|---:|---:|---:|---:|---:|']
    for name in ('NEAT','DQN','PPO'):
        for seed in range(3):
            a,b=[next(r for r in records if r['algorithm']==name and r['seed']==seed and r['limit']==limit) for limit in (1000,2500)]
            lines.append(f"| {name} | {seed} | {a['actual_training_steps']:,} | {a['validation_steps']:,} | {a['mean_return']:.2f} | {b['mean_return']:.2f} | {b['completed_laps']}/5 |")
    lines+=['', '## Scope and limitations', '',
        '- Training used a 250,000-step target and 1,000-step episodes. Actual interaction counts differ because training finishes whole generations/rounds. Validation steps are separate.',
        '- All attempts use the training map. Evaluation seed labels do not select new Trackmania maps; these results measure repeatability, not held-out-map generalization.',
        '- The 1,000-step limit is nominally 50 seconds at 20 Hz; 2,500 steps is nominally 125 seconds. Timing delays can alter elapsed wall time. Early no-progress termination remains enabled.',
        '- Only five attempts per policy were used. SD above is across three independently trained seed means, not across fifteen independent policies.',
        '- Evaluations were collected on different computers and dates. DQN/PPO seeds 1 and 2 were evaluated locally in one batch using a persistent controller. Native resets, rewards, observations, and actions were preserved. Seed 0 results are the existing partner evaluations.',
        '- Each new batch output has a provenance file with an unchanged checkpoint hash. Replay saving was disabled. No training or model selection occurred during evaluation.',
        '- Treat baseline NEAT separately from the exploratory linear-output NEAT pilot. These results do not establish universal algorithm superiority.',
        '', 'Machine-readable results: [comparison_summary.json](comparison_summary.json).', '']
    (BASE/'comparison_summary.json').write_text(json.dumps(records,indent=2))
    (BASE/'COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':
    main()
