"""Record frozen Trackmania policy inputs/actions without training or replay saving."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from algorithms.neat_agent import load_policy
from environments import trackmania as adapter
from experiments.artifacts import fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--max-episode-steps', type=int, default=2500)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_episode_steps < 1:
        parser.error('Episode count and limit must be positive.')
    policy = load_policy(args.checkpoint, adapter=adapter)
    cfg, digest = adapter.live_config()
    if cfg['ENV']['RTGYM_CONFIG'].get('interface_kwargs', {}).get('save_replays', False):
        parser.error('Disable replay saving before diagnostics.')
    fresh(args.out)
    print('Focus the loaded tmrl-train game now. Starting in 8 seconds.', flush=True)
    time.sleep(8)
    env = adapter.make_environment(max_episode_steps=args.max_episode_steps)
    results = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            rows = []
            total = 0.0
            started = time.perf_counter()
            for step in range(1, args.max_episode_steps + 1):
                action = policy(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                row = dict(step=step, elapsed_seconds=time.perf_counter()-started,
                           action=int(action), action_name=adapter.ACTION_NAMES[action],
                           speed=float(obs[0]*1000), next_speed=float(next_obs[0]*1000),
                           reward=float(reward), return_so_far=total,
                           terminated=bool(terminated), truncated=bool(truncated))
                row.update({f'input_{i}':float(value) for i,value in enumerate(obs)})
                rows.append(row)
                obs = next_obs
                if terminated or truncated:
                    break
            # Buffer the trace during driving so disk writes cannot slow control.
            with (args.out/f'episode-{episode:03d}-trace.csv').open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            result = dict(episode=episode,steps=len(rows),return_=total,
                          success=bool(info.get('lap_finished',False)),
                          terminated=bool(terminated),truncated=bool(truncated),
                          action_counts={name:sum(r['action_name']==name for r in rows)
                                         for name in adapter.ACTION_NAMES})
            results.append(result)
            summary = dict(checkpoint=str(args.checkpoint),reward_sha256=digest,
                           max_episode_steps=args.max_episode_steps,episodes=results,
                           note='Frozen-policy diagnostic on manually loaded map; no collision sensor. Input columns are normalized policy inputs.')
            (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
            print(json.dumps(result),flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
