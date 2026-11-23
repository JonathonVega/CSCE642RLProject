"""Command parsing only. Algorithm learning loops live in algorithms/."""
import argparse
import pickle
from pathlib import Path
from environments import cartpole
from evaluation.evaluate import evaluate

def main(environment='cartpole'):
    if environment == 'trackmania':
        from environments import trackmania as adapter
    elif environment == 'carracing_v2':
        from environments import carracing_v2 as adapter
    elif environment == 'carracing':
        from environments import carracing as adapter
    else:
        adapter = cartpole
    SPEC = adapter.SPEC
    parser = argparse.ArgumentParser(description=f'{SPEC.environment} experiments (NEAT and random baseline).')
    sub = parser.add_subparsers(dest='command', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('--steps', type=int, default=SPEC.training_steps)
    tr.add_argument('--population', type=int, default=50 if environment == 'cartpole' else 30)
    tr.add_argument('--episodes-per-genome', type=int, default=3)
    tr.add_argument('--validation-episodes', type=int, default=SPEC.validation_episodes)
    tr.add_argument('--seed', type=int, default=0)
    tr.add_argument('--resume', type=Path)
    tr.add_argument('--render', action='store_true', help='Show training and validation episodes')
    tr.add_argument('--out', type=Path, required=True)
    if environment == 'trackmania':
        tr.add_argument('--neat-profile', choices=['baseline', 'linear-output'],
                        help='Fresh-run NEAT variant; resume restores the saved variant')
    for name in ['baseline', 'evaluate']:
        ev = sub.add_parser(name)
        ev.add_argument('--out', type=Path, required=True)
        ev.add_argument('--episodes', type=int, default=SPEC.test_episodes)
        ev.add_argument('--seed-start', type=int, default=SPEC.test_seed_start)
        ev.add_argument('--seed', type=int, default=0)
        ev.add_argument('--render', action='store_true')
        ev.add_argument('--record-video', action='store_true', help='Save one MP4 per episode under OUT/videos')
        if environment in ('carracing', 'carracing_v2'):
            ev.add_argument('--diagnostics', action='store_true', help='Add observation/ray overlays and per-step CSV traces; requires --record-video')
        if environment == 'trackmania':
            ev.add_argument('--max-episode-steps', type=int, help='Override the episode limit for evaluation only')
        if name == 'evaluate':
            ev.add_argument('--checkpoint', type=Path, required=True)
        else:
            ev.set_defaults(checkpoint=None)
    args = parser.parse_args()
    if environment == 'trackmania':
        limit = getattr(args, 'max_episode_steps', None)
        if limit is not None and limit < 1:
            parser.error('--max-episode-steps must be positive.')
        if getattr(args, 'resume', None) and getattr(args, 'neat_profile', None):
            parser.error('Resume restores its saved NEAT profile; omit --neat-profile.')
        if getattr(args, 'record_video', False):
            parser.error('Trackmania uses live game capture and in-game replays. See TRACKMANIA.md.')
        if hasattr(adapter, 'live_config'):
            adapter.live_config()
        import time
        print('Load tmrl-train and focus the game. Starting in 8 seconds.', flush=True)
        time.sleep(8)
    try:
        if args.seed < 0:
            raise ValueError('Seed must be nonnegative.')
        if args.command == 'train':
            if args.steps < 1 or args.population < 4 or not 1 <= args.episodes_per_genome <= SPEC.train_seed_count or not 1 <= args.validation_episodes <= SPEC.test_seed_start - SPEC.validation_seed_start:
                raise ValueError('Need steps > 0, population >= 4, 1..100 episodes per genome, validation episodes > 0.')
            if args.resume:
                # Avoid overwriting interrupted/extra logs: require an intact committed run.
                with args.resume.open('rb') as f:
                    saved = pickle.load(f)
                for name, size in saved.get('log_offsets', {}).items():
                    if (args.out / name).stat().st_size != size:
                        raise ValueError('Logs extend beyond checkpoint (interrupted generation). Preserve these logs before recovery; do not silently replay them.')
            from algorithms.neat_agent import train
            train(args, adapter=adapter)
        else:
            if args.episodes < 1 or args.seed_start < 0:
                raise ValueError('Episodes must be positive and seed-start nonnegative.')
            evaluate(args, adapter=adapter)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
