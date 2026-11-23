"""Frozen evaluation independent of the algorithm's checkpoint format."""
import json
from functools import partial
import numpy as np
from environments.cartpole import SPEC, make_environment
from evaluation.episodes import run_episode
from experiments.artifacts import append, fresh


def evaluate_policy(policy, *, algorithm, out, seeds, env_factory=make_environment,
                    render=False, checkpoint=None, success_fn=None, protocol=None, record_video=False, diagnostics=False):
    """Partner agents supply a frozen callable; no learning callback is invoked."""
    if diagnostics and (not record_video or not protocol or protocol.get('environment') != 'CarRacing-v3'):
        raise ValueError('Diagnostics require CarRacing and --record-video.')
    seeds = list(seeds)
    if not seeds:
        raise ValueError('Evaluation needs at least one seed.')
    if record_video:
        # Validate encoder availability before creating an output folder.
        import imageio.v2
        import imageio_ffmpeg
        imageio_ffmpeg.get_ffmpeg_exe()
    fresh(out)
    recorder = None
    env = env_factory(render_mode='rgb_array') if record_video else env_factory(render=render)
    if record_video:
        from evaluation.video import EpisodeVideo
        try:
            recorder = EpisodeVideo(env, out / 'videos', diagnostics=diagnostics)
            env = recorder
            if render:
                from gymnasium.wrappers import HumanRendering
                env = HumanRendering(env)
        except BaseException:
            env.close()
            raise
    results = []
    try:
        for seed in seeds:
            kwargs = {} if success_fn is None else {'success_fn': success_fn}
            result = run_episode(env, policy, seed, **kwargs)
            results.append(result)
            append(out / 'episodes.csv', result)
    finally:
        env.close()
    summary = dict(environment=env.spec.id, algorithm=algorithm,
                   protocol=SPEC.to_dict() if protocol is None else protocol,
                   checkpoint=str(checkpoint) if checkpoint else None,
                   seed_start=seeds[0], seeds=seeds, episodes=len(seeds),
                   mean_return=float(np.mean([r['return_'] for r in results])),
                   episode_return_std=float(np.std([r['return_'] for r in results])),
                   success_rate=float(np.mean([r['success'] for r in results])),
                   evaluation_steps=sum(r['steps'] for r in results))
    if any('coverage' in r for r in results):
        summary['mean_coverage'] = float(np.mean([r['coverage'] for r in results]))
        completed = [r['steps'] for r in results if r['success']]
        summary['mean_completion_steps'] = float(np.mean(completed)) if completed else None
    if recorder is not None:
        summary['videos'] = recorder.videos
        summary['video_fps'] = recorder.metadata.get('render_fps', 50)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def evaluate(args, adapter=None):
    if adapter is None:
        from environments import cartpole as adapter
    SPEC = adapter.SPEC
    if args.checkpoint:
        from algorithms.neat_agent import load_policy
        act = load_policy(args.checkpoint, adapter=adapter)
    else:
        rng = np.random.default_rng(args.seed)
        act = lambda _: int(rng.integers(len(SPEC.actions)))
    protocol = SPEC.to_dict()
    env_factory = adapter.make_environment
    limit = getattr(args, 'max_episode_steps', None)
    if limit is not None:
        if protocol['environment'] != 'Trackmania2020' or limit < 1:
            raise ValueError('Episode-limit override requires Trackmania and a positive limit.')
        env_factory = partial(env_factory, max_episode_steps=limit)
        protocol.update(max_episode_steps=limit,
                        benchmark_max_episode_steps=SPEC.max_episode_steps,
                        evaluation_kind='episode_limit_diagnostic')
    summary = evaluate_policy(act, algorithm='NEAT' if args.checkpoint else 'random',
                              out=args.out, seeds=range(args.seed_start, args.seed_start + args.episodes),
                              render=args.render, checkpoint=args.checkpoint,
                              env_factory=env_factory, success_fn=adapter.success,
                              protocol=protocol, record_video=getattr(args, 'record_video', False),
                              diagnostics=getattr(args, 'diagnostics', False))
    print(json.dumps(summary, indent=2))
