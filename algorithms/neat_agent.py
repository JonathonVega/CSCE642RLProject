"""NEAT-specific evolution and checkpoint loading; no DQN/PPO dependencies."""
import json
import pickle
import random
import time
from pathlib import Path
from importlib.metadata import version
import neat
import numpy as np
from environments import cartpole
from evaluation.episodes import run_episode as episode
from experiments.artifacts import append, save, fresh

ROOT = Path(__file__).resolve().parents[1]


def policy(genome, config):
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    return lambda state: int(np.argmax(network.activate(state)))


def load_policy(path, adapter=cartpole):
    SPEC = adapter.SPEC
    ENV = SPEC.environment
    """Load a trusted frozen policy; returns callable(observation) -> action index."""
    with Path(path).open('rb') as f:
        saved = pickle.load(f)
    if saved.get('kind') != 'policy' or saved.get('environment') != ENV:
        raise ValueError(f'Expected a {ENV} policy checkpoint.')
    adapter.check_protocol(saved)
    if ENV == 'Trackmania2020' and adapter.live_config()[1] != saved.get('reward_sha256'):
        raise ValueError('Reward recording changed since this policy was saved.')
    return policy(saved['genome'], saved['config'])


def train(args, adapter=cartpole):
    SPEC = adapter.SPEC
    ENV, LIMIT = SPEC.environment, SPEC.max_episode_steps
    env_key = 'trackmania' if ENV == 'Trackmania2020' else ('cartpole' if ENV == 'CartPole-v1' else 'carracing')
    input_size = getattr(adapter, 'INPUT_SIZE', 4 if env_key == 'cartpole' else 14)
    def rollout(env, act, seed):
        return episode(env, act, seed, success_fn=adapter.success)

    out = args.out.resolve()
    if args.resume:
        # Load only checkpoints produced locally or obtained from a trusted partner.
        with args.resume.open('rb') as f:
            state = pickle.load(f)
        if state.get('kind') != 'population' or state['out'] != str(out):
            raise ValueError('Resume needs a population checkpoint and the original output folder.')
        adapter.check_protocol(state)
        if env_key == 'trackmania' and adapter.live_config()[1] != state.get('reward_sha256'):
            raise ValueError('Reward recording changed since this run was saved.')
        population, settings = state['population'], state['settings']
        random.setstate(state['random_state'])
        started = time.perf_counter() - state['wall_seconds']
    else:
        fresh(out)
        settings = dict(seed=args.seed, population=args.population,
                        episodes_per_genome=args.episodes_per_genome,
                        validation_episodes=args.validation_episodes,
                        train_seed_start=SPEC.train_seed_start, train_seed_count=SPEC.train_seed_count,
                        validation_seed_start=SPEC.validation_seed_start, test_seed_start=SPEC.test_seed_start)
        random.seed(args.seed)
        profile = getattr(args, 'neat_profile', None) or 'baseline'
        genome_type = neat.DefaultGenome
        config_name = getattr(adapter, 'NEAT_CONFIG', f'neat_{env_key}.ini')
        if profile == 'linear-output':
            if env_key != 'trackmania':
                raise ValueError('linear-output profile is currently for Trackmania only.')
            from algorithms.neat_genomes import LinearOutputGenome
            genome_type = LinearOutputGenome
            config_name = 'neat_trackmania_linear.ini'
        settings['neat_profile'] = profile
        config = neat.Config(genome_type, neat.DefaultReproduction,
                             neat.DefaultSpeciesSet, neat.DefaultStagnation,
                             str(ROOT / 'configs' / config_name))
        config.pop_size = args.population
        population = neat.Population(config)
        config.save(str(out / 'neat_config.ini'))
        state = dict(protocol=SPEC.to_dict(), kind='population', out=str(out), settings=settings,
                     training_steps=0, validation_steps=0, best_validation=-float('inf'),
                     threshold_steps=None, wall_seconds=0.0)
        started = time.perf_counter()
        metadata = dict(protocol=SPEC.to_dict(), environment=ENV, max_episode_steps=LIMIT,
                        observation=SPEC.observation,
                        actions=SPEC.actions, reward=SPEC.reward,
                        settings=settings,
                        packages={n: version(n) for n in ['gymnasium', 'neat-python', 'numpy']})
        if env_key == 'trackmania':
            live, digest = adapter.live_config()
            metadata['reward_sha256'] = digest
            metadata['tmrl_environment'] = live['ENV']
            state['reward_sha256'] = digest
        (out / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    if args.steps <= state['training_steps']:
        raise ValueError('--steps must exceed the checkpoint training step count.')
    env = adapter.make_environment(render=getattr(args, 'render', False))
    print(f'NEAT on CPU; {ENV}; {input_size} inputs, {len(SPEC.actions)} actions; output: {out}', flush=True)

    def fitness(genomes, config):
        generation = population.generation
        # Same seeds for every genome in this generation; isolated from NEAT RNG.
        rng = np.random.default_rng(np.random.SeedSequence([settings['seed'], generation]))
        seeds = rng.choice(settings['train_seed_count'],
                           size=settings['episodes_per_genome'], replace=False) + settings['train_seed_start']
        for genome_id, genome in genomes:
            returns = []
            act = policy(genome, config)
            for seed in seeds:
                result = rollout(env, act, seed)
                state['training_steps'] += result['steps']
                returns.append(result['return_'])
                append(out / 'training_episodes.csv', dict(generation=generation,
                       genome=genome_id, training_steps=state['training_steps'], **result))
            genome.fitness = float(np.mean(returns))
            if env_key in ('carracing', 'trackmania'):
                print(f'  Genome {genome_id}: fitness={genome.fitness:.1f} steps={state["training_steps"]}', flush=True)
        winner = max(genomes, key=lambda item: item[1].fitness)[1]
        results = []
        act = policy(winner, config)
        for seed in range(settings['validation_seed_start'], settings['validation_seed_start'] + settings['validation_episodes']):
            result = rollout(env, act, seed)
            state['validation_steps'] += result['steps']
            results.append(result)
            append(out / 'validation_episodes.csv', dict(generation=generation,
                   training_steps=state['training_steps'], **result))
        mean = float(np.mean([r['return_'] for r in results]))
        snapshot = dict(protocol=SPEC.to_dict(), kind='policy', environment=ENV, genome=winner, config=config,
                        generation=generation, training_steps=state['training_steps'],
                        validation_return=mean)
        if env_key == 'trackmania':
            snapshot['reward_sha256'] = state['reward_sha256']
        save(out / 'last_policy.pkl', snapshot)
        if mean > state['best_validation']:
            state['best_validation'] = mean
            save(out / 'best_policy.pkl', snapshot)
        if mean >= SPEC.performance_threshold and state['threshold_steps'] is None:
            state['threshold_steps'] = state['training_steps']
        append(out / 'generations.csv', dict(generation=generation,
               training_steps=state['training_steps'], validation_steps=state['validation_steps'],
               mean_fitness=float(np.mean([g.fitness for _, g in genomes])),
               best_fitness=winner.fitness, validation_return=mean,
               validation_success=float(np.mean([r['success'] for r in results])),
               nodes=len(winner.nodes), connections=len(winner.connections),
               wall_seconds=time.perf_counter() - started))
        print(f'Generation {generation}: steps={state["training_steps"]} '
              f'fitness={winner.fitness:.1f} validation={mean:.1f} '
              f'best_validation={state["best_validation"]:.1f}', flush=True)

    # Never compare partial episode or partial generation fitness with complete fitness.
    # Finish the generation crossing the requested budget and report actual usage.
    try:
        while state['training_steps'] < args.steps:
            population.run(fitness, 1)
            state.update(population=population, random_state=random.getstate(),
                         wall_seconds=time.perf_counter() - started)
            # Keep an exact committed log boundary for reproducible resume after interruption.
            offsets = {name: (out / name).stat().st_size for name in
                       ['training_episodes.csv', 'validation_episodes.csv', 'generations.csv']}
            state['log_offsets'] = offsets
            save(out / 'population.pkl', state)
    except KeyboardInterrupt:
        print('Stopped. population.pkl resumes the last completed generation; partial work is not resumable.')
    finally:
        env.close()
    summary = {key: state[key] for key in ['training_steps', 'validation_steps',
               'best_validation', 'threshold_steps']}
    summary.update(requested_training_steps=args.steps, wall_seconds=time.perf_counter() - started)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


