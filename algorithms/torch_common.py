"""Round-based training harness shared by the gradient agents (DQN and PPO).

The harness reproduces the NEAT protocol so that all three algorithms are trained
and selected on identical terms (see README "Matched protocol"):

- Training episodes use seeds from the shared SPEC training pool only.
- A round holds the same number of training episodes as one NEAT generation
  (population x episodes per genome). Every round ends with one greedy validation
  pass on the fixed SPEC validation seeds, as every NEAT generation does.
- best_policy.pkl is chosen by validation mean only; test seeds are never touched.
- The budget is checked at round boundaries. The round that crosses --steps is
  finished, as NEAT finishes the generation that crosses it. Actual counts are reported.
- All training interactions count (including DQN warmup and partial PPO rollouts);
  validation interactions are counted separately.

Each agent owns its own learning rule (algorithms/dqn.py, algorithms/ppo.py).
"""
import json
import pickle
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from environments import cartpole
from evaluation.episodes import run_episode
from experiments.artifacts import append, save, fresh

ROOT = Path(__file__).resolve().parents[1]
LOGS = ['training_episodes.csv', 'validation_episodes.csv', 'rounds.csv']
# Tag separating the agent's exploration/minibatch stream from the per-round seed stream.
AGENT_STREAM = 642_642


def adapter_key(adapter):
    return adapter.__name__.rsplit('.', 1)[-1]


def load_hyperparameters(algorithm, adapter):
    path = ROOT / 'configs' / f'{algorithm}_{adapter_key(adapter)}.json'
    if not path.exists():
        raise ValueError(f'No {algorithm.upper()} settings for {adapter_key(adapter)}; expected {path}.')
    return json.loads(path.read_text())


def reward_recording(adapter):
    """Live TMRL config and reward-recording hash; (None, None) for simulated environments."""
    return adapter.live_config() if hasattr(adapter, 'live_config') else (None, None)


def mlp(spec):
    """Fully connected network: input_size -> hidden... -> action_count outputs."""
    activation = {'relu': torch.nn.ReLU, 'tanh': torch.nn.Tanh}[spec['activation']]
    layers, previous = [], spec['input_size']
    for size in spec['hidden']:
        layers += [torch.nn.Linear(previous, size), activation()]
        previous = size
    layers.append(torch.nn.Linear(previous, spec['action_count']))
    return torch.nn.Sequential(*layers)


def tensor(observation):
    return torch.as_tensor(np.asarray(observation, dtype=np.float32))


def snapshot(agent, adapter, **extra):
    """Frozen-policy checkpoint: the greedy network only, no optimizer or replay."""
    SPEC = adapter.SPEC
    network = agent.policy_network()
    return dict(protocol=SPEC.to_dict(), kind='policy', algorithm=agent.name,
                environment=SPEC.environment, network=dict(agent.spec),
                state_dict={k: v.detach().clone() for k, v in network.state_dict().items()},
                **extra)


def policy_from_checkpoint(saved, adapter=cartpole):
    """Greedy callable(observation) -> action: DQN argmax Q, PPO argmax logits."""
    ENV = adapter.SPEC.environment
    if saved.get('kind') != 'policy' or saved.get('environment') != ENV:
        raise ValueError(f'Expected a {ENV} policy checkpoint.')
    adapter.check_protocol(saved)
    if reward_recording(adapter)[1] != saved.get('reward_sha256'):
        raise ValueError('Reward recording changed since this policy was saved.')
    network = mlp(saved['network'])
    network.load_state_dict(saved['state_dict'])
    network.eval()

    def act(observation):
        with torch.no_grad():
            return int(network(tensor(observation)).argmax())
    return act


def make_agent(algorithm, inputs, actions, hyperparameters, seed):
    if algorithm == 'dqn':
        from algorithms.dqn import DQNAgent as Agent
    elif algorithm == 'ppo':
        from algorithms.ppo import PPOAgent as Agent
    else:
        raise ValueError(f'Unknown gradient algorithm: {algorithm}')
    return Agent(inputs, actions, hyperparameters, seed)


def train(args, adapter=cartpole, algorithm='dqn'):
    SPEC = adapter.SPEC
    ENV, LIMIT = SPEC.environment, SPEC.max_episode_steps
    NAME = algorithm.upper()
    out = args.out.resolve()
    # One thread: deterministic CPU results and independent seeds can run in parallel.
    torch.set_num_threads(1)
    live, digest = reward_recording(adapter)
    if live is not None:
        from experiments.trackmania_match import require_match
        require_match(live['ENV'], digest)
    if args.resume:
        # Load only checkpoints produced locally or obtained from a trusted partner.
        with args.resume.open('rb') as f:
            state = pickle.load(f)
        if (state.get('kind') != 'training_state' or state.get('algorithm') != NAME
                or state['out'] != str(out)):
            raise ValueError(f'Resume needs a {NAME} training_state.pkl and the original output folder.')
        adapter.check_protocol(state)
        if digest != state.get('reward_sha256'):
            raise ValueError('Reward recording changed since this run was saved.')
        settings, hyperparameters = state['settings'], state['hyperparameters']
    else:
        source = getattr(args, 'hyperparameters', None)
        if source:
            hyperparameters = json.loads(Path(source).read_text())
        else:
            source = ROOT / 'configs' / f'{algorithm}_{adapter_key(adapter)}.json'
            hyperparameters = load_hyperparameters(algorithm, adapter)
        fresh(out)
        settings = dict(seed=args.seed, episodes_per_round=args.episodes_per_round,
                        run_label=getattr(args, 'run_label', 'untuned'),
                        hyperparameter_file=Path(source).resolve().relative_to(ROOT).as_posix()
                        if Path(source).resolve().is_relative_to(ROOT) else str(source),
                        validation_episodes=args.validation_episodes,
                        train_seed_start=SPEC.train_seed_start, train_seed_count=SPEC.train_seed_count,
                        validation_seed_start=SPEC.validation_seed_start, test_seed_start=SPEC.test_seed_start)
        state = dict(protocol=SPEC.to_dict(), kind='training_state', algorithm=NAME, out=str(out),
                     settings=settings, hyperparameters=hyperparameters, round=0,
                     training_steps=0, validation_steps=0, best_validation=-float('inf'),
                     threshold_steps=None, wall_seconds=0.0)
    if digest is not None:
        state['reward_sha256'] = digest
    if args.steps <= state['training_steps']:
        raise ValueError('--steps must exceed the checkpoint training step count.')
    started = time.perf_counter() - state['wall_seconds']
    env = adapter.make_environment(render=getattr(args, 'render', False))
    try:
        inputs = int(np.prod(env.observation_space.shape))
        actions = int(env.action_space.n)
        torch.manual_seed(settings['seed'])
        agent = make_agent(algorithm, inputs, actions, hyperparameters, settings['seed'])
        if args.resume:
            agent.restore(state['agent'])
        else:
            (out / 'hyperparameters.json').write_text(json.dumps(hyperparameters, indent=2), encoding='utf-8')
            metadata = dict(protocol=SPEC.to_dict(), algorithm=NAME, environment=ENV,
                            max_episode_steps=LIMIT, observation=SPEC.observation,
                            actions=SPEC.actions, reward=SPEC.reward, settings=settings,
                            hyperparameters=hyperparameters, torch_threads=1,
                            packages={n: version(n) for n in ['gymnasium', 'torch', 'numpy']})
            if live is not None:
                metadata.update(reward_sha256=digest, tmrl_environment=live['ENV'])
            (out / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(f'{NAME} on CPU; {ENV}; {inputs} inputs, {actions} actions; output: {out}', flush=True)
        _rounds(args, adapter, env, agent, state, settings, out, started)
    except KeyboardInterrupt:
        print('Stopped. training_state.pkl resumes the last completed round; partial work is not resumable.')
    finally:
        env.close()
    summary = {key: state[key] for key in ['training_steps', 'validation_steps',
               'best_validation', 'threshold_steps']}
    summary.update(algorithm=NAME, run_label=settings.get('run_label', 'untuned'),
                   hyperparameter_file=settings.get('hyperparameter_file'), rounds=state['round'], requested_training_steps=args.steps,
                   wall_seconds=time.perf_counter() - started)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def _rounds(args, adapter, env, agent, state, settings, out, started):
    SPEC = adapter.SPEC
    while state['training_steps'] < args.steps:
        index = state['round']
        # Training seeds per round come from the shared pool, isolated from the agent's RNG.
        rng = np.random.default_rng(np.random.SeedSequence([settings['seed'], index]))
        seeds = rng.integers(settings['train_seed_count'], size=settings['episodes_per_round']) \
            + settings['train_seed_start']
        returns = []
        for episode, seed in enumerate(seeds):
            result = run_episode(env, agent.act, seed, on_transition=agent.observe,
                                 success_fn=adapter.success)
            state['training_steps'] += result['steps']
            returns.append(result['return_'])
            append(out / 'training_episodes.csv', dict(round=index, episode=episode,
                   training_steps=state['training_steps'], **result, **agent.episode_fields()))
        extra = {'reward_sha256': state['reward_sha256']} if 'reward_sha256' in state else {}
        policy = snapshot(agent, adapter, round=index, training_steps=state['training_steps'], **extra)
        act = policy_from_checkpoint(policy, adapter)
        results = []
        for seed in range(settings['validation_seed_start'],
                          settings['validation_seed_start'] + settings['validation_episodes']):
            result = run_episode(env, act, seed, success_fn=adapter.success)
            state['validation_steps'] += result['steps']
            results.append(result)
            append(out / 'validation_episodes.csv', dict(round=index,
                   training_steps=state['training_steps'], **result))
        mean = float(np.mean([r['return_'] for r in results]))
        policy['validation_return'] = mean
        save(out / 'last_policy.pkl', policy)
        if mean > state['best_validation']:
            state['best_validation'] = mean
            save(out / 'best_policy.pkl', policy)
        if mean >= SPEC.performance_threshold and state['threshold_steps'] is None:
            state['threshold_steps'] = state['training_steps']
        append(out / 'rounds.csv', dict(round=index, training_steps=state['training_steps'],
               validation_steps=state['validation_steps'],
               mean_training_return=float(np.mean(returns)), validation_return=mean,
               validation_success=float(np.mean([r['success'] for r in results])),
               gradient_updates=agent.gradient_updates,
               wall_seconds=time.perf_counter() - started))
        print(f'Round {index}: steps={state["training_steps"]} '
              f'training_return={np.mean(returns):.1f} validation={mean:.1f} '
              f'best_validation={state["best_validation"]:.1f}', flush=True)
        state['round'] = index + 1
        state.update(agent=agent.state(), wall_seconds=time.perf_counter() - started)
        # Exact committed log boundary for reproducible resume after interruption.
        state['log_offsets'] = {name: (out / name).stat().st_size for name in LOGS}
        save(out / 'training_state.pkl', state)
