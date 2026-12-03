"""Run missing DQN/PPO Trackmania evaluations using one live controller."""
import hashlib
import json
import time
from pathlib import Path
import gymnasium as gym
from algorithms import load_policy
from environments import trackmania as adapter
from evaluation.evaluate import evaluate_policy
from experiments.trackmania_match import require_match

class EvaluationLease(gym.Wrapper):
    """The batch owns the environment; individual evaluations only borrow it."""
    def __init__(self, env):
        super().__init__(env)
        self.episode = 0
        self.label = ''
    def close(self):
        pass
    def step(self, action):
        result = self.env.step(action)
        if result[2] or result[3]:
            self.episode += 1
            print(f'{self.label}: episode {self.episode}/5 finished; lap={bool(result[4].get("lap_finished", False))}',flush=True)
        return result

def main():
    cfg,digest=adapter.live_config()
    require_match(cfg['ENV'],digest)
    if cfg['ENV']['RTGYM_CONFIG'].get('interface_kwargs',{}).get('save_replays',False):
        raise ValueError('Disable replay saving before evaluation.')
    jobs=[]
    for algorithm in ('dqn','ppo'):
        for seed in (1,2):
            checkpoint=Path(f'runs/trackmania/{algorithm}/s{seed}_train/best_policy.pkl')
            policy,name=load_policy(checkpoint,adapter)
            sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            for limit in (1000,2500):
                out=Path(f'runs/trackmania/{algorithm}/s{seed}_eval_250k'+('' if limit==1000 else '_limit2500'))
                if out.exists(): raise ValueError(f'Refusing to overwrite {out}')
                jobs.append((policy,name,seed,checkpoint,sha,limit,out))
    print('MATCH. Focus tmrl-train now. Starting eight evaluations in 8 seconds.',flush=True)
    time.sleep(8)
    env=adapter.make_environment()
    lease=EvaluationLease(env)
    try:
        for policy,name,seed,checkpoint,sha,limit,out in jobs:
            env.unwrapped.set_ep_max_length(limit)
            lease.episode=0
            lease.label=f'{name} seed {seed} limit {limit}'
            print('START '+lease.label,flush=True)
            protocol=adapter.SPEC.to_dict()
            protocol.update(max_episode_steps=limit,benchmark_max_episode_steps=adapter.SPEC.max_episode_steps,evaluation_kind='episode_limit_diagnostic')
            summary=evaluate_policy(policy,algorithm=name,out=out,seeds=range(20000,20005),env_factory=lambda **kwargs:lease,checkpoint=checkpoint,success_fn=adapter.success,protocol=protocol)
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==sha
            (out/'evaluation_provenance.json').write_text(json.dumps(dict(checkpoint_sha256=sha,checkpoint_unchanged=True,batch_script='evaluate_trackmania_batch.py',shared_controller=True,algorithm_seed=seed),indent=2))
            print('DONE '+json.dumps(dict(algorithm=name,seed=seed,limit=limit,mean_return=summary['mean_return'],success_rate=summary['success_rate'])),flush=True)
    finally:
        env.close()
    print('All eight evaluations completed.',flush=True)

if __name__ == '__main__':
    main()
