"""DQN learning rule: epsilon-greedy, uniform replay, hard target sync, Huber loss.

Deliberately the plain baseline (no double/dueling/prioritized replay). Training
runs through algorithms/torch_common.py so DQN follows the same seeds, rounds,
validation and model-selection rules as NEAT and PPO.

Bootstrapping: only true termination ends the return. A time-limit truncation
keeps bootstrapping from the final observation.
"""
import numpy as np
import torch
from algorithms.torch_common import AGENT_STREAM, mlp, tensor


class DQNAgent:
    name = 'DQN'

    def __init__(self, inputs, actions, hp, seed):
        self.hp, self.actions = hp, actions
        self.spec = dict(input_size=inputs, action_count=actions,
                         hidden=list(hp['hidden']), activation=hp['activation'])
        self.q = mlp(self.spec)
        self.target = mlp(self.spec)
        self.target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=hp['learning_rate'])
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, AGENT_STREAM]))
        capacity = hp['buffer_capacity']
        self.buffer = dict(obs=np.zeros((capacity, inputs), np.float32),
                           next_obs=np.zeros((capacity, inputs), np.float32),
                           actions=np.zeros(capacity, np.int64),
                           rewards=np.zeros(capacity, np.float32),
                           terminated=np.zeros(capacity, np.float32))
        self.size = self.position = self.steps = self.gradient_updates = 0
        self.losses = []

    def epsilon(self):
        fraction = min(1.0, self.steps / self.hp['epsilon_decay_steps'])
        return self.hp['epsilon_start'] + fraction * (self.hp['epsilon_end'] - self.hp['epsilon_start'])

    def act(self, observation):
        """Training action (explores). Frozen evaluation uses the greedy checkpoint."""
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.actions))
        with torch.no_grad():
            return int(self.q(tensor(observation)).argmax())

    def observe(self, t):
        i = self.position
        b = self.buffer
        b['obs'][i], b['next_obs'][i] = t.observation, t.next_observation
        b['actions'][i], b['rewards'][i] = t.action, t.reward
        b['terminated'][i] = float(t.terminated)
        capacity = self.hp['buffer_capacity']
        self.position = (i + 1) % capacity
        self.size = min(self.size + 1, capacity)
        self.steps += 1
        if (self.size >= max(self.hp['batch_size'], self.hp['warmup_steps'])
                and self.steps % self.hp['update_every'] == 0):
            self.learn()

    def learn(self):
        hp, b = self.hp, self.buffer
        index = self.rng.integers(self.size, size=hp['batch_size'])
        obs, next_obs = torch.from_numpy(b['obs'][index]), torch.from_numpy(b['next_obs'][index])
        actions = torch.from_numpy(b['actions'][index])
        rewards = torch.from_numpy(b['rewards'][index])
        terminated = torch.from_numpy(b['terminated'][index])
        q = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = rewards + hp['gamma'] * self.target(next_obs).max(dim=1).values * (1 - terminated)
        loss = torch.nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), hp['max_grad_norm'])
        self.optimizer.step()
        self.gradient_updates += 1
        if self.gradient_updates % hp['target_sync_every'] == 0:
            self.target.load_state_dict(self.q.state_dict())
        self.losses.append(float(loss.detach()))

    def episode_fields(self):
        fields = dict(epsilon=self.epsilon(), gradient_updates=self.gradient_updates,
                      mean_loss=float(np.mean(self.losses)) if self.losses else '')
        self.losses = []
        return fields

    def policy_network(self):
        return self.q

    def state(self):
        return dict(q=self.q.state_dict(), target=self.target.state_dict(),
                    optimizer=self.optimizer.state_dict(), rng=self.rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), buffer=self.buffer, size=self.size,
                    position=self.position, steps=self.steps, gradient_updates=self.gradient_updates)

    def restore(self, s):
        self.q.load_state_dict(s['q'])
        self.target.load_state_dict(s['target'])
        self.optimizer.load_state_dict(s['optimizer'])
        self.rng.bit_generator.state = s['rng']
        torch.set_rng_state(s['torch_rng'])
        self.buffer = s['buffer']
        self.size, self.position = s['size'], s['position']
        self.steps, self.gradient_updates = s['steps'], s['gradient_updates']
