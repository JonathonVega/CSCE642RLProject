"""PPO learning rule: clipped surrogate, GAE, separate actor and critic networks.

Training runs through algorithms/torch_common.py so PPO follows the same seeds,
rounds, validation and model-selection rules as NEAT and DQN. Fixed-length rollouts
may span episode boundaries. A rollout still open when the budget round ends is
discarded without an update; its steps still count as training interactions.

Real-time environments set update_at_episode_end: the car keeps moving during an
update, so a full rollout waits for the episode to end (extra room: episode_end_slack).

Bootstrapping: true termination has zero future value. On time-limit truncation
the critic's value of the final observation is added to the last reward, so the
cut-off is not treated as failure. Evaluation uses argmax of the actor's logits.
"""
import numpy as np
import torch
from algorithms.torch_common import AGENT_STREAM, mlp, tensor


class PPOAgent:
    name = 'PPO'

    def __init__(self, inputs, actions, hp, seed):
        self.hp = hp
        self.spec = dict(input_size=inputs, action_count=actions,
                         hidden=list(hp['hidden']), activation=hp['activation'])
        self.actor = mlp(self.spec)
        self.critic = mlp(dict(self.spec, action_count=1))
        self.optimizer = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()],
                                          lr=hp['learning_rate'])
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, AGENT_STREAM]))
        n = hp['rollout_steps'] + hp.get('episode_end_slack', 0)
        self.buffer = dict(obs=np.zeros((n, inputs), np.float32), actions=np.zeros(n, np.int64),
                           logp=np.zeros(n, np.float32), values=np.zeros(n, np.float32),
                           rewards=np.zeros(n, np.float32), ended=np.zeros(n, np.float32))
        self.count = self.steps = self.gradient_updates = self.rollouts = 0
        self.pending = None
        self.losses = []

    def value(self, observation):
        with torch.no_grad():
            return float(self.critic(tensor(observation)))

    def act(self, observation):
        """Training action sampled from the policy. Frozen evaluation uses argmax."""
        with torch.no_grad():
            x = tensor(observation)
            dist = torch.distributions.Categorical(logits=self.actor(x))
            action = dist.sample()
            self.pending = (float(dist.log_prob(action)), float(self.critic(x)))
        return int(action)

    def observe(self, t):
        logp, value = self.pending
        reward = t.reward
        if t.truncated and not t.terminated:
            reward += self.hp['gamma'] * self.value(t.next_observation)
        i, b = self.count, self.buffer
        b['obs'][i], b['actions'][i], b['logp'][i] = t.observation, t.action, logp
        b['values'][i], b['rewards'][i] = value, reward
        b['ended'][i] = float(t.terminated or t.truncated)
        self.count += 1
        self.steps += 1
        ended = t.terminated or t.truncated
        if (self.count >= self.hp['rollout_steps']
                and (ended or not self.hp.get('update_at_episode_end', False))):
            self.update(0.0 if ended else self.value(t.next_observation))
            self.count = 0

    def update(self, last_value):
        n = self.count
        hp, b = self.hp, {key: values[:n] for key, values in self.buffer.items()}
        advantages = np.zeros(n, np.float32)
        gae, next_value = 0.0, last_value
        for i in reversed(range(n)):
            alive = 1.0 - b['ended'][i]
            delta = b['rewards'][i] + hp['gamma'] * next_value * alive - b['values'][i]
            gae = delta + hp['gamma'] * hp['gae_lambda'] * alive * gae
            advantages[i] = gae
            next_value = b['values'][i]
        returns = torch.from_numpy(advantages + b['values'])
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = torch.from_numpy(advantages)
        obs, actions = torch.from_numpy(b['obs']), torch.from_numpy(b['actions'])
        old_logp = torch.from_numpy(b['logp'])
        parameters = [*self.actor.parameters(), *self.critic.parameters()]
        for _ in range(hp['update_epochs']):
            order = torch.from_numpy(self.rng.permutation(n))
            for start in range(0, n, hp['minibatch_size']):
                mb = order[start:start + hp['minibatch_size']]
                dist = torch.distributions.Categorical(logits=self.actor(obs[mb]))
                ratio = torch.exp(dist.log_prob(actions[mb]) - old_logp[mb])
                clipped = torch.clamp(ratio, 1 - hp['clip_eps'], 1 + hp['clip_eps'])
                policy_loss = -torch.min(ratio * advantages[mb], clipped * advantages[mb]).mean()
                value_loss = torch.nn.functional.mse_loss(self.critic(obs[mb]).squeeze(1), returns[mb])
                loss = policy_loss + hp['value_coef'] * value_loss - hp['entropy_coef'] * dist.entropy().mean()
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, hp['max_grad_norm'])
                self.optimizer.step()
                self.gradient_updates += 1
                self.losses.append(float(loss.detach()))
        self.rollouts += 1

    def episode_fields(self):
        fields = dict(rollouts=self.rollouts, gradient_updates=self.gradient_updates,
                      mean_loss=float(np.mean(self.losses)) if self.losses else '')
        self.losses = []
        return fields

    def policy_network(self):
        return self.actor

    def state(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict(), rng=self.rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), buffer=self.buffer, count=self.count,
                    steps=self.steps, gradient_updates=self.gradient_updates, rollouts=self.rollouts)

    def restore(self, s):
        self.actor.load_state_dict(s['actor'])
        self.critic.load_state_dict(s['critic'])
        self.optimizer.load_state_dict(s['optimizer'])
        self.rng.bit_generator.state = s['rng']
        torch.set_rng_state(s['torch_rng'])
        self.buffer = s['buffer']
        self.count, self.steps = s['count'], s['steps']
        self.gradient_updates, self.rollouts = s['gradient_updates'], s['rollouts']
