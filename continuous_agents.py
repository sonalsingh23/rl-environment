import copy
import random
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim, output_dim, hidden=(256, 256), final_activation=None):
    layers = []
    current = input_dim
    for width in hidden:
        layers.extend((nn.Linear(current, width), nn.ReLU()))
        current = width
    layers.append(nn.Linear(current, output_dim))
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


class ContinuousReplayBuffer:
    def __init__(self, capacity=100000, seed=42):
        self.memory = deque(maxlen=int(capacity))
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done):
        self.memory.append((np.asarray(state, np.float32).copy(),
                            np.asarray(action, np.float32).copy(), float(reward),
                            np.asarray(next_state, np.float32).copy(), float(done)))

    def sample(self, batch_size):
        batch = self.rng.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.stack(states), np.stack(actions), np.asarray(rewards, np.float32),
                np.stack(next_states), np.asarray(dones, np.float32))

    def __len__(self):
        return len(self.memory)


class GaussianActor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.backbone = mlp(state_dim, 256, (256, 256))
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)

    def forward(self, state):
        features = self.backbone(state)
        return self.mean(features), self.log_std(features).clamp(-20, 2)

    def sample(self, state):
        mean, log_std = self(state)
        distribution = Normal(mean, log_std.exp())
        raw = distribution.rsample()
        action = torch.tanh(raw)
        log_prob = distribution.log_prob(raw) - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True), torch.tanh(mean)


class DeterministicActor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.network = mlp(state_dim, action_dim, (256, 256), nn.Tanh())

    def forward(self, state):
        return self.network(state)


class TwinCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.q1 = mlp(state_dim + action_dim, 1, (256, 256))
        self.q2 = mlp(state_dim + action_dim, 1, (256, 256))

    def forward(self, state, action):
        joined = torch.cat((state, action), dim=-1)
        return self.q1(joined), self.q2(joined)


class SACAgent:
    def __init__(self, state_dim, action_dim=2, learning_rate=3e-4, gamma=0.99,
                 tau=0.005, device="cpu", target_entropy=None):
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.actor = GaussianActor(state_dim, action_dim).to(self.device)
        self.critic = TwinCritic(state_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for parameter in self.critic_target.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        self.target_entropy = -float(action_dim) if target_entropy is None else target_entropy

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, state, deterministic=False):
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                action = self.actor(tensor)[0]
                return torch.tanh(action).squeeze(0).cpu().numpy()
            action, _, _ = self.actor.sample(tensor)
            return action.squeeze(0).cpu().numpy()

    def update(self, batch):
        state, action, reward, next_state, done = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in batch]
        reward, done = reward.unsqueeze(-1), done.unsqueeze(-1)
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target = reward + self.gamma * (1.0 - done) * target_q
        current_q1, current_q2 = self.critic(state, action)
        critic_loss = nn.functional.mse_loss(current_q1, target) + nn.functional.mse_loss(current_q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optimizer.step()

        sampled_action, log_prob, _ = self.actor.sample(state)
        q1, q2 = self.critic(state, sampled_action)
        actor_loss = (self.alpha.detach() * log_prob - torch.minimum(q1, q2)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
                target_param.lerp_(param, self.tau)
        return {"actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()),
                "alpha": float(self.alpha.detach())}


class TD3Agent:
    def __init__(self, state_dim, action_dim=2, learning_rate=3e-4, gamma=0.99,
                 tau=0.005, policy_noise=0.2, noise_clip=0.5, policy_delay=2, device="cpu"):
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.policy_noise, self.noise_clip, self.policy_delay = policy_noise, noise_clip, policy_delay
        self.total_updates = 0
        self.actor = DeterministicActor(state_dim, action_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = TwinCritic(state_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for network in (self.actor_target, self.critic_target):
            for parameter in network.parameters():
                parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)

    def act(self, state, deterministic=True):
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.actor(tensor).squeeze(0).cpu().numpy()

    def update(self, batch):
        state, action, reward, next_state, done = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in batch]
        reward, done = reward.unsqueeze(-1), done.unsqueeze(-1)
        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)
            tq1, tq2 = self.critic_target(next_state, next_action)
            target = reward + self.gamma * (1.0 - done) * torch.minimum(tq1, tq2)
        q1, q2 = self.critic(state, action)
        critic_loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optimizer.step()
        actor_loss_value = float("nan")
        self.total_updates += 1
        if self.total_updates % self.policy_delay == 0:
            actor_loss = -self.critic.q1(torch.cat((state, self.actor(state)), dim=-1)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.detach())
            with torch.no_grad():
                for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
                    target_param.lerp_(param, self.tau)
                for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
                    target_param.lerp_(param, self.tau)
        return {"actor_loss": actor_loss_value, "critic_loss": float(critic_loss.detach())}
