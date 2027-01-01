import random

import numpy as np
import torch
from torch import nn


class DuelingQNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, action_size)
        )

    def forward(self, state):
        features = self.features(state)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return value + advantages - advantages.mean(dim=1, keepdim=True)


class DQNAgent:
    """Double DQN with a dueling value/advantage network."""

    def __init__(self, state_size, action_size=4, learning_rate=1e-3,
                 gamma=0.99, device="cpu", seed=42):
        self.device = torch.device(device)
        self.action_size = action_size
        self.gamma = gamma
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.online = DuelingQNetwork(state_size, action_size).to(self.device)
        self.target = DuelingQNetwork(state_size, action_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=learning_rate)

    def act(self, state, epsilon=0.0, action_mask=None):
        valid_actions = np.arange(self.action_size)
        if action_mask is not None:
            valid_actions = np.flatnonzero(np.asarray(action_mask, dtype=np.bool_))
        if len(valid_actions) == 0:
            return random.randrange(self.action_size)
        if random.random() < epsilon:
            return int(random.choice(valid_actions.tolist()))
        with torch.inference_mode():
            x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.online(x).squeeze(0)
            if action_mask is not None:
                mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
                q_values = q_values.masked_fill(~mask, torch.finfo(q_values.dtype).min)
            return int(q_values.argmax().item())

    def learn(self, batch):
        states, actions, rewards, next_states, dones, next_action_masks, indices, weights = batch
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        next_action_masks = torch.as_tensor(next_action_masks, dtype=torch.bool, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)

        current_q = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            online_next_q = self.online(next_states).masked_fill(
                ~next_action_masks, torch.finfo(torch.float32).min
            )
            next_actions = online_next_q.argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        td_errors = targets - current_q
        per_sample_loss = nn.functional.smooth_l1_loss(current_q, targets, reduction="none")
        loss = (weights * per_sample_loss).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item()), td_errors.detach().abs().cpu().numpy(), indices

    def update_target(self):
        self.target.load_state_dict(self.online.state_dict())
