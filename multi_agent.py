from collections import deque
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class CooperativeGridWorld:
    """Two-agent cooperative navigation with simultaneous actions and shared reward."""
    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, size=7, max_steps=100, obstacle_count=5, seed=42):
        if size < 4 or max_steps < 1:
            raise ValueError("size must be >= 4 and max_steps must be positive")
        self.size, self.max_steps = size, max_steps
        self.obstacle_count = obstacle_count
        self.rng = random.Random(seed)
        self.starts = [(0, 0), (size - 1, size - 1)]
        self.goals = [(size - 1, 0), (0, size - 1)]
        self.positions = list(self.starts)
        self.reached = [False, False]
        self.obstacles = set()
        self.steps = 0
        self.done = False

    @property
    def num_agents(self):
        return 2

    @property
    def observation_size(self):
        return self.size * self.size + 8

    def _path_exists(self, start, goal, blocked):
        queue, visited = deque([start]), {start}
        while queue:
            point = queue.popleft()
            if point == goal:
                return True
            for dx, dy in self.ACTIONS.values():
                nxt = (point[0] + dx, point[1] + dy)
                if 0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size and nxt not in blocked and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def _make_obstacles(self):
        reserved = set(self.starts + self.goals)
        candidates = [(x, y) for x in range(self.size) for y in range(self.size) if (x, y) not in reserved]
        count = min(max(0, self.obstacle_count), len(candidates) // 4)
        for _ in range(100):
            self.rng.shuffle(candidates)
            proposed = set(candidates[:count])
            if all(self._path_exists(start, goal, proposed) for start, goal in zip(self.starts, self.goals)):
                self.obstacles = proposed
                return
        self.obstacles = set()

    def _obs_for(self, index):
        other = 1 - index
        agent, goal = self.positions[index], self.goals[index]
        other_agent, other_goal = self.positions[other], self.goals[other]
        grid = np.zeros((self.size, self.size), dtype=np.float32)
        for x, y in self.obstacles:
            grid[x, y] = -1.0
        grid[goal] = 0.5
        grid[other_goal] = 0.25
        grid[other_agent] = 0.75
        grid[agent] = 1.0
        scale = float(self.size - 1)
        coords = np.asarray([agent[0]/scale, agent[1]/scale, goal[0]/scale, goal[1]/scale,
                             other_agent[0]/scale, other_agent[1]/scale,
                             other_goal[0]/scale, other_goal[1]/scale], dtype=np.float32)
        return np.concatenate((coords, grid.flatten()))

    def _action_mask(self, index):
        if self.reached[index]:
            return np.ones(4, dtype=np.bool_)
        other_pos = self.positions[1-index]
        mask = []
        for dx, dy in self.ACTIONS.values():
            nxt = (self.positions[index][0] + dx, self.positions[index][1] + dy)
            mask.append(0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size
                        and nxt not in self.obstacles and nxt != other_pos)
        if not any(mask):
            return np.ones(4, dtype=np.bool_)
        return np.asarray(mask, dtype=np.bool_)

    def _observations(self):
        return np.stack([self._obs_for(i) for i in range(self.num_agents)])

    def _info(self):
        return {"positions": tuple(self.positions), "goals": tuple(self.goals),
                "reached": tuple(self.reached),
                "action_masks": np.stack([self._action_mask(i) for i in range(self.num_agents)]),
                "obstacle_count": len(self.obstacles)}

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.positions = list(self.starts)
        self.reached = [False, False]
        self.steps = 0
        self.done = False
        self._make_obstacles()
        return self._observations(), self._info()

    def step(self, actions):
        if self.done:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        if len(actions) != self.num_agents or any(int(a) not in self.ACTIONS for a in actions):
            raise ValueError("Expected one valid discrete action per agent")
        proposed = list(self.positions)
        collisions = [False, False]
        for index, action in enumerate(actions):
            if self.reached[index]:
                continue
            dx, dy = self.ACTIONS[int(action)]
            nxt = (self.positions[index][0] + dx, self.positions[index][1] + dy)
            if (not 0 <= nxt[0] < self.size or not 0 <= nxt[1] < self.size
                    or nxt in self.obstacles):
                collisions[index] = True
            else:
                proposed[index] = nxt
        same_cell = proposed[0] == proposed[1]
        swap = proposed[0] == self.positions[1] and proposed[1] == self.positions[0]
        if same_cell or swap:
            collisions = [True, True]
            proposed = list(self.positions)
        rewards = [-0.02, -0.02]
        for i in range(2):
            if collisions[i]:
                rewards[i] -= 0.15
            if not self.reached[i]:
                old_d = abs(self.positions[i][0]-self.goals[i][0]) + abs(self.positions[i][1]-self.goals[i][1])
                new_d = abs(proposed[i][0]-self.goals[i][0]) + abs(proposed[i][1]-self.goals[i][1])
                rewards[i] += 0.04 * (old_d - new_d) / (2 * (self.size - 1))
        self.positions = proposed
        for i in range(2):
            if not self.reached[i] and self.positions[i] == self.goals[i]:
                self.reached[i] = True
                rewards[i] += 0.5
        terminated = all(self.reached)
        if terminated:
            rewards = [r + 1.0 for r in rewards]
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        info = self._info()
        info["collisions"] = tuple(collisions)
        info["steps"] = self.steps
        return self._observations(), np.asarray(rewards, np.float32), terminated, truncated, info

    def close(self):
        pass


class MAPPOAgent(nn.Module):
    """Shared decentralized actor with a centralized team critic."""
    def __init__(self, observation_size, num_agents=2, action_size=4):
        super().__init__()
        self.num_agents = num_agents
        self.actor = nn.Sequential(nn.Linear(observation_size, 128), nn.Tanh(),
                                   nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, action_size))
        self.critic = nn.Sequential(nn.Linear(observation_size * num_agents, 128), nn.Tanh(),
                                    nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

    def act(self, observations, action_masks):
        device = next(self.parameters()).device
        obs = torch.as_tensor(observations, dtype=torch.float32, device=device)
        masks = torch.as_tensor(action_masks, dtype=torch.bool, device=device)
        logits = self.actor(obs).masked_fill(~masks, -1e9)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        values = self.critic(obs.flatten().unsqueeze(0)).squeeze(-1)
        return actions.detach().cpu().numpy(), dist.log_prob(actions).detach().cpu().numpy(), values.squeeze(0)

    def evaluate(self, observations, global_states, actions, action_masks):
        time_steps, agents, observation_size = observations.shape
        flat_observations = observations.reshape(time_steps * agents, observation_size)
        flat_masks = action_masks.reshape(time_steps * agents, -1)
        logits = self.actor(flat_observations).masked_fill(~flat_masks.bool(), -1e9)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions.reshape(-1)).reshape(time_steps, agents).sum(dim=-1)
        entropy = dist.entropy().reshape(time_steps, agents).sum(dim=-1)
        values = self.critic(global_states).squeeze(-1)
        return log_probs, entropy, values
