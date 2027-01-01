import random
from collections import deque

import numpy as np

from config import EnvConfig


class GridWorld:
    ACTIONS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }

    def __init__(self, config=None):
        self.config = config or EnvConfig()
        if self.config.size < 4:
            raise ValueError("Grid size must be at least 4.")
        if self.config.max_steps < 1:
            raise ValueError("max_steps must be positive.")
        self.rng = random.Random(self.config.seed)
        self.size = self.config.size
        self.agent = (0, 0)
        self.goal = (self.size - 1, self.size - 1)
        self.obstacles = set()
        self.steps = 0
        self.shortest_path_length = 0
        self._episode_done = False

    @property
    def observation_size(self):
        return 4 + self.size * self.size

    def _shortest_path(self, start, goal, obstacles):
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            position, distance = queue.popleft()
            if position == goal:
                return distance
            for dx, dy in self.ACTIONS.values():
                nxt = (position[0] + dx, position[1] + dy)
                if (0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size
                        and nxt not in obstacles and nxt not in visited):
                    visited.add(nxt)
                    queue.append((nxt, distance + 1))
        return None

    def _generate_map(self):
        cells = [(x, y) for x in range(self.size) for y in range(self.size)]
        if self.config.randomize_start_goal:
            self.agent, self.goal = self.rng.sample(cells, 2)
        else:
            self.agent, self.goal = (0, 0), (self.size - 1, self.size - 1)

        candidates = [cell for cell in cells if cell not in (self.agent, self.goal)]
        maximum = min(max(0, self.config.obstacle_count), len(candidates) // 3)
        for _ in range(max(1, self.config.max_generation_attempts)):
            self.rng.shuffle(candidates)
            obstacles = set(candidates[:maximum])
            path_length = self._shortest_path(self.agent, self.goal, obstacles)
            if path_length is not None:
                self.obstacles = obstacles
                self.shortest_path_length = path_length
                return
        self.obstacles = set()
        self.shortest_path_length = self._shortest_path(self.agent, self.goal, self.obstacles)

    def _observation(self):
        x, y = self.agent
        gx, gy = self.goal
        grid = np.zeros((self.size, self.size), dtype=np.float32)
        for ox, oy in self.obstacles:
            grid[ox, oy] = -1.0
        grid[gy, gx] = 0.5
        grid[x, y] = 1.0
        coordinates = np.array([
            x / (self.size - 1), y / (self.size - 1),
            gx / (self.size - 1), gy / (self.size - 1),
        ], dtype=np.float32)
        return np.concatenate((coordinates, grid.flatten()))

    def action_mask(self):
        mask = []
        for dx, dy in self.ACTIONS.values():
            nxt = (self.agent[0] + dx, self.agent[1] + dy)
            mask.append(
                0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size
                and nxt not in self.obstacles
            )
        return np.asarray(mask, dtype=np.bool_)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self._generate_map()
        self.steps = 0
        self._episode_done = False
        return self._observation(), {
            "position": self.agent,
            "goal": self.goal,
            "obstacle_count": len(self.obstacles),
            "shortest_path_length": self.shortest_path_length,
            "action_mask": self.action_mask(),
        }

    def step(self, action):
        if self._episode_done:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        old_distance = abs(self.agent[0] - self.goal[0]) + abs(self.agent[1] - self.goal[1])
        dx, dy = self.ACTIONS[action]
        next_position = (self.agent[0] + dx, self.agent[1] + dy)
        collision = (
            not (0 <= next_position[0] < self.size and 0 <= next_position[1] < self.size)
            or next_position in self.obstacles
        )
        reward = self.config.step_reward
        if collision:
            reward = self.config.collision_reward
        else:
            self.agent = next_position
            new_distance = abs(self.agent[0] - self.goal[0]) + abs(self.agent[1] - self.goal[1])
            reward += self.config.progress_reward_scale * (old_distance - new_distance) / (2 * (self.size - 1))

        self.steps += 1
        terminated = self.agent == self.goal
        if terminated:
            reward = self.config.goal_reward
        truncated = self.steps >= self.config.max_steps and not terminated
        if truncated:
            reward += self.config.step_reward * 5
        self._episode_done = terminated or truncated

        return self._observation(), float(reward), terminated, truncated, {
            "position": self.agent,
            "goal": self.goal,
            "collision": collision,
            "steps": self.steps,
            "shortest_path_length": self.shortest_path_length,
            "action_mask": self.action_mask(),
        }

    def render(self, show_path=False):
        path_cells = set()
        if show_path:
            queue = deque([(self.agent, [self.agent])])
            visited = {self.agent}
            while queue:
                position, path = queue.popleft()
                if position == self.goal:
                    path_cells = set(path)
                    break
                for dx, dy in self.ACTIONS.values():
                    nxt = (position[0] + dx, position[1] + dy)
                    if (0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size
                            and nxt not in self.obstacles and nxt not in visited):
                        visited.add(nxt)
                        queue.append((nxt, path + [nxt]))
        rows = []
        for x in range(self.size):
            cells = []
            for y in range(self.size):
                position = (x, y)
                cells.append(
                    "A" if position == self.agent else
                    "G" if position == self.goal else
                    "#" if position in self.obstacles else
                    "*" if position in path_cells else "."
                )
            rows.append(" ".join(cells))
        return "\n".join(rows)
