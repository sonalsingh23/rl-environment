import random
import numpy as np
from config import EnvConfig

class GridWorld:
    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, config=None):
        self.config = config or EnvConfig()
        if self.config.size < 4:
            raise ValueError("Grid size must be at least 4.")
        self.rng = random.Random(self.config.seed)
        self.size = self.config.size
        self.obstacles = set()
        self.agent = (0, 0)
        self.goal = (self.size - 1, self.size - 1)
        self.steps = 0

    @property
    def observation_size(self):
        return 4 + self.size * self.size

    def _observation(self):
        x, y = self.agent
        gx, gy = self.goal
        grid = np.zeros((self.size, self.size), dtype=np.float32)
        for ox, oy in self.obstacles:
            grid[ox, oy] = -1.0
        grid[gx, gy] = 0.5
        grid[x, y] = 1.0
        return np.concatenate([
            np.array([x / (self.size - 1), y / (self.size - 1),
                      gx / (self.size - 1), gy / (self.size - 1)], dtype=np.float32),
            grid.flatten()
        ])

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.agent = (0, 0)
        self.goal = (self.size - 1, self.size - 1)
        candidates = [(x, y) for x in range(self.size) for y in range(self.size)
                      if (x, y) not in (self.agent, self.goal)]
        self.rng.shuffle(candidates)
        self.obstacles = set(candidates[:min(self.config.obstacle_count, len(candidates) // 3)])
        self.steps = 0
        return self._observation(), {"position": self.agent}

    def step(self, action):
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        self.steps += 1
        dx, dy = self.ACTIONS[action]
        nx, ny = self.agent[0] + dx, self.agent[1] + dy
        reward = -0.02
        collision = False
        if not (0 <= nx < self.size and 0 <= ny < self.size) or (nx, ny) in self.obstacles:
            reward = -0.15
            collision = True
        else:
            self.agent = (nx, ny)
        terminated = self.agent == self.goal
        if terminated:
            reward = 1.0
        truncated = self.steps >= self.config.max_steps and not terminated
        if truncated:
            reward -= 0.2
        return self._observation(), reward, terminated, truncated, {
            "position": self.agent, "collision": collision, "steps": self.steps
        }

    def render(self):
        rows = []
        for x in range(self.size):
            cells = []
            for y in range(self.size):
                p = (x, y)
                cells.append("A" if p == self.agent else
                             "G" if p == self.goal else
                             "#" if p in self.obstacles else ".")
            rows.append(" ".join(cells))
        return "\n".join(rows)
