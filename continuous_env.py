import numpy as np


class PointMassEnv:
    """Continuous 2-D navigation task with velocity, circular hazards and bounded actions."""
    def __init__(self, max_steps=200, seed=42):
        self.max_steps = int(max_steps)
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.rng = np.random.default_rng(seed)
        self.action_dim = 2
        self.observation_dim = 9
        self.obstacles = np.asarray([[0.42, 0.34, 0.12], [0.63, 0.68, 0.13]], dtype=np.float32)
        self.position = np.zeros(2, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.goal = np.asarray([0.9, 0.9], dtype=np.float32)
        self.steps = 0
        self.done = False
        self.previous_distance = 0.0

    def _observation(self):
        relative = self.obstacles[:, :2] - self.position[None, :]
        nearest_idx = int(np.argmin(np.linalg.norm(relative, axis=1)))
        nearest = relative[nearest_idx]
        radius = self.obstacles[nearest_idx, 2]
        return np.concatenate((self.position, self.velocity, self.goal,
                               nearest.astype(np.float32), np.asarray([radius], dtype=np.float32)))

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = np.asarray([0.08, 0.08], dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.goal = np.asarray([0.9, 0.9], dtype=np.float32)
        self.steps = 0
        self.done = False
        self.previous_distance = float(np.linalg.norm(self.goal - self.position))
        return self._observation(), {"distance": self.previous_distance}

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (2,):
            raise ValueError("action must contain two continuous values")
        if not np.all(np.isfinite(action)):
            raise ValueError("action must be finite")
        action = np.clip(action, -1.0, 1.0)
        self.velocity = np.clip(0.88 * self.velocity + 0.08 * action, -0.12, 0.12)
        proposed = np.clip(self.position + self.velocity, 0.0, 1.0)
        distances = np.linalg.norm(self.obstacles[:, :2] - proposed[None, :], axis=1)
        collision = bool(np.any(distances <= self.obstacles[:, 2]))
        if collision:
            self.velocity *= -0.25
        else:
            self.position = proposed
        distance = float(np.linalg.norm(self.goal - self.position))
        reward = 2.0 * (self.previous_distance - distance) - 0.01
        if collision:
            reward -= 0.5
        terminated = distance < 0.055
        if terminated:
            reward += 5.0
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        self.previous_distance = distance
        return self._observation(), float(reward), terminated, truncated, {
            "distance": distance, "collision": collision, "steps": self.steps,
        }

    def close(self):
        pass
