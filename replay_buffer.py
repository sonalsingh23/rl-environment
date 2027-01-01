import random

import numpy as np


class PrioritizedReplayBuffer:
    """Proportional prioritized replay with annealed importance-sampling weights."""

    def __init__(self, capacity, alpha=0.6, seed=42, priority_epsilon=1e-5):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if alpha < 0:
            raise ValueError("alpha cannot be negative")
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.priority_epsilon = float(priority_epsilon)
        self.memory = []
        self.priorities = np.zeros(self.capacity, dtype=np.float64)
        self.position = 0
        self.max_priority = 1.0
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done, next_action_mask=None):
        if next_action_mask is None:
            next_action_mask = np.ones(4, dtype=np.bool_)
        transition = (
            np.asarray(state, dtype=np.float32).copy(), int(action), float(reward),
            np.asarray(next_state, dtype=np.float32).copy(), float(done),
            np.asarray(next_action_mask, dtype=np.bool_).copy(),
        )
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
        else:
            self.memory[self.position] = transition
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if len(self.memory) < batch_size:
            raise ValueError("Not enough transitions to sample the requested batch")
        active_priorities = self.priorities[:len(self.memory)]
        scaled = np.power(active_priorities, self.alpha)
        probabilities = scaled / scaled.sum()
        indices = np.asarray(self.rng.choices(
            range(len(self.memory)), weights=probabilities.tolist(), k=batch_size
        ), dtype=np.int64)
        samples = [self.memory[index] for index in indices]
        states, actions, rewards, next_states, dones, next_masks = zip(*samples)
        weights = np.power(len(self.memory) * probabilities[indices], -beta)
        weights /= weights.max()
        return (
            np.stack(states), np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32), np.stack(next_states),
            np.asarray(dones, dtype=np.float32), np.stack(next_masks), indices,
            np.asarray(weights, dtype=np.float32),
        )

    def update_priorities(self, indices, td_errors):
        for index, error in zip(indices, td_errors):
            priority = abs(float(error)) + self.priority_epsilon
            self.priorities[int(index)] = priority
            self.max_priority = max(self.max_priority, priority)

    def __len__(self):
        return len(self.memory)


ReplayBuffer = PrioritizedReplayBuffer
