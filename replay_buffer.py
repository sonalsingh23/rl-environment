import random
from collections import deque
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity, seed=42):
        self.memory = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done):
        self.memory.append((np.asarray(state, dtype=np.float32), int(action),
                            float(reward), np.asarray(next_state, dtype=np.float32),
                            float(done)))

    def sample(self, batch_size):
        batch = self.rng.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.stack(states), np.asarray(actions), np.asarray(rewards, dtype=np.float32),
                np.stack(next_states), np.asarray(dones, dtype=np.float32))

    def __len__(self):
        return len(self.memory)
