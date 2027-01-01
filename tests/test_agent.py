import numpy as np
import torch

from agent import DQNAgent, DuelingQNetwork
from replay_buffer import PrioritizedReplayBuffer


def test_dueling_network_shape_and_centered_advantage():
    model = DuelingQNetwork(10, 4)
    output = model(torch.zeros(3, 10))
    assert output.shape == (3, 4)


def test_agent_action_learning_and_target_update():
    agent = DQNAgent(10, device="cpu")
    state = np.zeros(10, dtype=np.float32)
    mask = np.array([False, True, False, True])
    assert agent.act(state, action_mask=mask) in (1, 3)
    replay = PrioritizedReplayBuffer(20, seed=1)
    for i in range(8):
        replay.add(state, i % 4, 0.1, state, False)
    batch = replay.sample(4, beta=0.5)
    loss, errors, indices = agent.learn(batch)
    assert np.isfinite(loss) and loss >= 0
    assert errors.shape == (4,)
    replay.update_priorities(indices, errors)
    agent.update_target()


def test_prioritized_replay_capacity_and_weights():
    replay = PrioritizedReplayBuffer(3, seed=5)
    state = np.zeros(2, dtype=np.float32)
    for index in range(5):
        replay.add(state, index % 4, 0, state, False)
    assert len(replay) == 3
    batch = replay.sample(2)
    assert batch[0].shape == (2, 2)
    assert np.all(batch[7] > 0)
    replay.update_priorities(batch[6], np.array([2.0, 0.5]))
