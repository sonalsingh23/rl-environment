import numpy as np
from agent import DQNAgent
from replay_buffer import ReplayBuffer

def test_agent_action_and_learning():
    agent = DQNAgent(10, device="cpu")
    state = np.zeros(10, dtype=np.float32)
    assert 0 <= agent.act(state) < 4
    replay = ReplayBuffer(20)
    for i in range(8):
        replay.add(state, i % 4, 0.1, state, False)
    loss = agent.learn(replay.sample(4))
    assert np.isfinite(loss) and loss >= 0
    agent.update_target()

def test_replay_capacity():
    replay = ReplayBuffer(3)
    state = np.zeros(2, dtype=np.float32)
    for _ in range(5):
        replay.add(state, 0, 0, state, False)
    assert len(replay) == 3
