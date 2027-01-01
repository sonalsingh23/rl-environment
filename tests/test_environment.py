import numpy as np
import pytest
from config import EnvConfig
from environment import GridWorld

def test_reset_observation_and_render():
    env = GridWorld(EnvConfig(size=5, obstacle_count=3))
    state, info = env.reset(seed=7)
    assert state.shape == (29,)
    assert state.dtype == np.float32
    assert info["position"] == (0, 0)
    assert "A" in env.render() and "G" in env.render()

def test_invalid_action_raises():
    env = GridWorld()
    env.reset()
    with pytest.raises(ValueError):
        env.step(9)

def test_episode_truncates():
    env = GridWorld(EnvConfig(size=5, max_steps=1, obstacle_count=0))
    env.reset(seed=1)
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated
    assert truncated

def test_obstacle_count_is_bounded():
    env = GridWorld(EnvConfig(size=4, obstacle_count=99))
    env.reset(seed=2)
    assert (0, 0) not in env.obstacles
    assert env.goal not in env.obstacles
    assert len(env.obstacles) <= 5
