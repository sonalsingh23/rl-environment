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
    assert info["shortest_path_length"] is not None
    assert "A" in env.render() and "G" in env.render()


def test_generated_maps_are_solvable_and_seeded():
    env = GridWorld(EnvConfig(size=8, obstacle_count=18, randomize_start_goal=True))
    first_state, first_info = env.reset(seed=123)
    first_map = (env.agent, env.goal, set(env.obstacles))
    env.reset(seed=123)
    second_map = (env.agent, env.goal, set(env.obstacles))
    assert first_info["shortest_path_length"] > 0
    assert first_map == second_map
    assert np.array_equal(first_state, env._observation())


def test_action_mask_excludes_walls_and_obstacles():
    env = GridWorld(EnvConfig(size=5, obstacle_count=0))
    _, info = env.reset(seed=1)
    assert info["action_mask"].tolist() == [False, True, False, True]


def test_invalid_action_raises():
    env = GridWorld()
    env.reset()
    with pytest.raises(ValueError):
        env.step(9)


def test_episode_truncates_and_requires_reset():
    env = GridWorld(EnvConfig(size=5, max_steps=1, obstacle_count=0))
    env.reset(seed=1)
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated
    assert truncated
    with pytest.raises(RuntimeError):
        env.step(1)


def test_progress_reward_is_positive_when_moving_toward_goal():
    env = GridWorld(EnvConfig(size=5, obstacle_count=0))
    env.reset(seed=1)
    _, reward, _, _, _ = env.step(1)
    assert reward > env.config.step_reward


def test_goal_cell_is_encoded_at_row_column_coordinates():
    env = GridWorld(EnvConfig(size=6, obstacle_count=0, randomize_start_goal=True))
    state, info = env.reset(seed=19)
    grid = state[4:].reshape(6, 6)
    gx, gy = info["goal"]
    assert grid[gx, gy] == 0.5
