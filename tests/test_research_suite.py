import csv
from functools import partial

import numpy as np
import pytest
import torch

from config import EnvConfig
from environment import GridWorld
from vector_env import SyncVectorEnv, AsyncVectorEnv
from on_policy import compute_gae, train_on_policy
from continuous_env import PointMassEnv
from continuous_agents import ContinuousReplayBuffer, SACAgent, TD3Agent
from multi_agent import CooperativeGridWorld, MAPPOAgent
from train_multi_agent import train_multi_agent
from train_continuous import train_continuous


def test_gae_shapes_and_terminal_masking():
    rewards = np.asarray([[1.0], [1.0]], dtype=np.float32)
    values = np.asarray([[0.5], [0.5]], dtype=np.float32)
    dones = np.asarray([[0.0], [1.0]], dtype=np.float32)
    adv, returns = compute_gae(rewards, values, dones, np.asarray([99.0], np.float32))
    assert adv.shape == rewards.shape
    assert returns.shape == rewards.shape
    assert np.isfinite(returns).all()
    assert returns[-1, 0] == pytest.approx(1.0)


def test_sync_vector_env_autoresets_completed_episodes():
    envs = SyncVectorEnv([partial(GridWorld, EnvConfig(size=4, max_steps=1, obstacle_count=0)) for _ in range(2)])
    obs, infos = envs.reset(seed=10)
    next_obs, rewards, dones, next_infos = envs.step([0, 0])
    assert obs.shape == (2, 20)
    assert dones.tolist() == [True, True]
    assert all("terminal_observation" in info for info in next_infos)
    assert next_obs.shape == obs.shape
    envs.close()


def test_async_vector_env_worker_roundtrip():
    envs = AsyncVectorEnv([partial(GridWorld, EnvConfig(size=4, max_steps=2, obstacle_count=0))], start_method="spawn")
    try:
        obs, infos = envs.reset(seed=5)
        assert obs.shape == (1, 20)
        obs, rewards, dones, infos = envs.step([1])
        assert rewards.shape == (1,)
        assert dones.shape == (1,)
    finally:
        envs.close()


@pytest.mark.parametrize("algorithm", ["ppo", "a2c"])
def test_on_policy_algorithms_train_and_save(algorithm, tmp_path):
    rows = train_on_policy(algorithm, total_updates=1, num_envs=2, rollout_steps=4,
                           device="cpu", output_dir=str(tmp_path / algorithm),
                           ppo_epochs=1, minibatch_size=4)
    assert len(rows) == 1
    assert np.isfinite(rows[0]["policy_loss"])
    assert (tmp_path / algorithm / f"{algorithm}_actor_critic.pt").is_file()
    with (tmp_path / algorithm / "metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 1


def test_continuous_environment_and_action_bounds():
    env = PointMassEnv(max_steps=3)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (9,)
    next_obs, reward, terminated, truncated, info = env.step(np.asarray([2.0, -2.0]))
    assert next_obs.shape == (9,)
    assert np.isfinite(reward)
    assert np.all(env.position >= 0.0) and np.all(env.position <= 1.0)


@pytest.mark.parametrize("agent_type", [SACAgent, TD3Agent])
def test_continuous_agents_update(agent_type):
    replay = ContinuousReplayBuffer(32, seed=2)
    state = np.zeros(9, dtype=np.float32)
    action = np.zeros(2, dtype=np.float32)
    for i in range(12):
        replay.add(state, action, float(i) / 10, state, False)
    agent = agent_type(9, action_dim=2, device="cpu")
    action_out = agent.act(state)
    assert action_out.shape == (2,)
    assert np.all(np.abs(action_out) <= 1.0)
    metrics = agent.update(replay.sample(4))
    assert np.isfinite(metrics["critic_loss"])


def test_sac_and_td3_short_training_runs(tmp_path):
    for algorithm in ("sac", "td3"):
        rows = train_continuous(algorithm, total_steps=8, device="cpu",
            output_dir=str(tmp_path / algorithm), warmup_steps=2, batch_size=2,
            max_episode_steps=4, seed=11)
        assert len(rows) >= 1
        assert (tmp_path / algorithm / f"{algorithm}_actor.pt").is_file()


def test_cooperative_environment_and_mappo_action_shapes():
    env = CooperativeGridWorld(size=5, max_steps=10, obstacle_count=2, seed=7)
    observations, info = env.reset(seed=7)
    assert observations.shape == (2, env.observation_size)
    model = MAPPOAgent(env.observation_size)
    actions, log_probs, value = model.act(observations, info["action_masks"])
    assert actions.shape == (2,)
    assert log_probs.shape == (2,)
    assert torch.isfinite(value)
    obs_batch = torch.as_tensor(np.stack([observations, observations]), dtype=torch.float32)
    global_batch = obs_batch.reshape(2, -1)
    mask_batch = torch.as_tensor(np.stack([info["action_masks"], info["action_masks"]]), dtype=torch.bool)
    action_batch = torch.as_tensor(np.stack([actions, actions]), dtype=torch.long)
    logp_batch, entropy_batch, value_batch = model.evaluate(obs_batch, global_batch, action_batch, mask_batch)
    assert logp_batch.shape == entropy_batch.shape == value_batch.shape == (2,)
    next_obs, rewards, terminated, truncated, next_info = env.step(actions)
    assert next_obs.shape == observations.shape
    assert rewards.shape == (2,)


def test_multi_agent_training_smoke(tmp_path):
    rows = train_multi_agent(episodes=2, device="cpu", output_dir=str(tmp_path),
                             max_steps=6, ppo_epochs=1, seed=8)
    assert len(rows) == 2
    assert (tmp_path / "mappo.pt").is_file()
    assert all(np.isfinite(row["policy_loss"]) for row in rows)


def test_parallel_a2c_training_smoke(tmp_path):
    rows = train_on_policy("a2c", total_updates=1, num_envs=2, rollout_steps=2,
                           device="cpu", parallel=True, output_dir=str(tmp_path / "parallel"),
                           seed=23)
    assert len(rows) == 1
    assert (tmp_path / "parallel" / "a2c_actor_critic.pt").is_file()


def test_continuous_training_logs_incomplete_final_episode(tmp_path):
    rows = train_continuous("td3", total_steps=3, device="cpu", output_dir=str(tmp_path),
                            warmup_steps=10, batch_size=2, max_episode_steps=10, seed=31)
    assert len(rows) == 1
    assert rows[0]["complete"] == 0
    with (tmp_path / "metrics.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert records[-1]["complete"] == "0"
