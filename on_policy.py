import csv
import os
import random
import time
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from config import EnvConfig
from environment import GridWorld
from vector_env import AsyncVectorEnv, SyncVectorEnv


class ActorCritic(nn.Module):
    def __init__(self, observation_size, action_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
        )
        self.policy = nn.Linear(128, action_size)
        self.value = nn.Linear(128, 1)

    def forward(self, observations, action_masks=None):
        features = self.encoder(observations)
        logits = self.policy(features)
        if action_masks is not None:
            masks = action_masks.to(dtype=torch.bool)
            logits = logits.masked_fill(~masks, -1e9)
        return logits, self.value(features).squeeze(-1)

    def distribution(self, observations, action_masks=None):
        logits, values = self(observations, action_masks)
        return Categorical(logits=logits), values


def compute_gae(rewards, values, dones, next_value, gamma=0.99, gae_lambda=0.95):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_advantage = np.zeros(rewards.shape[1], dtype=np.float32)
    for step in reversed(range(rewards.shape[0])):
        next_values = np.asarray(next_value, dtype=np.float32) if step == rewards.shape[0] - 1 else values[step + 1]
        continuation = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_values * continuation - values[step]
        last_advantage = delta + gamma * gae_lambda * continuation * last_advantage
        advantages[step] = last_advantage
    return advantages, advantages + values


def _make_vector_env(num_envs, parallel, env_config):
    fns = [partial(GridWorld, EnvConfig(**vars(env_config))) for _ in range(num_envs)]
    return AsyncVectorEnv(fns) if parallel else SyncVectorEnv(fns)


def train_on_policy(algorithm="ppo", total_updates=10, num_envs=4, rollout_steps=64,
                    device="cpu", parallel=False, output_dir="outputs/on_policy",
                    seed=42, ppo_epochs=4, minibatch_size=128):
    algorithm = algorithm.lower()
    if algorithm not in {"ppo", "a2c"}:
        raise ValueError("algorithm must be 'ppo' or 'a2c'")
    if min(total_updates, num_envs, rollout_steps, ppo_epochs, minibatch_size) < 1:
        raise ValueError("Training dimensions must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device) == "cpu":
        torch.set_num_threads(1)
    env_config = EnvConfig(max_steps=100, obstacle_count=7, randomize_start_goal=True, seed=seed)
    vector_env = _make_vector_env(num_envs, parallel, env_config)
    device = torch.device(device)
    observation_size = vector_env.envs[0].observation_size if not parallel else 4 + env_config.size ** 2
    model = ActorCritic(observation_size, 4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4 if algorithm == "ppo" else 7e-4)
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.csv")
    start_time = time.perf_counter()
    observations, infos = vector_env.reset(seed=seed)
    rows = []

    try:
        with open(metrics_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "algorithm", "update", "mean_reward", "success_rate", "policy_loss",
                "value_loss", "entropy", "elapsed_seconds",
            ])
            writer.writeheader()
            for update in range(1, total_updates + 1):
                obs_buffer, mask_buffer, action_buffer = [], [], []
                log_prob_buffer, reward_buffer, done_buffer, value_buffer = [], [], [], []
                completed_successes = []
                for _ in range(rollout_steps):
                    action_masks = np.stack([info.get("action_mask", np.ones(4, dtype=bool)) for info in infos])
                    obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=device)
                    mask_tensor = torch.as_tensor(action_masks, dtype=torch.bool, device=device)
                    with torch.no_grad():
                        distribution, values = model.distribution(obs_tensor, mask_tensor)
                        actions = distribution.sample()
                        log_probs = distribution.log_prob(actions)
                    next_obs, rewards, dones, next_infos = vector_env.step(actions.cpu().numpy())
                    obs_buffer.append(observations.copy())
                    mask_buffer.append(action_masks.copy())
                    action_buffer.append(actions.cpu().numpy())
                    log_prob_buffer.append(log_probs.cpu().numpy())
                    reward_buffer.append(rewards.copy())
                    done_buffer.append(dones.astype(np.float32))
                    value_buffer.append(values.cpu().numpy())
                    for idx, done in enumerate(dones):
                        if done:
                            completed_successes.append(float(next_infos[idx].get("terminated", False)))
                    observations, infos = next_obs, next_infos

                obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=device)
                mask_tensor = torch.as_tensor(
                    np.stack([i.get("action_mask", np.ones(4, bool)) for i in infos]),
                    dtype=torch.bool, device=device,
                )
                with torch.no_grad():
                    _, next_values = model.distribution(obs_tensor, mask_tensor)
                advantages, returns = compute_gae(
                    reward_buffer, value_buffer, done_buffer, next_values.cpu().numpy()
                )
                obs_t = torch.as_tensor(np.concatenate(obs_buffer), dtype=torch.float32, device=device)
                masks_t = torch.as_tensor(np.concatenate(mask_buffer), dtype=torch.bool, device=device)
                actions_t = torch.as_tensor(np.concatenate(action_buffer), dtype=torch.long, device=device)
                old_log_t = torch.as_tensor(np.concatenate(log_prob_buffer), dtype=torch.float32, device=device)
                adv_t = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32, device=device)
                ret_t = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

                policy_losses, value_losses, entropies = [], [], []
                count = len(obs_t)
                if algorithm == "ppo":
                    for _ in range(ppo_epochs):
                        indices = torch.randperm(count, device=device)
                        for start in range(0, count, minibatch_size):
                            batch_idx = indices[start:start + minibatch_size]
                            dist, values = model.distribution(obs_t[batch_idx], masks_t[batch_idx])
                            new_log_probs = dist.log_prob(actions_t[batch_idx])
                            ratio = (new_log_probs - old_log_t[batch_idx]).exp()
                            surrogate1 = ratio * adv_t[batch_idx]
                            surrogate2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[batch_idx]
                            policy_loss = -torch.minimum(surrogate1, surrogate2).mean()
                            value_loss = nn.functional.mse_loss(values, ret_t[batch_idx])
                            entropy = dist.entropy().mean()
                            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                            optimizer.step()
                            policy_losses.append(float(policy_loss.detach()))
                            value_losses.append(float(value_loss.detach()))
                            entropies.append(float(entropy.detach()))
                else:
                    dist, values = model.distribution(obs_t, masks_t)
                    policy_loss = -(dist.log_prob(actions_t) * adv_t.detach()).mean()
                    value_loss = nn.functional.mse_loss(values, ret_t)
                    entropy = dist.entropy().mean()
                    loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    policy_losses.append(float(policy_loss.detach()))
                    value_losses.append(float(value_loss.detach()))
                    entropies.append(float(entropy.detach()))

                row = {
                    "algorithm": algorithm,
                    "update": update,
                    "mean_reward": float(np.mean(reward_buffer)),
                    "success_rate": float(np.mean(completed_successes)) if completed_successes else float("nan"),
                    "policy_loss": float(np.mean(policy_losses)),
                    "value_loss": float(np.mean(value_losses)),
                    "entropy": float(np.mean(entropies)),
                    "elapsed_seconds": time.perf_counter() - start_time,
                }
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f"{algorithm.upper()} update={update}/{total_updates} reward={row['mean_reward']:.3f} "
                      f"policy_loss={row['policy_loss']:.4f}")
        torch.save({"model": model.state_dict(), "algorithm": algorithm,
                    "observation_size": observation_size, "action_size": 4},
                   os.path.join(output_dir, f"{algorithm}_actor_critic.pt"))
    finally:
        vector_env.close()
    return rows
