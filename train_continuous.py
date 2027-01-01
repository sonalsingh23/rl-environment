import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from continuous_agents import ContinuousReplayBuffer, SACAgent, TD3Agent
from continuous_env import PointMassEnv


def train_continuous(algorithm="sac", total_steps=20000, device="cpu", output_dir=None,
                     seed=42, warmup_steps=500, batch_size=128, max_episode_steps=200):
    algorithm = algorithm.lower()
    if algorithm not in {"sac", "td3"}:
        raise ValueError("algorithm must be sac or td3")
    if min(total_steps, warmup_steps, batch_size, max_episode_steps) < 1:
        raise ValueError("step and batch parameters must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device) == "cpu":
        torch.set_num_threads(1)
    env = PointMassEnv(max_steps=max_episode_steps, seed=seed)
    agent_class = SACAgent if algorithm == "sac" else TD3Agent
    agent = agent_class(env.observation_dim, env.action_dim, device=device)
    replay = ContinuousReplayBuffer(capacity=100000, seed=seed)
    output_dir = output_dir or os.path.join("outputs", algorithm)
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.csv")
    start_time = time.perf_counter()
    state, _ = env.reset(seed=seed)
    episode_return, episode_steps, episode = 0.0, 0, 0
    actor_losses, critic_losses = [], []
    rows = []
    with open(metrics_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["algorithm", "episode", "total_steps", "episode_return",
            "episode_steps", "success", "complete", "actor_loss", "critic_loss", "elapsed_seconds"])
        writer.writeheader()
        for step in range(1, total_steps + 1):
            if step <= warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            else:
                action = agent.act(state)
                if algorithm == "td3":
                    action = np.clip(action + np.random.normal(0, 0.1, size=env.action_dim), -1, 1)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            replay.add(state, action, reward, next_state, done)
            state = next_state
            episode_return += reward
            episode_steps += 1
            if len(replay) >= max(batch_size, warmup_steps):
                update = agent.update(replay.sample(batch_size))
                if np.isfinite(update["actor_loss"]):
                    actor_losses.append(update["actor_loss"])
                critic_losses.append(update["critic_loss"])
            if done:
                episode += 1
                row = {"algorithm": algorithm, "episode": episode, "total_steps": step,
                       "episode_return": episode_return, "episode_steps": episode_steps,
                       "success": int(terminated), "complete": 1,
                       "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
                       "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
                       "elapsed_seconds": time.perf_counter()-start_time}
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f"{algorithm.upper()} episode={episode} return={episode_return:.3f} success={int(terminated)}")
                state, _ = env.reset(seed=seed + episode)
                episode_return, episode_steps = 0.0, 0
                actor_losses, critic_losses = [], []
        if episode_steps > 0:
            row = {"algorithm": algorithm, "episode": episode + 1, "total_steps": total_steps,
                   "episode_return": episode_return, "episode_steps": episode_steps,
                   "success": 0, "complete": 0,
                   "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
                   "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
                   "elapsed_seconds": time.perf_counter() - start_time}
            writer.writerow(row)
            rows.append(row)
    torch.save({"actor": agent.actor.state_dict(), "algorithm": algorithm,
                "observation_dim": env.observation_dim, "action_dim": env.action_dim},
               os.path.join(output_dir, f"{algorithm}_actor.pt"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["sac", "td3"], required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    args = parser.parse_args()
    train_continuous(args.algorithm, args.steps, args.device, args.output_dir,
                     warmup_steps=args.warmup_steps, batch_size=args.batch_size,
                     max_episode_steps=args.max_episode_steps)


if __name__ == "__main__":
    main()
