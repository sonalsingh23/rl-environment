import argparse
import csv
import json
import os
import random
from dataclasses import asdict

import numpy as np
import torch

from agent import DQNAgent
from config import EnvConfig, TrainConfig
from environment import GridWorld
from replay_buffer import PrioritizedReplayBuffer


def evaluate_agent(agent, env_config, episodes, seed):
    env = GridWorld(env_config)
    returns, lengths, efficiencies = [], [], []
    successes = 0
    collision_count = 0
    total_steps = 0

    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)
        episode_return = 0.0
        episode_collisions = 0
        for step in range(1, env.config.max_steps + 1):
            action = agent.act(state, action_mask=info["action_mask"])
            state, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            episode_collisions += int(info["collision"])
            if terminated or truncated:
                successes += int(terminated)
                lengths.append(step)
                shortest = max(1, info["shortest_path_length"])
                efficiencies.append(shortest / step if terminated else 0.0)
                break
        returns.append(episode_return)
        collision_count += episode_collisions
        total_steps += step

    return {
        "success_rate": successes / episodes,
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(lengths)),
        "path_efficiency": float(np.mean(efficiencies)),
        "collisions_per_step": collision_count / max(1, total_steps),
    }


def save_checkpoint(path, agent, cfg, grid_size, episode, score):
    torch.save({
        "model": agent.online.state_dict(),
        "state_size": agent.online.features[0].in_features,
        "action_size": agent.action_size,
        "grid_size": grid_size,
        "episode": episode,
        "evaluation_score": score,
        "config": asdict(cfg),
        "architecture": "double_dueling_dqn",
    }, path)


def train(cfg, requested_device="auto"):
    if cfg.episodes < 1 or cfg.eval_interval < 1 or cfg.eval_episodes < 1:
        raise ValueError("episodes, eval_interval, and eval_episodes must be positive")
    if cfg.batch_size < 1 or cfg.warmup_steps < 1:
        raise ValueError("batch_size and warmup_steps must be positive")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = "cuda" if requested_device == "auto" and torch.cuda.is_available() else requested_device
    if device == "auto":
        device = "cpu"

    env_config = EnvConfig(
        max_steps=cfg.max_steps,
        obstacle_count=cfg.curriculum_levels[0],
        randomize_start_goal=True,
        seed=cfg.seed,
    )
    env = GridWorld(env_config)
    agent = DQNAgent(
        env.observation_size,
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        device=device,
        seed=cfg.seed,
    )
    replay = PrioritizedReplayBuffer(
        cfg.replay_capacity, alpha=cfg.per_alpha, seed=cfg.seed
    )
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "experiment.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "training": asdict(cfg),
            "environment": asdict(env_config),
            "device": device,
        }, handle, indent=2)

    log_path = os.path.join(cfg.output_dir, "training.csv")
    global_step = 0
    best_score = -1.0
    fields = [
        "episode", "curriculum_obstacles", "return", "steps", "epsilon", "mean_loss",
        "success", "eval_success_rate", "eval_mean_return", "eval_mean_steps",
        "eval_path_efficiency", "eval_collisions_per_step",
    ]

    with open(log_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for episode in range(1, cfg.episodes + 1):
            level = min(
                (episode - 1) * len(cfg.curriculum_levels) // max(1, cfg.episodes),
                len(cfg.curriculum_levels) - 1,
            )
            env.config.obstacle_count = cfg.curriculum_levels[level]
            state, info = env.reset(seed=cfg.seed + episode)
            episode_return = 0.0
            losses = []
            success = False

            for step in range(1, cfg.max_steps + 1):
                fraction = min(1.0, global_step / max(1, cfg.epsilon_decay_steps))
                epsilon = cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)
                beta = cfg.per_beta_start + (1.0 - cfg.per_beta_start) * fraction
                action = agent.act(state, epsilon, info["action_mask"])
                next_state, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                replay.add(
                    state, action, reward, next_state, done,
                    next_action_mask=next_info["action_mask"],
                )
                state, info = next_state, next_info
                episode_return += reward
                global_step += 1

                if len(replay) >= max(cfg.batch_size, cfg.warmup_steps):
                    batch = replay.sample(cfg.batch_size, beta=beta)
                    loss, td_errors, indices = agent.learn(batch)
                    replay.update_priorities(indices, td_errors)
                    losses.append(loss)

                if global_step % cfg.target_update == 0:
                    agent.update_target()
                if done:
                    success = terminated
                    break

            row = {
                "episode": episode,
                "curriculum_obstacles": env.config.obstacle_count,
                "return": episode_return,
                "steps": step,
                "epsilon": epsilon,
                "mean_loss": float(np.mean(losses)) if losses else 0.0,
                "success": int(success),
            }

            if episode % cfg.eval_interval == 0 or episode == cfg.episodes:
                eval_config = EnvConfig(
                    max_steps=cfg.max_steps,
                    obstacle_count=env.config.obstacle_count,
                    randomize_start_goal=True,
                )
                metrics = evaluate_agent(
                    agent, eval_config, cfg.eval_episodes,
                    seed=100000 + episode * cfg.eval_episodes,
                )
                row.update({
                    "eval_success_rate": metrics["success_rate"],
                    "eval_mean_return": metrics["mean_return"],
                    "eval_mean_steps": metrics["mean_steps"],
                    "eval_path_efficiency": metrics["path_efficiency"],
                    "eval_collisions_per_step": metrics["collisions_per_step"],
                })
                score = metrics["success_rate"]
                if score > best_score:
                    best_score = score
                    save_checkpoint(
                        os.path.join(cfg.output_dir, "best_model.pt"),
                        agent, cfg, env.size, episode, score,
                    )
                print(
                    f"episode={episode:04d} eval_success={score:.3f} "
                    f"mean_return={metrics['mean_return']:.3f} device={device}"
                )

            writer.writerow(row)
            if episode == 1 or episode % 50 == 0:
                print(
                    f"episode={episode:04d} return={episode_return:.3f} steps={step} "
                    f"epsilon={epsilon:.3f} success={int(success)} "
                    f"obstacles={env.config.obstacle_count}"
                )

    save_checkpoint(
        os.path.join(cfg.output_dir, "latest_model.pt"),
        agent, cfg, env.size, cfg.episodes, best_score,
    )
    print(f"best_model={os.path.join(cfg.output_dir, 'best_model.pt')}")
    print(f"latest_model={os.path.join(cfg.output_dir, 'latest_model.pt')}")
    print(f"metrics={log_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    if min(args.eval_interval, args.eval_episodes, args.max_steps,
           args.batch_size, args.warmup_steps) < 1:
        parser.error("all step, batch, warmup and evaluation values must be positive")

    cfg = TrainConfig(
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        output_dir=args.output_dir,
    )
    train(cfg, requested_device=args.device)


if __name__ == "__main__":
    main()
