import argparse
import csv
import os

import numpy as np
import torch

from agent import DQNAgent
from config import EnvConfig
from environment import GridWorld


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--checkpoint", default="outputs/best_model.pt")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--csv", default="outputs/evaluation.csv")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    agent = DQNAgent(checkpoint["state_size"], checkpoint["action_size"], device=device)
    agent.online.load_state_dict(checkpoint["model"])
    agent.online.eval()
    training_config = checkpoint.get("config", {})
    env = GridWorld(EnvConfig(
        size=checkpoint["grid_size"],
        max_steps=training_config.get("max_steps", 100),
        obstacle_count=7,
        randomize_start_goal=True,
    ))

    records = []
    for episode in range(args.episodes):
        state, info = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        collisions = 0
        terminated = False
        for step in range(1, env.config.max_steps + 1):
            action = agent.act(state, action_mask=info["action_mask"])
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            collisions += int(info["collision"])
            if args.render:
                print(f"episode={episode + 1} step={step}\n{env.render(show_path=True)}\n")
            if terminated or truncated:
                break
        records.append({
            "episode": episode + 1,
            "return": total_reward,
            "steps": step,
            "success": int(terminated),
            "collisions": collisions,
            "path_efficiency": info["shortest_path_length"] / step if terminated else 0.0,
        })

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    success_rate = np.mean([row["success"] for row in records])
    mean_return = np.mean([row["return"] for row in records])
    mean_steps = np.mean([row["steps"] for row in records])
    path_efficiency = np.mean([row["path_efficiency"] for row in records])
    collision_rate = sum(row["collisions"] for row in records) / max(
        1, sum(row["steps"] for row in records)
    )
    print(
        f"episodes={args.episodes} success_rate={success_rate:.3f} "
        f"mean_return={mean_return:.3f} mean_steps={mean_steps:.2f} "
        f"path_efficiency={path_efficiency:.3f} collisions_per_step={collision_rate:.3f}"
    )
    print(f"evaluation_csv={args.csv}")


if __name__ == "__main__":
    main()
