import argparse
import numpy as np
import torch
from config import EnvConfig
from environment import GridWorld
from agent import DQNAgent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--checkpoint", default="outputs/dqn_gridworld.pt")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    env = GridWorld(EnvConfig(size=checkpoint["grid_size"], obstacle_count=7))
    agent = DQNAgent(checkpoint["state_size"], checkpoint["action_size"], device=device)
    agent.online.load_state_dict(checkpoint["model"])
    successes, returns = 0, []
    for episode in range(args.episodes):
        state, _ = env.reset(seed=10000 + episode)
        total = 0.0
        for _ in range(env.config.max_steps):
            action = agent.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if args.render:
                print(env.render(), "\n")
            if terminated or truncated:
                successes += int(terminated)
                break
        returns.append(total)
    print(f"episodes={args.episodes} success_rate={successes / args.episodes:.3f} "
          f"mean_return={np.mean(returns):.3f}")

if __name__ == "__main__":
    main()
