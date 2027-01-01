import argparse
import csv
import os
import random
import numpy as np
import torch
from config import EnvConfig, TrainConfig
from environment import GridWorld
from agent import DQNAgent
from replay_buffer import ReplayBuffer

def train(cfg, requested_device="auto"):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = "cuda" if requested_device == "auto" and torch.cuda.is_available() else requested_device
    if device == "auto":
        device = "cpu"
    env = GridWorld(EnvConfig(seed=cfg.seed, max_steps=cfg.max_steps))
    agent = DQNAgent(env.observation_size, learning_rate=cfg.learning_rate,
                     gamma=cfg.gamma, device=device, seed=cfg.seed)
    replay = ReplayBuffer(cfg.replay_capacity, cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    log_path = os.path.join(cfg.output_dir, "training.csv")
    global_step = 0
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "return", "steps", "epsilon", "mean_loss", "success"])
        for episode in range(1, cfg.episodes + 1):
            state, _ = env.reset(seed=cfg.seed + episode)
            episode_return, losses, success = 0.0, [], False
            for step in range(1, cfg.max_steps + 1):
                fraction = min(1.0, global_step / max(1, cfg.epsilon_decay_steps))
                epsilon = cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)
                action = agent.act(state, epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                replay.add(state, action, reward, next_state, done)
                state = next_state
                episode_return += reward
                global_step += 1
                if len(replay) >= max(cfg.batch_size, cfg.warmup_steps):
                    losses.append(agent.learn(replay.sample(cfg.batch_size)))
                if global_step % cfg.target_update == 0:
                    agent.update_target()
                if done:
                    success = terminated
                    break
            mean_loss = float(np.mean(losses)) if losses else 0.0
            writer.writerow([episode, episode_return, step, epsilon, mean_loss, int(success)])
            if episode == 1 or episode % 50 == 0:
                print(f"episode={episode:04d} return={episode_return:.3f} steps={step} "
                      f"epsilon={epsilon:.3f} success={int(success)} device={device}")
    checkpoint = os.path.join(cfg.output_dir, "dqn_gridworld.pt")
    torch.save({"model": agent.online.state_dict(), "state_size": env.observation_size,
                "action_size": 4, "grid_size": env.size}, checkpoint)
    print(f"checkpoint={checkpoint}")
    print(f"log={log_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    train(TrainConfig(episodes=args.episodes), requested_device=args.device)

if __name__ == "__main__":
    main()
