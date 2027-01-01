import argparse
import csv
import os
import time

import numpy as np
import torch
from torch import nn

from multi_agent import CooperativeGridWorld, MAPPOAgent
from on_policy import compute_gae


def train_multi_agent(episodes=100, device="cpu", output_dir="outputs/mappo", seed=42,
                      max_steps=100, ppo_epochs=4):
    if min(episodes, max_steps, ppo_epochs) < 1:
        raise ValueError("episodes, max_steps and ppo_epochs must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device) == "cpu":
        torch.set_num_threads(1)
    env = CooperativeGridWorld(max_steps=max_steps, seed=seed)
    device_obj = torch.device(device)
    model = MAPPOAgent(env.observation_size).to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "metrics.csv")
    start_time = time.perf_counter()
    rows = []
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["algorithm", "episode", "team_return", "success",
            "steps", "policy_loss", "value_loss", "elapsed_seconds"])
        writer.writeheader()
        for episode in range(1, episodes + 1):
            obs, info = env.reset(seed=seed + episode)
            observations, global_states, masks = [], [], []
            actions, log_probs, rewards, dones, values = [], [], [], [], []
            team_return, success = 0.0, False
            for step in range(1, max_steps + 1):
                action, log_prob, value = model.act(obs, info["action_masks"])
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                observations.append(obs.copy())
                global_states.append(obs.reshape(-1).copy())
                masks.append(info["action_masks"].copy())
                actions.append(action.copy())
                log_probs.append(log_prob.copy())
                rewards.append(float(np.mean(reward)))
                dones.append(float(terminated or truncated))
                values.append(float(value.detach().cpu()))
                team_return += float(np.mean(reward))
                obs, info = next_obs, next_info
                if terminated or truncated:
                    success = bool(terminated)
                    break
            reward_array = np.asarray(rewards, np.float32).reshape(-1, 1)
            value_array = np.asarray(values, np.float32).reshape(-1, 1)
            done_array = np.asarray(dones, np.float32).reshape(-1, 1)
            advantages, returns = compute_gae(reward_array, value_array, done_array,
                                                np.asarray([0.0], np.float32))
            obs_t = torch.as_tensor(np.stack(observations), dtype=torch.float32, device=device_obj)
            global_t = torch.as_tensor(np.stack(global_states), dtype=torch.float32, device=device_obj)
            mask_t = torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device_obj)
            action_t = torch.as_tensor(np.stack(actions), dtype=torch.long, device=device_obj)
            old_log_t = torch.as_tensor(np.asarray(log_probs).sum(axis=1), dtype=torch.float32, device=device_obj)
            adv_t = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32, device=device_obj)
            ret_t = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device_obj)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
            policy_losses, value_losses = [], []
            for _ in range(ppo_epochs):
                new_log, entropy, predicted = model.evaluate(obs_t, global_t, action_t, mask_t)
                ratio = (new_log - old_log_t).exp()
                policy_loss = -torch.minimum(ratio * adv_t,
                    torch.clamp(ratio, 0.8, 1.2) * adv_t).mean()
                value_loss = nn.functional.mse_loss(predicted, ret_t)
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
            row = {"algorithm": "mappo", "episode": episode, "team_return": team_return,
                   "success": int(success), "steps": step, "policy_loss": float(np.mean(policy_losses)),
                   "value_loss": float(np.mean(value_losses)), "elapsed_seconds": time.perf_counter()-start_time}
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if episode == 1 or episode % 25 == 0:
                print(f"MAPPO episode={episode} team_return={team_return:.3f} success={int(success)}")
    torch.save({"model": model.state_dict(), "observation_size": env.observation_size,
                "num_agents": env.num_agents, "algorithm": "mappo"}, os.path.join(output_dir, "mappo.pt"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--output-dir", default="outputs/mappo")
    args = parser.parse_args()
    train_multi_agent(args.episodes, args.device, args.output_dir, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
