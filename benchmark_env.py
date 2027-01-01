import argparse
import time

from config import EnvConfig
from environment import GridWorld


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--size", type=int, default=15)
    parser.add_argument("--obstacles", type=int, default=30)
    args = parser.parse_args()
    if min(args.steps, args.size) < 1:
        parser.error("steps and size must be positive")
    env = GridWorld(EnvConfig(size=max(4, args.size), obstacle_count=args.obstacles,
                              max_steps=max(args.steps, 1), randomize_start_goal=True))
    env.reset(seed=42)
    start = time.perf_counter()
    for index in range(args.steps):
        _, _, terminated, truncated, _ = env.step(index % 4)
        if terminated or truncated:
            env.reset(seed=43 + index)
    elapsed = time.perf_counter() - start
    print(f"steps={args.steps} elapsed_seconds={elapsed:.4f} steps_per_second={args.steps / elapsed:.1f}")


if __name__ == "__main__":
    main()
