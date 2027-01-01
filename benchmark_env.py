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
    if args.steps < 1:
        parser.error("steps must be positive")
    env = GridWorld(EnvConfig(
        size=args.size,
        obstacle_count=args.obstacles,
        max_steps=args.steps,
    ))
    env.reset(seed=42)
    start = time.perf_counter()
    completed = 0
    for index in range(args.steps):
        _, _, terminated, truncated, _ = env.step(index % 4)
        completed += 1
        if terminated or truncated:
            env.reset(seed=43 + index)
    elapsed = time.perf_counter() - start
    print(
        f"steps={completed} elapsed_seconds={elapsed:.4f} "
        f"steps_per_second={completed / elapsed:.1f}"
    )


if __name__ == "__main__":
    main()
