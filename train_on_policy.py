import argparse

from on_policy import train_on_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["ppo", "a2c"], required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    output = args.output_dir or f"outputs/{args.algorithm}"
    train_on_policy(args.algorithm, args.updates, args.envs, args.rollout_steps,
                    args.device, args.parallel, output)


if __name__ == "__main__":
    main()
