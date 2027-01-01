from dataclasses import dataclass


@dataclass
class EnvConfig:
    size: int = 7
    max_steps: int = 100
    obstacle_count: int = 7
    seed: int = 42
    randomize_start_goal: bool = False
    max_generation_attempts: int = 100
    step_reward: float = -0.02
    collision_reward: float = -0.15
    goal_reward: float = 1.0
    progress_reward_scale: float = 0.05


@dataclass
class TrainConfig:
    episodes: int = 1200
    max_steps: int = 100
    grid_size: int = 7
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    replay_capacity: int = 20000
    warmup_steps: int = 500
    target_update: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 12000
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    seed: int = 42
    eval_interval: int = 50
    eval_episodes: int = 20
    curriculum_levels: tuple = (3, 7, 11)
    output_dir: str = "outputs"
