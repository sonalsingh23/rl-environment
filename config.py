from dataclasses import dataclass

@dataclass
class EnvConfig:
    size: int = 7
    max_steps: int = 100
    obstacle_count: int = 7
    seed: int = 42

@dataclass
class TrainConfig:
    episodes: int = 1200
    max_steps: int = 100
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    replay_capacity: int = 20000
    warmup_steps: int = 500
    target_update: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 12000
    seed: int = 42
    output_dir: str = "outputs"
