import csv

import torch

from config import TrainConfig
from train import train


def test_short_cpu_training_writes_metrics_and_loadable_checkpoint(tmp_path):
    config = TrainConfig(
        episodes=2,
        max_steps=12,
        batch_size=2,
        replay_capacity=32,
        warmup_steps=2,
        target_update=2,
        epsilon_decay_steps=10,
        eval_interval=1,
        eval_episodes=2,
        curriculum_levels=(1, 2),
        output_dir=str(tmp_path),
        seed=17,
    )

    train(config, requested_device="cpu")

    checkpoint_path = tmp_path / "latest_model.pt"
    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["architecture"] == "double_dueling_dqn"
    assert checkpoint["grid_size"] == 7
    assert checkpoint["episode"] == 2

    with (tmp_path / "training.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(float(row["mean_loss"]) >= 0 for row in rows)
    assert all(row["eval_success_rate"] != "" for row in rows)
    assert (tmp_path / "experiment.json").is_file()
