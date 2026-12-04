import json
from copy import deepcopy

import pytest

from warehouse_marl.analysis import analyze
from warehouse_marl.config import ExperimentConfig
from warehouse_marl.utils import write_json


def fake_run(path, config, test_seed_count=None):
    write_json(path / "config.json", config.to_dict())
    write_json(
        path / "manifest.json",
        {
            "condition": config.condition,
            "seed": config.seed,
            "status": "completed",
            "completed_steps": config.total_steps,
            "updates": 1,
            "wall_seconds": 1.0,
        },
    )
    if test_seed_count:
        write_json(
            path / "test_evaluation" / "summary.json",
            {
                "policy": config.condition,
                "training_seed": config.seed,
                "training_steps": config.total_steps,
                "split": "test",
                "seed_list": list(range(2_000_000_000, 2_000_000_000 + test_seed_count)),
                "environment": config.environment.__dict__,
            },
        )


def test_repeated_training_seed_is_not_counted_as_independent(tmp_path):
    cfg = ExperimentConfig().validate()
    fake_run(tmp_path / "one", cfg)
    fake_run(tmp_path / "two", cfg)
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(tmp_path)


def test_different_tasks_are_not_pooled(tmp_path):
    first = ExperimentConfig().validate()
    second = deepcopy(first)
    second.condition = "iql"
    second.environment.sensor_range = 2
    fake_run(tmp_path / "one", first)
    fake_run(tmp_path / "two", second)
    with pytest.raises(ValueError, match="Incompatible"):
        analyze(tmp_path)


def test_combining_rounds_requires_explicit_output_and_rejects_repeated_seeds(tmp_path):
    first = tmp_path / "round1"
    second = tmp_path / "round2"
    cfg = ExperimentConfig().validate()
    fake_run(first / "vdn", cfg)
    fake_run(second / "vdn", cfg)
    with pytest.raises(ValueError, match="separate output"):
        analyze(first, additional_roots=[second])
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(first, tmp_path / "pooled", additional_roots=[second])


def test_pooled_variability_counts_trained_policies_not_test_episodes(tmp_path):
    first, second = tmp_path / "round1", tmp_path / "round2"
    for root, seed, score in [(first, 0, 1.0), (second, 1, 3.0)]:
        cfg = ExperimentConfig(seed=seed).validate()
        fake_run(root / "vdn", cfg, 50)
        path = root / "vdn/test_evaluation/summary.json"
        summary = json.loads(path.read_text())
        summary.update(deliveries_per_1000_steps=score, zero_delivery_episode_rate=0.5)
        write_json(path, summary)
        (root / "vdn/validation.csv").write_text(
            f"step,deliveries_per_1000_steps\n0,0\n{cfg.total_steps},{score}\n"
        )
    output = analyze(first, tmp_path / "pooled", additional_roots=[second])
    result = output["aggregate_test_results"]["vdn"]
    assert result["n_training_seeds"] == 2
    assert result["mean_deliveries_per_1000_steps"] == 2
    assert result["std_across_training_seeds"] == pytest.approx(2**0.5)


def test_different_evaluation_seed_lists_are_rejected_across_methods(tmp_path):
    first = ExperimentConfig().validate()
    second = deepcopy(first)
    second.condition = "iql"
    fake_run(tmp_path / "one", first, 3)
    fake_run(tmp_path / "two", second, 4)
    with pytest.raises(ValueError, match="identical held-out"):
        analyze(tmp_path)
