import csv
from copy import deepcopy

import pytest

from warehouse_marl.config import ExperimentConfig
from warehouse_marl.evaluation import evaluate, evaluation_seeds
from warehouse_marl.selection import select_checkpoint
from warehouse_marl.utils import load_checkpoint, save_torch, write_json


def selection_run(tmp_path):
    path = tmp_path / "training"
    cfg = ExperimentConfig(total_steps=100).validate().to_dict()
    write_json(path / "config.json", cfg)
    write_json(path / "manifest.json", {"status": "completed", "completed_steps": 100})
    with (path / "validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "split", "deliveries_per_1000_steps"])
        writer.writeheader()
        for step, score in [(0, 0), (50, 2), (100, 2)]:
            writer.writerow(dict(step=step, split="validation", deliveries_per_1000_steps=score))
            save_torch(
                path / f"policy_step_{step}.pt", {"step": step, "config": cfg, "resumable": False}
            )
    return path


def test_selection_uses_validation_and_earliest_tie_without_changing_final(tmp_path):
    path = selection_run(tmp_path)
    # An unrelated test result must never influence selection.
    write_json(path / "test_evaluation/summary.json", {"best_step": 100, "score": 999})
    final = (path / "policy_step_100.pt").read_bytes()
    output = tmp_path / "selection"
    record = select_checkpoint(path, output)
    assert record["selected_step"] == 50
    assert (output / "policy.pt").read_bytes() == (path / "policy_step_50.pt").read_bytes()
    assert (path / "policy_step_100.pt").read_bytes() == final
    with pytest.raises(FileExistsError):
        select_checkpoint(path, output)


def test_selection_rejects_test_rows_mislabelled_as_validation_log(tmp_path):
    path = selection_run(tmp_path)
    text = (path / "validation.csv").read_text().replace("50,validation,2", "50,test,2")
    (path / "validation.csv").write_text(text)
    with pytest.raises(ValueError, match="validation rows only"):
        select_checkpoint(path, tmp_path / "selection")


def test_selection_does_not_fall_back_when_recorded_policy_is_missing(tmp_path):
    path = selection_run(tmp_path)
    (path / "policy_step_50.pt").unlink()
    with pytest.raises(FileNotFoundError, match="snapshot is missing"):
        select_checkpoint(path, tmp_path / "selection")


def test_selection_rejects_snapshot_with_different_training_configuration(tmp_path):
    path = selection_run(tmp_path)
    state = load_checkpoint(path / "policy_step_50.pt")
    state["config"] = deepcopy(state["config"])
    state["config"]["seed"] = 42
    save_torch(path / "policy_step_50.pt", state)
    with pytest.raises(ValueError, match="does not match"):
        select_checkpoint(path, tmp_path / "selection")


def test_fresh_evaluation_offsets_are_reproducible_and_keep_splits_disjoint():
    cfg = ExperimentConfig().validate()
    cfg.environment.episode_limit = 5
    first, records1 = evaluate(cfg, episodes=3, seed_offset=100)
    second, records2 = evaluate(cfg, episodes=3, seed_offset=100)
    assert records1 == records2
    assert first["seed_list"] == list(range(2_000_000_100, 2_000_000_103))
    assert first["seed_list"] == second["seed_list"]
    assert set(first["seed_list"]).isdisjoint(evaluation_seeds("test", 50))
    with pytest.raises(ValueError, match="another split"):
        evaluation_seeds("validation", 2, 999_999_999)
    with pytest.raises(ValueError):
        evaluation_seeds("test", 2, -1)
