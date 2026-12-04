import csv
from pathlib import Path

import pytest
import torch

from warehouse_marl.config import ExperimentConfig, curriculum_stage, epsilon_at, stage_end
from warehouse_marl.evaluation import actor_from_checkpoint, evaluate, evaluation_seeds
from warehouse_marl.training import train


def quick_config(condition="vdn"):
    cfg = ExperimentConfig(
        condition=condition,
        total_steps=100,
        device="cpu",
        hidden_dim=8,
        batch_size=2,
        warmup_episodes=1,
        updates_per_episode=1,
        eval_interval=50,
        validation_episodes=1,
        checkpoint_interval=40,
        epsilon_anneal_steps=80,
        log_interval_episodes=10,
    )
    cfg.environment.episode_limit = 20
    return cfg.validate()


def test_curriculum_exact_boundary_and_seed_namespaces():
    cfg = quick_config("vdn_curriculum")
    assert curriculum_stage(cfg, 29) == "easy"
    assert curriculum_stage(cfg, 30) == "standard"
    assert stage_end(cfg, 0) == 30
    assert epsilon_at(cfg, 0) == 1
    assert epsilon_at(cfg, 999) == pytest.approx(0.05)
    assert set(evaluation_seeds("validation", 50)).isdisjoint(evaluation_seeds("test", 50))


@pytest.mark.parametrize("condition", ["iql", "vdn", "vdn_curriculum"])
def test_training_checkpoint_and_deterministic_evaluation(tmp_path, condition):
    cfg = quick_config(condition)
    out = tmp_path / condition
    manifest = train(cfg, out)
    assert manifest["status"] == "completed" and manifest["completed_steps"] == 100
    assert manifest["updates"] > 0
    loaded, actor, state = actor_from_checkpoint(out / "final.pt")
    first, rows1 = evaluate(loaded, actor, 2, "test")
    second, rows2 = evaluate(loaded, actor, 2, "test")
    assert rows1 == rows2
    assert first["total_steps"] == 40
    assert state["step"] == 100
    _, _, initial_snapshot = actor_from_checkpoint(out / "policy_step_0.pt")
    _, _, final_snapshot = actor_from_checkpoint(out / "policy_step_100.pt")
    assert initial_snapshot["step"] == 0 and final_snapshot["step"] == 100
    assert not initial_snapshot["resumable"] and not final_snapshot["resumable"]
    if condition == "vdn_curriculum":
        with (out / "curriculum.csv").open() as f:
            changes = list(csv.DictReader(f))
        assert len(changes) == 1 and int(changes[0]["step"]) == 30
        assert int(changes[0]["replay_episodes_cleared"]) == 2
    with pytest.raises(FileExistsError):
        train(cfg, out)


def test_resume_matches_uninterrupted_cpu_training(tmp_path, monkeypatch):
    from warehouse_marl import training

    cfg = quick_config("vdn_curriculum")
    full = tmp_path / "full"
    partial = tmp_path / "partial"
    train(cfg, full)
    original = training.save_torch
    stopped = False

    def interrupt_once(path, state):
        nonlocal stopped
        original(path, state)
        if state["resumable"] and state["step"] < cfg.total_steps and not stopped:
            stopped = True
            raise KeyboardInterrupt

    monkeypatch.setattr(training, "save_torch", interrupt_once)
    result = train(cfg, partial)
    assert result["status"] == "interrupted"
    monkeypatch.setattr(training, "save_torch", original)
    result = train(cfg, partial, partial / "last.pt")
    assert result["status"] == "completed"
    _, _, a = actor_from_checkpoint(full / "final.pt")
    _, _, b = actor_from_checkpoint(partial / "final.pt")
    assert a["updates"] == b["updates"]
    for key in a["online"]:
        assert torch.equal(a["online"][key], b["online"][key])


def test_configuration_rejects_invalid_settings():
    with pytest.raises(ValueError):
        ExperimentConfig(batch_size=0).validate()
    with pytest.raises(ValueError):
        ExperimentConfig(condition="qmix").validate()
    with pytest.raises(ValueError):
        ExperimentConfig(seed=1000).validate()


def test_crash_tail_recovery_preserves_backup(tmp_path):
    from warehouse_marl.utils import append_csv, reconcile_logs

    path = tmp_path / "training.csv"
    append_csv(path, dict(step=20, loss=1.0))
    append_csv(path, dict(step=40, loss=0.5))
    recovered = reconcile_logs(tmp_path, 20)
    assert len(recovered) == 1 and recovered[0]["removed_tail_rows"] == 1
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["step"] for r in rows] == ["20"]
    with Path(recovered[0]["backup"]).open() as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_headless_gif_and_evaluation_files(tmp_path):
    from PIL import Image

    from warehouse_marl.evaluation import save_evaluation

    cfg = quick_config()
    gif = tmp_path / "episode.gif"
    summary, rows = evaluate(cfg, None, 1, "demo", gif)
    with Image.open(gif) as image:
        assert image.n_frames > 1
        assert image.width == 380
    save_evaluation(tmp_path, summary, rows)
    with pytest.raises(FileExistsError):
        save_evaluation(tmp_path, summary, rows)
