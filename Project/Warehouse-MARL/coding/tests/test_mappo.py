import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from warehouse_marl.config import EnvironmentConfig, config_from_dict
from warehouse_marl.environment import WarehouseEnv
from warehouse_marl.evaluation import actor_from_checkpoint, evaluate
from warehouse_marl.expanded import make_jobs, preflight, transfer
from warehouse_marl.mappo import CentralCritic, generalized_advantage, ppo_objective
from warehouse_marl.mappo_config import MAPPOConfig
from warehouse_marl.scenarios import LAYOUTS, available_layouts, layout_metadata
from warehouse_marl.training import train
from warehouse_marl.utils import load_checkpoint
from warehouse_marl.warehouse_maps import WAREHOUSE_HELDOUT, WAREHOUSE_LAYOUTS, warehouse_layout


@pytest.mark.parametrize(
    "name,height,width,shelves",
    [
        ("warehouse_small", 14, 16, 84),
        ("warehouse_medium", 20, 16, 140),
        ("warehouse_large", 20, 22, 200),
    ],
)
def test_warehouse_geometry_and_loading_access(name, height, width, shelves):
    meta = layout_metadata(WAREHOUSE_LAYOUTS[name])
    assert (meta["height"], meta["width"], meta["shelves"], meta["goals"]) == (
        height,
        width,
        shelves,
        2,
    )
    assert meta["connected_roads"]


def test_warehouse_generator_matches_native_rware_aisles():
    import gymnasium as gym

    native = gym.make(
        "rware-tiny-4ag-v2",
        disable_env_checker=True,
        shelf_columns=5,
        shelf_rows=3,
        column_height=3,
    )
    try:
        layout = warehouse_layout(5, 3, 3)
        roads = np.array([[char != "x" for char in row] for row in layout.splitlines()])
        assert np.array_equal(roads, native.unwrapped.highways)
        assert [
            (x, y)
            for y, row in enumerate(layout.splitlines())
            for x, c in enumerate(row)
            if c == "g"
        ] == native.unwrapped.goals
    finally:
        native.close()
    assert len(LAYOUTS) == 3 and len(available_layouts()) == 6
    assert WAREHOUSE_HELDOUT not in available_layouts().values()


def test_warehouse_factorial_configs_and_preflight():
    spec = json.loads(Path("configs/warehouse_study.json").read_text())
    jobs = make_jobs(spec)
    assert len(jobs) == 108
    assert len({job["key"] for job in jobs}) == 108
    assert all(job["config"]["total_steps"] == 500000 for job in jobs)
    metadata = preflight(jobs)
    assert len(metadata) == 12
    assert all(row["state_dim"] > 1000 for row in metadata.values())
    assert (
        config_from_dict(next(j["config"] for j in jobs if j["condition"] == "mappo")).algorithm
        == "mappo"
    )
    bad = deepcopy(spec)
    bad["algorithm_overrides"]["mappo"]["total_steps"] = 10
    with pytest.raises(ValueError, match="budget"):
        make_jobs(bad)


def test_gae_bootstraps_time_limits_but_not_terminals():
    rewards = np.array([1, 2], np.float32)
    values = np.array([[3], [4], [10]], np.float32)
    adv, returns = generalized_advantage(rewards, values, [0, 1], 0.9, 1)
    assert returns[:, 0] == pytest.approx([2.8, 2])
    assert adv[:, 0] == pytest.approx([-0.2, -2])
    _, truncated_returns = generalized_advantage(rewards, values, [0, 0], 0.9, 1)
    assert truncated_returns[:, 0] == pytest.approx([10.9, 11])
    with pytest.raises(ValueError):
        generalized_advantage(rewards, values, [1, 0], 0.9, 1)


def test_clipped_ppo_objective_and_padding():
    cfg = MAPPOConfig(entropy_coefficient=0)
    logs = torch.log(torch.tensor([[[0.9], [0.1]]]))
    old = torch.log(torch.full_like(logs, 0.5))
    advantages = torch.tensor([[[1.0], [-1.0]]])
    values = torch.full_like(logs, 2)
    old_values = torch.zeros_like(logs)
    returns = torch.ones_like(logs)
    actor, critic, metrics = ppo_objective(
        logs,
        old,
        advantages,
        values,
        old_values,
        returns,
        torch.zeros_like(logs),
        torch.ones(1, 2),
        cfg,
    )
    assert actor.item() == pytest.approx(-0.2, abs=1e-6)
    assert critic.item() == pytest.approx(0.25)
    assert metrics["clip_fraction"].item() == 1
    actor2, _, _ = ppo_objective(
        logs,
        old,
        advantages,
        values,
        old_values,
        returns,
        torch.zeros_like(logs),
        torch.tensor([[1.0, 0.0]]),
        cfg,
    )
    assert actor2.item() == pytest.approx(-1.2)


def quick_config():
    cfg = MAPPOConfig(
        seed=7,
        total_steps=120,
        device="cpu",
        hidden_dim=8,
        critic_hidden_dim=8,
        rollout_episodes=2,
        ppo_epochs=2,
        minibatch_episodes=1,
        eval_interval=40,
        validation_episodes=1,
        checkpoint_interval=40,
    )
    cfg.environment = EnvironmentConfig(
        env_id="rware-tiny-4ag-v2",
        n_agents=4,
        sensor_range=2,
        standard_requests=4,
        easy_requests=8,
        episode_limit=20,
        layout=WAREHOUSE_LAYOUTS["warehouse_small"],
    )
    return cfg.validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("ppo_epochs", 0),
        ("ppo_clip", 0),
        ("gae_lambda", 1.1),
        ("learning_rate", float("nan")),
        ("minibatch_episodes", 1.5),
    ],
)
def test_mappo_config_rejects_invalid_values(field, value):
    cfg = quick_config()
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_mappo_exact_resume_and_decentralized_evaluation(tmp_path, monkeypatch):
    from warehouse_marl import mappo

    cfg = quick_config()
    full, partial = tmp_path / "full", tmp_path / "partial"
    assert train(cfg, full)["status"] == "completed"
    save = mappo.save_torch
    stopped = False

    def interrupt(path, state):
        nonlocal stopped
        save(path, state)
        if state["resumable"] and state["step"] < cfg.total_steps and not stopped:
            stopped = True
            raise KeyboardInterrupt

    monkeypatch.setattr(mappo, "save_torch", interrupt)
    assert train(cfg, partial)["status"] == "interrupted"
    monkeypatch.setattr(mappo, "save_torch", save)
    assert train(cfg, partial, partial / "last.pt")["status"] == "completed"
    a, b = load_checkpoint(full / "last.pt"), load_checkpoint(partial / "last.pt")
    assert a["updates"] == b["updates"] > 0
    for section in ["online", "critic"]:
        for key, value in a[section].items():
            assert torch.equal(value, b[section][key])
    assert "replay" not in a
    loaded, actor, _ = actor_from_checkpoint(full / "final.pt")
    assert loaded.algorithm == "mappo"

    def forbidden(*args, **kwargs):
        raise AssertionError("Privileged state or critic leaked into evaluation")

    monkeypatch.setattr(WarehouseEnv, "global_state", forbidden)
    monkeypatch.setattr(CentralCritic, "forward", forbidden)
    rng_before = torch.get_rng_state().clone()
    for mode in ["greedy", "stochastic"]:
        one, records = evaluate(loaded, actor, 2, "test", seed_offset=40000, policy_mode=mode)
        _, again = evaluate(loaded, actor, 2, "test", seed_offset=40000, policy_mode=mode)
        assert records == again and one["policy_mode"] == mode
    assert torch.equal(torch.get_rng_state(), rng_before)
    summary = transfer(
        full / "final.pt",
        tmp_path / "transfer",
        target="warehouse_heldout",
        episodes=2,
        seed_offset=60000,
        policy_mode="stochastic",
    )
    assert summary["source_config"]["environment"]["layout"] != summary["environment"]["layout"]
    with pytest.raises(FileExistsError):
        train(cfg, full)


def test_mappo_runtime_doctor(tmp_path):
    from warehouse_marl.experiments import doctor

    result = doctor(quick_config(), tmp_path / "doctor.json", steps=3)
    assert result["algorithm"] == "mappo" and result["finite_update"]
    assert result["critic_parameters"] > 0 and result["minibatch_updates"] == 2


def test_sigint_defers_to_full_rollout_and_preserves_exact_resume(tmp_path, monkeypatch):
    import signal

    from warehouse_marl.mappo import MAPPOPolicy

    cfg = quick_config()
    full, partial = tmp_path / "full", tmp_path / "partial"
    train(cfg, full)
    original = MAPPOPolicy.sample_actions
    calls = 0

    def request_stop(self, *args):
        nonlocal calls
        result = original(self, *args)
        calls += 1
        if calls == 7:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return result

    monkeypatch.setattr(MAPPOPolicy, "sample_actions", request_stop)
    result = train(cfg, partial)
    assert result["status"] == "interrupted" and result["completed_steps"] == 40
    monkeypatch.setattr(MAPPOPolicy, "sample_actions", original)
    train(cfg, partial, partial / "last.pt")
    a, b = load_checkpoint(full / "final.pt"), load_checkpoint(partial / "final.pt")
    for section in ["online", "critic"]:
        for key, value in a[section].items():
            assert torch.equal(value, b[section][key])
