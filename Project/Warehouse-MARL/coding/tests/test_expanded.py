import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from warehouse_marl.config import EnvironmentConfig, ExpandedConfig, config_from_dict
from warehouse_marl.environment import WarehouseEnv
from warehouse_marl.evaluation import actor_from_checkpoint, evaluate
from warehouse_marl.expanded import make_jobs, transfer
from warehouse_marl.learner import Learner
from warehouse_marl.mixers import QMixer
from warehouse_marl.networks import MultiAgentQ
from warehouse_marl.replay import Episode, collate
from warehouse_marl.scenarios import LAYOUTS, TRANSFER_LAYOUT, layout_metadata
from warehouse_marl.training import train
from warehouse_marl.utils import load_checkpoint


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("agents", [2, 4])
@pytest.mark.parametrize("sensor", [1, 2])
def test_scenario_reset_state_and_time_limit(name, agents, sensor):
    cfg = EnvironmentConfig(
        env_id=f"rware-tiny-{agents}ag-v2",
        n_agents=agents,
        sensor_range=sensor,
        layout=LAYOUTS[name],
        episode_limit=2,
    )
    env = WarehouseEnv(cfg)
    try:
        with pytest.raises(RuntimeError):
            env.global_state()
        obs = env.reset(80)
        first = env.global_state()
        assert obs.shape == (agents, env.obs_dim)
        assert first.shape == (5 * 7 * 9 + 7 * agents,)
        assert first.dtype == np.float32 and np.isfinite(first).all()
        assert first.min() >= 0 and first.max() <= 1
        assert np.array_equal(obs, env.reset(80))
        assert np.array_equal(first, env.global_state())
        env.step([0] * agents)
        last = env.step([0] * agents)
        assert last.truncated and not last.terminated
        assert env.global_state().shape == first.shape
    finally:
        env.close()


def test_layout_controls_and_bottleneck_connectivity():
    for layout in [*LAYOUTS.values(), TRANSFER_LAYOUT]:
        meta = layout_metadata(layout)
        assert (meta["height"], meta["width"], meta["shelves"], meta["goals"]) == (7, 9, 12, 2)
    assert TRANSFER_LAYOUT not in LAYOUTS.values()
    rows = LAYOUTS["bottleneck"].splitlines()
    rows[3] = "xxxxxxxxx"
    with pytest.raises(ValueError, match="connected"):
        layout_metadata("\n".join(rows))


def test_factorial_job_count_and_independent_axes():
    spec = json.loads(Path("configs/expanded_study.json").read_text())
    jobs = make_jobs(spec)
    assert len(jobs) == 144 and len({job["key"] for job in jobs}) == 144
    assert len({job["scenario"] for job in jobs}) == 12
    for job in jobs:
        config = ExpandedConfig.from_dict(job["config"])
        assert config.environment.n_agents == job["agents"]
        assert config.environment.sensor_range == job["sensor_range"]
        assert config.total_steps == 100000
        assert config.environment.layout == LAYOUTS[job["layout"]]
    bad = deepcopy(spec)
    bad["seeds"] = [60, 60]
    with pytest.raises(ValueError):
        make_jobs(bad)


@pytest.mark.parametrize("agents", [2, 4])
def test_qmix_monotonicity_and_decentralized_greedy_consistency(agents):
    torch.manual_seed(18)
    mixer = QMixer(agents, 11, 8, 16)
    q = torch.randn(2, 3, agents, requires_grad=True)
    state = torch.randn(2, 3, 11)
    total = mixer(q, state)
    assert total.shape == (2, 3)
    gradient = torch.autograd.grad(total.sum(), q)[0]
    assert torch.all(gradient >= -1e-7)
    # Enumerate the joint action space and compare with local greedy choices.
    options = torch.randn(agents, 3)
    joint = torch.tensor(list(product(range(3), repeat=agents)))
    chosen = options[torch.arange(agents), joint]
    repeated_state = state[0, 0].expand(len(joint), -1)
    mixed = mixer(chosen, repeated_state)
    greedy = mixer(options.max(-1).values[None], state[0, 0][None])
    assert greedy.item() == pytest.approx(mixed.max().item(), abs=1e-5)


def test_state_replay_alignment_and_padding():
    first = Episode(
        np.zeros((4, 2, 3), np.float32),
        np.zeros((3, 2), np.int64),
        np.ones(3, np.float32),
        np.zeros(3, np.float32),
        np.arange(20, dtype=np.float32).reshape(4, 5),
    )
    short = Episode(
        first.observations[:2],
        first.actions[:1],
        first.rewards[:1],
        first.terminated[:1],
        first.states[:2],
    )
    batch = collate([first, short])
    assert batch["states"].shape == (2, 4, 5)
    assert torch.equal(batch["states"][0], torch.from_numpy(first.states))
    assert torch.all(batch["states"][1, 2:] == 0)
    assert batch["mask"][1].tolist() == [1, 0, 0]
    without = Episode(short.observations, short.actions, short.rewards, short.terminated)
    with pytest.raises(ValueError, match="mix episodes"):
        collate([first, without])


def qmix_config():
    cfg = ExpandedConfig(
        condition="qmix",
        total_steps=100,
        device="cpu",
        hidden_dim=8,
        mixer_dim=8,
        hypernet_dim=8,
        batch_size=2,
        warmup_episodes=1,
        updates_per_episode=1,
        target_update_interval=2,
        eval_interval=50,
        validation_episodes=1,
        checkpoint_interval=40,
        epsilon_anneal_steps=80,
    )
    cfg.environment = EnvironmentConfig(
        n_agents=4,
        env_id="rware-tiny-4ag-v2",
        sensor_range=2,
        layout=LAYOUTS["bottleneck"],
        episode_limit=20,
    )
    return cfg.validate()


def test_qmix_optimizer_and_target_include_mixer():
    torch.manual_seed(5)
    cfg = qmix_config()
    learner = Learner(MultiAgentQ(3, 4, 5, 8), cfg, "cpu", state_dim=11)
    episodes = [
        Episode(
            np.ones((4, 4, 3), np.float32),
            np.zeros((3, 4), np.int64),
            np.ones(3, np.float32),
            np.zeros(3, np.float32),
            np.ones((4, 11), np.float32),
        )
    ]
    before = deepcopy(learner.mixer.state_dict())
    metrics = learner.update(collate(episodes))
    assert np.isfinite(metrics["loss"])
    assert any(not torch.equal(before[k], v) for k, v in learner.mixer.state_dict().items())
    learner.update(collate(episodes))
    for key, value in learner.mixer.state_dict().items():
        assert torch.equal(value, learner.target_mixer.state_dict()[key])
    with pytest.raises(ValueError, match="global states"):
        batch = collate(episodes)
        del batch["states"]
        learner.update(batch)


def test_qmix_checkpoint_resume_and_execution_without_global_state(tmp_path, monkeypatch):
    from warehouse_marl import training

    cfg = qmix_config()
    full, partial = tmp_path / "full", tmp_path / "partial"
    train(cfg, full)
    save = training.save_torch
    stopped = False

    def interrupt(path, state):
        nonlocal stopped
        save(path, state)
        if state["resumable"] and state["step"] < cfg.total_steps and not stopped:
            stopped = True
            raise KeyboardInterrupt

    monkeypatch.setattr(training, "save_torch", interrupt)
    assert train(cfg, partial)["status"] == "interrupted"
    monkeypatch.setattr(training, "save_torch", save)
    assert train(cfg, partial, partial / "last.pt")["status"] == "completed"
    a, b = load_checkpoint(full / "last.pt"), load_checkpoint(partial / "last.pt")
    assert a["updates"] == b["updates"]
    for section in ["online", "target", "mixer", "target_mixer"]:
        for key, value in a[section].items():
            assert torch.equal(value, b[section][key])
    loaded, actor, _ = actor_from_checkpoint(full / "final.pt")
    assert loaded.algorithm == "qmix" and config_from_dict(a["config"]).mixer_dim == 8

    def forbidden(self):
        raise AssertionError("Global state leaked into evaluation")

    monkeypatch.setattr(WarehouseEnv, "global_state", forbidden)
    _, first = evaluate(loaded, actor, 2, "test", seed_offset=20000)
    _, second = evaluate(loaded, actor, 2, "test", seed_offset=20000)
    assert first == second
    target = transfer(full / "final.pt", tmp_path / "transfer", episodes=2)
    assert target["evaluation_kind"] == "zero_shot_cross_layout"
    assert target["source_config"]["environment"]["layout"] != target["environment"]["layout"]


def test_random_evaluation_cli_accepts_expanded_configuration(tmp_path):
    from warehouse_marl.cli import main
    from warehouse_marl.utils import write_json

    cfg = qmix_config()
    config_path = tmp_path / "config.json"
    write_json(config_path, cfg.to_dict())
    main(
        [
            "evaluate",
            "--random",
            "--config",
            str(config_path),
            "--episodes",
            "2",
            "--seed-offset",
            "20000",
            "--output",
            str(tmp_path / "random"),
        ]
    )
    result = json.loads((tmp_path / "random/summary.json").read_text())
    assert result["total_steps"] == 40 and result["policy"] == "random"
    assert result["environment"]["n_agents"] == 4


def test_qmix_runtime_doctor_exercises_mixer(tmp_path):
    from warehouse_marl.experiments import doctor

    result = doctor(qmix_config(), tmp_path / "doctor.json", steps=3)
    assert result["finite_update"]
    assert result["mixer_parameters"] > 0
    assert result["timings"]["recurrent_actor"]["steps"] == 3
