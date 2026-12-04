import numpy as np
import pytest
import torch

from warehouse_marl.config import ExperimentConfig
from warehouse_marl.learner import Learner, temporal_difference_loss
from warehouse_marl.networks import MultiAgentQ, build_inputs
from warehouse_marl.replay import Episode, EpisodeReplay, collate


def episode(length=3, reward=1.0, terminal=True):
    return Episode(
        np.ones((length + 1, 2, 3), np.float32),
        np.zeros((length, 2), np.int64),
        np.full(length, reward, np.float32),
        np.array([0] * (length - 1) + [int(terminal)], np.float32),
    )


@pytest.mark.parametrize("shared", [True, False])
def test_recurrent_batch_matches_incremental_inference(shared):
    torch.manual_seed(2)
    model = MultiAgentQ(3, 2, 5, 8, shared).eval()
    batch = collate([episode()])
    inputs = build_inputs(batch["observations"], batch["actions"], 5)
    with torch.no_grad():
        expected, _ = model(inputs)
        hidden = None
        actual = []
        for t in range(inputs.shape[1]):
            q, hidden = model(inputs[:, t : t + 1], hidden)
            actual.append(q)
    assert torch.allclose(torch.cat(actual, dim=1), expected, atol=1e-6)
    assert torch.count_nonzero(inputs[:, 0, :, 3:8]) == 0
    assert torch.all(inputs[:, 1:, :, 3] == 1)


@pytest.mark.parametrize("algorithm,expected", [("vdn", 2.0), ("iql", 1.25)])
def test_team_reward_targets_and_truncation_bootstrap(algorithm, expected):
    chosen = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    next_values = torch.tensor([[[4.0, 5.0]]], requires_grad=True)
    loss, _ = temporal_difference_loss(
        chosen, next_values, torch.ones(1, 1), torch.zeros(1, 1), torch.ones(1, 1), 0.5, algorithm
    )
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert chosen.grad is not None and next_values.grad is None


def test_true_termination_disables_bootstrap():
    loss, _ = temporal_difference_loss(
        torch.tensor([[[1.0, 2.0]]]),
        torch.tensor([[[400.0, 500.0]]]),
        torch.ones(1, 1),
        torch.ones(1, 1),
        torch.ones(1, 1),
        0.99,
        "vdn",
    )
    assert loss.item() == pytest.approx(1.5)


def test_padding_is_ignored_in_loss():
    chosen = torch.tensor([[[1.0, 2.0], [1000.0, 1000.0]]])
    target = torch.zeros_like(chosen)
    loss, _ = temporal_difference_loss(
        chosen, target, torch.ones(1, 2), torch.ones(1, 2), torch.tensor([[1.0, 0.0]]), 0.99, "vdn"
    )
    assert loss.item() == pytest.approx(1.5)
    batch = collate([episode(1), episode(3)])
    assert batch["mask"].sum().item() == 4
    assert batch["observations"].shape == (2, 4, 2, 3)


@pytest.mark.parametrize("algorithm", ["iql", "vdn"])
def test_learner_learns_nonzero_reward_and_target_sync(algorithm):
    torch.manual_seed(4)
    torch.set_num_threads(1)
    config = ExperimentConfig(
        condition=algorithm, hidden_dim=8, learning_rate=0.01, gamma=0, target_update_interval=2
    ).validate()
    learner = Learner(MultiAgentQ(3, 2, 5, 8), config, "cpu")
    batch = collate([episode(1)])
    before = learner.update(batch)["loss"]
    learner.update(batch)
    for a, b in zip(learner.online.parameters(), learner.target.parameters()):
        assert torch.equal(a, b)
    for _ in range(80):
        final = learner.update(batch)
    assert final["loss"] < before * 0.05
    assert all(p.grad is None for p in learner.target.parameters())


def test_replay_restore_and_clear():
    replay = EpisodeReplay(2)
    replay.add(episode(1))
    replay.add(episode(2))
    replay.add(episode(3))
    restored = EpisodeReplay(2)
    restored.load_state_dict(replay.state_dict())
    assert [len(e) for e in restored.episodes] == [2, 3]
    assert restored.sample(4, np.random.default_rng(7))["actions"].shape[0] == 4
    restored.clear()
    with pytest.raises(ValueError):
        restored.sample(1, np.random.default_rng(0))
