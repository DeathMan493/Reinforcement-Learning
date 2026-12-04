import csv

import numpy as np
import pytest

from warehouse_marl.config import ExperimentConfig
from warehouse_marl.diagnostics import diagnose


class WaitPolicy:
    def act(self, obs, previous, hidden, epsilon, rng):
        # The policy receives local observations, not the simulator or logging state.
        assert obs.shape == (2, 71)
        return np.zeros(2, dtype=np.int64), None


def test_diagnostics_counts_waiting_without_calling_it_collision(tmp_path):
    config = ExperimentConfig().validate()
    config.environment.episode_limit = 8
    result = diagnose(config, WaitPolicy(), tmp_path, episodes=2)
    assert result["steps"] == 16
    assert result["deliveries"] == 0
    assert result["blocked_forward_rate"] == 0
    for agent in result["agents"]:
        assert agent["action_counts"]["NOOP"] == 16
        assert agent["max_same_position_steps"] == 8
        assert agent["dominant_action_fraction"] == 1
        assert agent["pickups"] == 0
    with (tmp_path / "first_episode_trace.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 16


def test_diagnostics_rejects_test_split_and_existing_output(tmp_path):
    config = ExperimentConfig().validate()
    config.environment.episode_limit = 2
    with pytest.raises(ValueError, match="final test"):
        diagnose(config, None, tmp_path, split="test")
    diagnose(config, None, tmp_path)
    with pytest.raises(FileExistsError):
        diagnose(config, None, tmp_path)
