import numpy as np
import pytest

from warehouse_marl.config import EnvironmentConfig
from warehouse_marl.environment import WarehouseEnv


def test_seed_reproduction_and_time_limit():
    env = WarehouseEnv(EnvironmentConfig(episode_limit=2))
    try:
        first = env.reset(19)
        assert first.shape == (2, 71)
        assert np.array_equal(first, env.reset(19))
        one = env.step([0, 0])
        two = env.step([0, 0])
        assert not one.terminated and not one.truncated
        assert two.truncated and not two.terminated
        with pytest.raises(RuntimeError):
            env.step([0, 0])
    finally:
        env.close()


def arrange_goal_shelves(env, shelves):
    raw = env.raw
    raw.agents[0].x, raw.agents[0].y = 0, 0
    raw.agents[1].x, raw.agents[1].y = 9, 0
    for shelf, (x, y) in zip(shelves, raw.goals):
        shelf.x, shelf.y = x, y
    raw._recalc_grid()


def test_delivery_events_do_not_double_count_global_reward():
    env = WarehouseEnv(EnvironmentConfig())
    try:
        env.reset(5)
        shelf = env.raw.request_queue[0]
        arrange_goal_shelves(env, [shelf])
        transition = env.step([0, 0])
        assert transition.deliveries == 1
        assert transition.reward == 1  # NOT 2, despite two robots receiving reward=1
        assert env.step([0, 0]).deliveries == 0
    finally:
        env.close()


def test_newly_requested_shelf_can_be_delivered_at_second_goal_same_step():
    env = WarehouseEnv(EnvironmentConfig(standard_requests=1))
    try:
        env.reset(5)
        first = env.raw.request_queue[0]
        second = next(s for s in env.raw.shelfs if s is not first)
        arrange_goal_shelves(env, [first, second])

        class RequestsSecond:
            def choice(self, candidates):
                return (
                    second
                    if second in candidates
                    else next(s for s in candidates if s is not first)
                )

        env.raw._np_random = RequestsSecond()
        transition = env.step([0, 0])
        assert transition.deliveries == 2
        assert transition.reward == 2
    finally:
        env.close()


def test_curriculum_observation_dimensions_stay_identical():
    config = EnvironmentConfig()
    easy = WarehouseEnv(config, "easy")
    standard = WarehouseEnv(config, "standard")
    try:
        assert len(easy.reset(7)) == len(standard.reset(7))
        assert easy.obs_dim == standard.obs_dim
        assert len(easy.raw.request_queue) == 4
        assert len(standard.raw.request_queue) == 2
    finally:
        easy.close()
        standard.close()
