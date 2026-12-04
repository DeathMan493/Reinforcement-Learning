import warnings
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import rware  # noqa: F401 -- registers the Gymnasium environments
from rware.warehouse import Action, RewardType

from .config import EnvironmentConfig


@dataclass
class Transition:
    observations: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    deliveries: int
    forward_attempts: int
    blocked_forward_moves: int


class DeliveryQueue(list):
    """Preserve list semantics while recording upstream request-replacement events.

    RWARE replaces exactly one queue entry per delivery. Observing the replacement
    avoids missing a same-step delivery of a shelf newly requested at another goal.
    """

    def __init__(self, items):
        super().__init__(items)
        self.delivered_ids = []

    def __setitem__(self, index, value):
        self.delivered_ids.append(self[index].id)
        super().__setitem__(index, value)


class WarehouseEnv:
    def __init__(self, config: EnvironmentConfig, stage: str = "standard"):
        if stage not in ("easy", "standard"):
            raise ValueError(f"Unknown stage: {stage}")
        self.config = config
        self.stage = stage
        requests = config.easy_requests if stage == "easy" else config.standard_requests
        kwargs = dict(
            sensor_range=config.sensor_range,
            request_queue_size=requests,
            max_steps=None,
            max_inactivity_steps=None,
            reward_type=RewardType.GLOBAL,
            normalised_coordinates=config.normalised_coordinates,
        )
        if config.layout is not None:
            kwargs["layout"] = config.layout
        # RWARE has a multi-agent reward vector, unlike Gym's scalar checker contract.
        with warnings.catch_warnings():
            # Upstream deliberately builds float32 spaces from float64 bounds.
            warnings.filterwarnings(
                "ignore",
                message=".*precision lowered by casting to float32.*",
                category=UserWarning,
                module="gymnasium.spaces.box",
            )
            self.env = gym.make(config.env_id, disable_env_checker=True, **kwargs)
        self.raw = self.env.unwrapped
        self.n_agents = self.raw.n_agents
        self.n_actions = int(self.raw.action_space.spaces[0].n)
        self.obs_dim = int(np.prod(self.raw.observation_space.spaces[0].shape))
        if self.n_agents != config.n_agents:
            self.close()
            raise ValueError("env_id robot count does not match environment.n_agents")
        shelf_count = int(np.count_nonzero(self.raw.highways == 0))
        if requests >= shelf_count:
            self.close()
            raise ValueError("Request count must be less than shelf count (replacement needed)")
        self.elapsed_steps = 0
        self.episode_deliveries = 0
        self.finished = True

    def reset(self, seed: int) -> np.ndarray:
        observations, _ = self.env.reset(seed=int(seed))
        self.raw.request_queue = DeliveryQueue(self.raw.request_queue)
        self.elapsed_steps = 0
        self.episode_deliveries = 0
        self.finished = False
        return self._stack(observations)

    def _stack(self, observations):
        return np.stack(observations).astype(np.float32).reshape(self.n_agents, self.obs_dim)

    def step(self, actions) -> Transition:
        if self.finished:
            raise RuntimeError("Reset the environment before stepping a finished episode")
        actions = np.asarray(actions, dtype=np.int64)
        if (
            actions.shape != (self.n_agents,)
            or np.any(actions < 0)
            or np.any(actions >= self.n_actions)
        ):
            raise ValueError("One valid discrete action per robot is required")
        self.raw.request_queue.delivered_ids.clear()
        positions = [(agent.x, agent.y) for agent in self.raw.agents]
        observations, rewards, terminated, upstream_truncated, _ = self.env.step(actions.tolist())
        # Queue replacement events are counted independently of the reward copies.
        delivered_ids = self.raw.request_queue.delivered_ids
        delivered = len(delivered_ids)
        goal_shelves = {int(self.raw.grid[1, y, x]) for x, y in self.raw.goals}
        if not set(delivered_ids).issubset(goal_shelves):
            raise RuntimeError("A delivery replacement did not originate at a goal")
        reward_vector = np.asarray(rewards, dtype=np.float32)
        if not np.allclose(reward_vector, delivered):
            raise RuntimeError("Delivery events and upstream GLOBAL reward disagree")
        forward = actions == Action.FORWARD.value
        blocked = sum(
            bool(forward[i]) and old == (a.x, a.y)
            for i, (old, a) in enumerate(zip(positions, self.raw.agents))
        )
        self.elapsed_steps += 1
        self.episode_deliveries += delivered
        truncated = bool(upstream_truncated or self.elapsed_steps >= self.config.episode_limit)
        self.finished = bool(terminated or truncated)
        return Transition(
            self._stack(observations),
            float(reward_vector[0]),
            bool(terminated),
            truncated,
            int(delivered),
            int(forward.sum()),
            blocked,
        )

    def close(self):
        self.env.close()

    @property
    def state_dim(self):
        return 5 * int(np.prod(self.raw.grid_size)) + 7 * self.n_agents

    def global_state(self):
        """Training-only QMIX state: spatial occupancy, requests, goals, and robot details.

        Each robot contributes normalized x/y, four orientation indicators and load flag.
        The execution actor never receives this vector. Static roads/goals encode the map.
        """
        if self.finished and self.elapsed_steps == 0:
            raise RuntimeError("Reset before requesting global state")
        height, width = self.raw.grid_size
        requests = np.zeros((height, width), dtype=np.float32)
        goals = np.zeros_like(requests)
        for shelf in self.raw.request_queue:
            requests[shelf.y, shelf.x] = 1
        for x, y in self.raw.goals:
            goals[y, x] = 1
        planes = np.stack(
            (self.raw.grid[0] > 0, self.raw.grid[1] > 0, requests, goals, self.raw.highways)
        ).astype(np.float32)
        robots = []
        for agent in self.raw.agents:
            robots.extend([agent.x / max(width - 1, 1), agent.y / max(height - 1, 1)])
            robots.extend(float(agent.dir.value == d) for d in range(4))
            robots.append(float(agent.carrying_shelf is not None))
        return np.concatenate((planes.ravel(), np.asarray(robots, dtype=np.float32)))
