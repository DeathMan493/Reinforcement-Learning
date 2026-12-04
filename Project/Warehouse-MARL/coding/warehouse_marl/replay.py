"""Complete-episode replay preserves recurrent histories and masks padded transitions."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Episode:
    observations: np.ndarray  # [T+1, N, O]
    actions: np.ndarray  # [T, N]
    rewards: np.ndarray  # [T], one team reward per joint step
    terminated: np.ndarray  # [T]; time limits are NOT true terminations
    states: np.ndarray | None = None  # Optional training-only global states [T+1,S]

    def __post_init__(self):
        length = len(self.actions)
        if length < 1 or len(self.observations) != length + 1:
            raise ValueError("Episodes need T actions and T+1 observations")
        if self.rewards.shape != (length,) or self.terminated.shape != (length,):
            raise ValueError("One reward and termination flag per joint transition required")
        if self.actions.ndim != 2 or self.observations.ndim != 3:
            raise ValueError("Invalid episode tensor dimensions")
        if self.actions.shape[1] != self.observations.shape[1]:
            raise ValueError("Agent dimensions disagree")
        if not np.isfinite(self.observations).all() or not np.isfinite(self.rewards).all():
            raise ValueError("Non-finite observations or rewards")
        if np.any(self.terminated[:-1]):
            raise ValueError("Episode contains steps after a true termination")
        if self.states is not None and (
            self.states.ndim != 2
            or len(self.states) != length + 1
            or not np.isfinite(self.states).all()
        ):
            raise ValueError("Global states must be finite T+1 state vectors")

    def __len__(self):
        return len(self.actions)


def collate(episodes, device="cpu"):
    batch = len(episodes)
    length = max(map(len, episodes))
    n_agents, obs_dim = episodes[0].observations.shape[1:]
    observations = np.zeros((batch, length + 1, n_agents, obs_dim), dtype=np.float32)
    actions = np.zeros((batch, length, n_agents), dtype=np.int64)
    rewards = np.zeros((batch, length), dtype=np.float32)
    terminated = np.ones((batch, length), dtype=np.float32)
    mask = np.zeros((batch, length), dtype=np.float32)
    for i, episode in enumerate(episodes):
        t = len(episode)
        observations[i, : t + 1] = episode.observations
        actions[i, :t] = episode.actions
        rewards[i, :t] = episode.rewards
        terminated[i, :t] = episode.terminated
        mask[i, :t] = 1
    result = {
        k: torch.as_tensor(v, device=device)
        for k, v in dict(
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminated=terminated,
            mask=mask,
        ).items()
    }
    state_episodes = [getattr(episode, "states", None) for episode in episodes]
    if any(state is not None for state in state_episodes):
        if any(state is None for state in state_episodes):
            raise ValueError("Cannot mix episodes with and without global states")
        states = np.zeros((batch, length + 1, state_episodes[0].shape[-1]), dtype=np.float32)
        for i, state in enumerate(state_episodes):
            states[i, : len(state)] = state
        result["states"] = torch.as_tensor(states, device=device)
    return result


class EpisodeReplay:
    def __init__(self, capacity):
        self.episodes = deque(maxlen=capacity)

    def __len__(self):
        return len(self.episodes)

    def add(self, episode):
        self.episodes.append(episode)

    def clear(self):
        self.episodes.clear()

    def sample(self, batch_size, rng, device="cpu"):
        if not self.episodes:
            raise ValueError("Cannot sample empty replay")
        # With replacement, deliberately: batch size may exceed warmup episodes.
        indices = rng.integers(len(self.episodes), size=batch_size)
        return collate([self.episodes[int(i)] for i in indices], device)

    def state_dict(self):
        return list(self.episodes)

    def load_state_dict(self, episodes):
        self.episodes.clear()
        self.episodes.extend(episodes)
