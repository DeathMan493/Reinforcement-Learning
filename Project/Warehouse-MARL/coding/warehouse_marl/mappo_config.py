"""Explicit opt-in recurrent MAPPO settings; historical schemas are preserved."""

import math
from dataclasses import dataclass

from .config import ExpandedConfig


@dataclass
class MAPPOConfig(ExpandedConfig):
    condition: str = "mappo"
    learning_rate: float = 0.0003
    critic_learning_rate: float = 0.0005
    critic_hidden_dim: int = 128
    rollout_episodes: int = 4
    ppo_epochs: int = 5
    minibatch_episodes: int = 2
    ppo_clip: float = 0.2
    value_clip: float = 0.2
    gae_lambda: float = 0.95
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5

    @property
    def algorithm(self):
        return "mappo"

    def validate(self):
        original = self.condition
        if original != "mappo":
            raise ValueError("MAPPOConfig requires condition=mappo")
        try:
            self.condition = "vdn"
            super().validate()
        finally:
            self.condition = original
        if not self.share_parameters:
            raise ValueError("This MAPPO implementation uses shared recurrent actors")
        for name in ["critic_hidden_dim", "rollout_episodes", "ppo_epochs", "minibatch_episodes"]:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ["learning_rate", "critic_learning_rate", "value_coefficient", "max_grad_norm"]:
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"Invalid {name}")
        if not 0 < self.ppo_clip < 1 or not 0 < self.value_clip < 1:
            raise ValueError("PPO clipping bounds must be in (0,1)")
        if not 0 <= self.gae_lambda <= 1 or not 0 <= self.entropy_coefficient < float("inf"):
            raise ValueError("Invalid GAE lambda or entropy coefficient")
        return self
