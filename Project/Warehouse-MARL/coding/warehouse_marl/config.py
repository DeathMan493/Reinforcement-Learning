"""Explicit, serializable experiment settings; no hidden algorithm-specific defaults."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CONDITIONS = ("iql", "vdn", "vdn_curriculum")


@dataclass
class EnvironmentConfig:
    env_id: str = "rware-tiny-2ag-v2"
    n_agents: int = 2
    episode_limit: int = 500
    sensor_range: int = 1
    standard_requests: int = 2
    easy_requests: int = 4
    normalised_coordinates: bool = True
    # Custom layouts are for diagnostics or explicitly declared alternative experiments.
    layout: str | None = None


@dataclass
class ExperimentConfig:
    condition: str = "vdn"
    seed: int = 0
    total_steps: int = 200_000
    device: str = "auto"
    hidden_dim: int = 64
    share_parameters: bool = True
    gamma: float = 0.99
    learning_rate: float = 0.0005
    batch_size: int = 8
    replay_capacity: int = 256
    warmup_episodes: int = 8
    updates_per_episode: int = 4
    target_update_interval: int = 200
    grad_clip: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_anneal_steps: int = 100_000
    curriculum_fraction: float = 0.3
    curriculum_switch_step: int | None = None
    eval_interval: int = 10_000
    validation_episodes: int = 5
    checkpoint_interval: int = 20_000
    log_interval_episodes: int = 10
    torch_threads: int = 1
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)

    @property
    def algorithm(self) -> str:
        return "iql" if self.condition == "iql" else "vdn"

    def validate(self):
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        for name in (
            "total_steps",
            "hidden_dim",
            "batch_size",
            "replay_capacity",
            "warmup_episodes",
            "updates_per_episode",
            "target_update_interval",
            "epsilon_anneal_steps",
            "eval_interval",
            "validation_episodes",
            "checkpoint_interval",
            "log_interval_episodes",
            "torch_threads",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.seed < 1000:
            raise ValueError("seed must be in [0, 999] for disjoint training seed namespaces")
        if not 0 <= self.gamma <= 1 or self.learning_rate <= 0 or self.grad_clip <= 0:
            raise ValueError("Invalid discount, learning rate, or gradient clipping")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Expected 0 <= epsilon_end <= epsilon_start <= 1")
        if self.warmup_episodes > self.replay_capacity:
            raise ValueError("Replay capacity must accommodate warmup_episodes")
        e = self.environment
        if min(e.n_agents, e.episode_limit, e.standard_requests, e.easy_requests) < 1:
            raise ValueError("Agent count, horizon, and request counts must be positive")
        if e.sensor_range < 0 or e.easy_requests < e.standard_requests:
            raise ValueError("Invalid sensor range or easy request count")
        if not 0 < self.curriculum_fraction < 1:
            raise ValueError("curriculum_fraction must be between zero and one")
        # Persist an absolute switch so resuming does not silently move the intervention.
        if self.curriculum_switch_step is None:
            self.curriculum_switch_step = max(1, int(self.total_steps * self.curriculum_fraction))
        if self.curriculum_switch_step < 1:
            raise ValueError("curriculum_switch_step must be positive")
        if self.condition == "vdn_curriculum" and self.curriculum_switch_step >= self.total_steps:
            raise ValueError("Curriculum must include a standard-task stage")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values["environment"] = EnvironmentConfig(**values.get("environment", {}))
        return cls(**values).validate()

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def epsilon_at(config: ExperimentConfig, step: int) -> float:
    fraction = min(max(step, 0) / config.epsilon_anneal_steps, 1.0)
    return config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start)


def curriculum_stage(config: ExperimentConfig, step: int) -> str:
    if config.condition == "vdn_curriculum" and step < config.curriculum_switch_step:
        return "easy"
    return "standard"


def stage_end(config: ExperimentConfig, step: int) -> int:
    if curriculum_stage(config, step) == "easy":
        return min(config.total_steps, config.curriculum_switch_step)
    return config.total_steps


@dataclass
class ExpandedConfig(ExperimentConfig):
    """Opt-in QMIX settings; historical configuration schemas remain unchanged."""

    mixer_dim: int = 32
    hypernet_dim: int = 64

    @property
    def algorithm(self):
        return "qmix" if self.condition == "qmix" else super().algorithm

    def validate(self):
        original = self.condition
        try:
            if original == "qmix":
                self.condition = "vdn"
            super().validate()
        finally:
            self.condition = original
        if self.mixer_dim < 1 or self.hypernet_dim < 1:
            raise ValueError("Mixer dimensions must be positive")
        return self


def config_from_dict(values):
    if values.get("condition") == "mappo":
        from .mappo_config import MAPPOConfig

        return MAPPOConfig.from_dict(values)
    cls = (
        ExpandedConfig
        if "mixer_dim" in values or values.get("condition") == "qmix"
        else ExperimentConfig
    )
    return cls.from_dict(values)
