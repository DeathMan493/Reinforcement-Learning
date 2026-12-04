"""Greedy standard-task evaluation with separate seed namespaces and optional GIFs."""

import csv
import time
from pathlib import Path

import numpy as np

from .config import config_from_dict
from .environment import WarehouseEnv
from .networks import MultiAgentQ
from .rendering import render_frame
from .utils import load_checkpoint, write_json

SEED_BASES = {"validation": 1_000_000_000, "test": 2_000_000_000, "demo": 2_100_000_000}
SEED_ENDS = {"validation": 2_000_000_000, "test": 2_100_000_000, "demo": 2_200_000_000}


def evaluation_seeds(split, count, offset=0):
    if split not in SEED_BASES or count < 1 or offset < 0:
        raise ValueError("Evaluation requires a known split and a positive episode count")
    if SEED_BASES[split] + offset + count > SEED_ENDS[split]:
        raise ValueError("Evaluation seed range crosses into another split")
    return [SEED_BASES[split] + offset + i for i in range(count)]


def evaluate(
    config,
    actor=None,
    episodes=50,
    split="test",
    gif_path=None,
    frame_stride=2,
    fps=10,
    *,
    seed_offset=0,
    policy_mode="greedy",
):
    """A fresh environment and RNG ensure evaluation does not perturb training."""
    if frame_stride < 1 or fps < 1:
        raise ValueError("Frame stride and FPS must be positive")
    if policy_mode not in ("greedy", "stochastic") or (
        policy_mode == "stochastic" and (actor is None or config.algorithm != "mappo")
    ):
        raise ValueError("Stochastic policy evaluation requires a MAPPO actor")
    seeds = evaluation_seeds(split, episodes, seed_offset)
    env = WarehouseEnv(config.environment, stage="standard")
    rng = np.random.default_rng(SEED_BASES[split] + seed_offset)
    records, frames = [], []
    started = time.perf_counter()
    if actor is not None:
        actor.eval()
    try:
        for episode_index, seed in enumerate(seeds):
            obs = env.reset(seed)
            hidden = None
            previous = np.zeros((env.n_agents, env.n_actions), dtype=np.float32)
            total_reward, deliveries, forward_attempts, blocked = 0.0, 0, 0, 0
            if gif_path is not None and episode_index == 0:
                frames.append(render_frame(env, config.condition if actor else "random policy"))
            for step in range(config.environment.episode_limit):
                if actor is None:
                    actions = rng.integers(env.n_actions, size=env.n_agents)
                else:
                    if policy_mode == "stochastic":
                        actions, hidden = actor.act_stochastic(obs, previous, hidden, rng)
                    else:
                        actions, hidden = actor.act(obs, previous, hidden, 0.0, rng)
                transition = env.step(actions)
                previous = np.eye(env.n_actions, dtype=np.float32)[actions]
                obs = transition.observations
                total_reward += transition.reward
                deliveries += transition.deliveries
                forward_attempts += transition.forward_attempts
                blocked += transition.blocked_forward_moves
                if (
                    gif_path is not None
                    and episode_index == 0
                    and (
                        (step + 1) % frame_stride == 0
                        or transition.terminated
                        or transition.truncated
                    )
                ):
                    frames.append(render_frame(env, config.condition if actor else "random policy"))
                if transition.terminated or transition.truncated:
                    break
            records.append(
                dict(
                    seed=seed,
                    steps=env.elapsed_steps,
                    deliveries=deliveries,
                    team_return=total_reward,
                    forward_attempts=forward_attempts,
                    blocked_forward_moves=blocked,
                )
            )
    finally:
        env.close()
    if gif_path is not None:
        import imageio.v2 as imageio

        gif_path = Path(gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(gif_path, frames, duration=1000 / fps, loop=0)
    throughputs = np.array([1000 * r["deliveries"] / r["steps"] for r in records])
    total_steps = sum(r["steps"] for r in records)
    total_deliveries = sum(r["deliveries"] for r in records)
    forward = sum(r["forward_attempts"] for r in records)
    summary = dict(
        split=split,
        seed_offset=seed_offset,
        episodes=episodes,
        total_steps=total_steps,
        total_deliveries=total_deliveries,
        deliveries_per_1000_steps=1000 * total_deliveries / total_steps,
        episode_throughput_std=float(throughputs.std(ddof=1)) if episodes > 1 else 0.0,
        zero_delivery_episode_rate=sum(r["deliveries"] == 0 for r in records) / episodes,
        mean_team_return=float(np.mean([r["team_return"] for r in records])),
        blocked_forward_rate=sum(r["blocked_forward_moves"] for r in records) / forward
        if forward
        else 0.0,
        wall_seconds=time.perf_counter() - started,
        seed_list=seeds,
        policy="random" if actor is None else config.condition,
        policy_mode=policy_mode,
        environment=config.environment.__dict__,
    )
    return summary, records


def save_evaluation(output, summary, records):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        raise FileExistsError(
            f"Evaluation already exists: {output}; choose a fresh output directory"
        )
    write_json(output / "summary.json", summary)
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def actor_from_checkpoint(path):
    state = load_checkpoint(path)
    config = config_from_dict(state["config"])
    if config.algorithm == "mappo":
        from .mappo import MAPPOPolicy

        actor = MAPPOPolicy(**state["network_spec"])
    else:
        actor = MultiAgentQ(**state["network_spec"])
    actor.load_state_dict(state["online"])
    actor.eval().requires_grad_(False)
    return config, actor, state
