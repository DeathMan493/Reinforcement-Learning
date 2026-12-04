"""Observe policy failures without giving privileged simulator state to the policy.

This is validation/debugging, not a final test-score comparison. Turning and
loading can legitimately leave a robot in the same cell: position stagnation
alone must not be described as a deadlock or a robot collision.
"""

import csv
from pathlib import Path

import numpy as np
from rware.warehouse import Action

from .environment import WarehouseEnv
from .evaluation import evaluation_seeds
from .utils import write_json


def diagnose(config, actor, output, episodes=3, split="validation", epsilon=0.0):
    if split not in ("validation", "demo"):
        raise ValueError("Policy debugging must not consume final test episodes")
    if not 0 <= epsilon <= 1:
        raise ValueError("Diagnostic epsilon must be in [0, 1]")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Diagnostic output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    seeds = evaluation_seeds(split, episodes)
    rng = np.random.default_rng(1_800_000_000)
    env = WarehouseEnv(config.environment, "standard")
    counts = np.zeros((env.n_agents, env.n_actions), dtype=np.int64)
    loaded_steps = np.zeros(env.n_agents, dtype=np.int64)
    pickups = np.zeros(env.n_agents, dtype=np.int64)
    requested_pickups = np.zeros(env.n_agents, dtype=np.int64)
    unloads = np.zeros(env.n_agents, dtype=np.int64)
    stayed = np.zeros(env.n_agents, dtype=np.int64)
    max_stationary = np.zeros(env.n_agents, dtype=np.int64)
    total_steps = deliveries = forwards = blocked = 0
    episode_records, trace = [], []
    try:
        for episode_index, seed in enumerate(seeds):
            obs = env.reset(seed)
            previous = np.zeros((env.n_agents, env.n_actions), dtype=np.float32)
            hidden = None
            positions_seen = [set() for _ in range(env.n_agents)]
            streaks = np.zeros(env.n_agents, dtype=np.int64)
            episode_deliveries = 0
            while not env.finished:
                old_positions = [(a.x, a.y) for a in env.raw.agents]
                old_loads = [a.carrying_shelf for a in env.raw.agents]
                requested_before = {s.id for s in env.raw.request_queue}
                for i, position in enumerate(old_positions):
                    positions_seen[i].add(position)
                if actor is None:
                    actions = rng.integers(env.n_actions, size=env.n_agents)
                else:
                    actions, hidden = actor.act(obs, previous, hidden, epsilon, rng)
                transition = env.step(actions)
                previous = np.eye(env.n_actions, dtype=np.float32)[actions]
                obs = transition.observations
                total_steps += 1
                deliveries += transition.deliveries
                episode_deliveries += transition.deliveries
                forwards += transition.forward_attempts
                blocked += transition.blocked_forward_moves
                for i, agent in enumerate(env.raw.agents):
                    action = int(actions[i])
                    counts[i, action] += 1
                    position = (agent.x, agent.y)
                    positions_seen[i].add(position)
                    unchanged = position == old_positions[i]
                    stayed[i] += int(unchanged)
                    streaks[i] = streaks[i] + 1 if unchanged else 0
                    max_stationary[i] = max(max_stationary[i], streaks[i])
                    carrying = agent.carrying_shelf
                    loaded_steps[i] += int(carrying is not None)
                    is_pickup = old_loads[i] is None and carrying is not None
                    pickups[i] += int(is_pickup)
                    requested_pickups[i] += int(is_pickup and carrying.id in requested_before)
                    unloads[i] += int(old_loads[i] is not None and carrying is None)
                    if episode_index == 0:
                        trace.append(
                            dict(
                                step=env.elapsed_steps,
                                agent=i,
                                action=Action(action).name,
                                x=agent.x,
                                y=agent.y,
                                direction=agent.dir.name,
                                carrying_shelf=carrying.id if carrying else None,
                                deliveries_this_joint_step=transition.deliveries,
                            )
                        )
            episode_records.append(
                dict(
                    seed=seed,
                    steps=env.elapsed_steps,
                    deliveries=episode_deliveries,
                    distinct_cells_by_agent=[len(p) for p in positions_seen],
                )
            )
    finally:
        env.close()
    agents = []
    for i in range(env.n_agents):
        frequencies = counts[i] / max(counts[i].sum(), 1)
        nonzero = frequencies[frequencies > 0]
        agents.append(
            dict(
                agent=i,
                action_counts={a.name: int(counts[i, a.value]) for a in Action},
                dominant_action=Action(int(counts[i].argmax())).name,
                dominant_action_fraction=float(frequencies.max()),
                action_entropy_nats=float(-(nonzero * np.log(nonzero)).sum()),
                loaded_step_fraction=float(loaded_steps[i] / total_steps),
                pickups=int(pickups[i]),
                requested_pickups=int(requested_pickups[i]),
                unloads=int(unloads[i]),
                stationary_position_fraction=float(stayed[i] / total_steps),
                max_same_position_steps=int(max_stationary[i]),
            )
        )
    result = dict(
        policy=config.condition if actor is not None else "random",
        split=split,
        epsilon=epsilon if actor is not None else 1.0,
        seed_list=seeds,
        steps=total_steps,
        deliveries=deliveries,
        deliveries_per_1000_steps=1000 * deliveries / total_steps,
        blocked_forward_rate=blocked / forwards if forwards else 0.0,
        agents=agents,
        episodes=episode_records,
        environment=config.environment.__dict__,
        interpretation="Position stagnation includes legitimate turning/loading; not a pure deadlock metric.",
    )
    write_json(output / "diagnosis.json", result)
    with (output / "first_episode_trace.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    return result
