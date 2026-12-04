"""Episode-based training, exact curriculum boundaries, logging, and resumable snapshots."""

import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

from .config import ExperimentConfig, curriculum_stage, epsilon_at, stage_end
from .environment import WarehouseEnv
from .evaluation import evaluate
from .learner import Learner
from .networks import MultiAgentQ
from .replay import Episode, EpisodeReplay
from .utils import (
    append_csv,
    load_checkpoint,
    provenance,
    reconcile_logs,
    resolve_device,
    save_torch,
    seed_everything,
    utc_now,
    write_json,
)

EPISODE_COLUMNS = (
    "step",
    "episode",
    "episode_seed",
    "stage",
    "length",
    "deliveries",
    "deliveries_per_1000_steps",
    "team_return",
    "epsilon",
    "loss",
    "mean_abs_td_error",
    "grad_norm",
    "updates",
    "replay_episodes",
    "forward_attempts",
    "blocked_forward_moves",
    "wall_seconds",
    "environment_steps_per_second",
)


def train(config: ExperimentConfig, output, resume=None):
    if config.algorithm == "mappo":
        from .mappo import train as train_mappo

        return train_mappo(config, output, resume)
    config.validate()
    output = Path(output)
    state = load_checkpoint(resume) if resume else None
    if state is not None:
        saved_config = type(config).from_dict(state["config"])
        if config.to_dict() != saved_config.to_dict():
            raise ValueError("Resume must use the checkpoint's exact configuration")
        if not state.get("resumable", False):
            raise ValueError("Use last.pt, not a lightweight policy checkpoint, to resume")
        if output.resolve() != Path(resume).resolve().parent:
            raise ValueError("Resume in the original run directory to preserve metrics/provenance")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed, config.torch_threads)
    device = resolve_device(config.device)
    rng = np.random.default_rng(config.seed)
    replay_rng = np.random.default_rng(config.seed + 100_000)
    current_steps = int(state["step"]) if state else 0
    episode_index = int(state["episode"]) if state else 0
    current_stage = state["stage"] if state else curriculum_stage(config, 0)
    previous_wall = float(state.get("wall_seconds", 0)) if state else 0.0
    env = WarehouseEnv(config.environment, current_stage)
    network_spec = dict(
        obs_dim=env.obs_dim,
        n_agents=env.n_agents,
        n_actions=env.n_actions,
        hidden_dim=config.hidden_dim,
        share_parameters=config.share_parameters,
    )
    use_states = config.algorithm == "qmix"
    learner = Learner(
        MultiAgentQ(**network_spec), config, device, state_dim=env.state_dim if use_states else None
    )
    replay = EpisodeReplay(config.replay_capacity)
    if state:
        if network_spec != state["network_spec"]:
            raise ValueError("Checkpoint and installed environment dimensions differ")
        learner.online.load_state_dict(state["online"])
        learner.target.load_state_dict(state["target"])
        learner.optimizer.load_state_dict(state["optimizer"])
        learner.updates = state["updates"]
        if use_states:
            if state["state_dim"] != env.state_dim:
                raise ValueError("Checkpoint global-state dimension mismatch")
            learner.mixer.load_state_dict(state["mixer"])
            learner.target_mixer.load_state_dict(state["target_mixer"])
        replay.load_state_dict(state["replay"])
        rng.bit_generator.state = state["action_rng"]
        replay_rng.bit_generator.state = state["replay_rng"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if device.startswith("cuda") and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    actor = learner.actor()
    metadata = dict(
        status="running",
        condition=config.condition,
        seed=config.seed,
        started_at=utc_now(),
        learner_device=device,
        actor_device="cpu",
        provenance=provenance(),
        resumed_from=str(resume) if resume else None,
        scientific_status="Implementation/pilot; not a frozen final experiment",
    )
    if state:
        metadata["recovered_log_tails"] = reconcile_logs(output, current_steps)
        # Preserve the original start time and provenance in a separate immutable record.
        write_json(output / f"resume_{current_steps}.json", metadata)
    else:
        write_json(output / "config.json", config.to_dict())
        write_json(output / "provenance.json", metadata)
    write_json(output / "manifest.json", metadata)
    started = time.perf_counter()
    last_eval = int(state.get("last_eval", -1)) if state else -1
    last_save = current_steps
    loss_info = dict(loss=None, mean_abs_td_error=None, grad_norm=None, updates=learner.updates)
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("Stop requested; finishing the current episode/update before saving.", flush=True)

    old_sigint = signal.signal(signal.SIGINT, request_stop)

    def wall():
        return previous_wall + time.perf_counter() - started

    def checkpoint(resumable=True):
        result = dict(
            format_version=1,
            resumable=resumable,
            config=config.to_dict(),
            network_spec=network_spec,
            online=learner.online.state_dict(),
            step=current_steps,
            episode=episode_index,
            stage=current_stage,
            updates=learner.updates,
            wall_seconds=wall(),
            last_eval=last_eval,
        )
        if resumable:
            result.update(
                target=learner.target.state_dict(),
                optimizer=learner.optimizer.state_dict(),
                replay=replay.state_dict(),
                action_rng=rng.bit_generator.state,
                replay_rng=replay_rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                python_rng=random.getstate(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            )
        if use_states:
            result.update(state_dim=env.state_dim, mixer=learner.mixer.state_dict())
            if resumable:
                result["target_mixer"] = learner.target_mixer.state_dict()
        return result

    def validation():
        nonlocal last_eval
        summary, _ = evaluate(config, actor, config.validation_episodes, "validation")
        row = {k: v for k, v in summary.items() if not isinstance(v, (list, dict))}
        append_csv(output / "validation.csv", {"step": current_steps, **row})
        last_eval = current_steps
        # Retain the policy behind each validation point for trajectory inspection.
        # Final study scoring still uses the fixed-budget final.pt checkpoint.
        save_torch(output / f"policy_step_{current_steps}.pt", checkpoint(resumable=False))
        print(
            f"  validation step={current_steps} deliveries/1k={summary['deliveries_per_1000_steps']:.3f}",
            flush=True,
        )

    try:
        if last_eval < 0:
            validation()
        while current_steps < config.total_steps and not stop_requested:
            desired_stage = curriculum_stage(config, current_steps)
            if desired_stage != current_stage:
                env.close()
                env = WarehouseEnv(config.environment, desired_stage)
                current_stage = desired_stage
                removed = len(replay)
                replay.clear()
                append_csv(
                    output / "curriculum.csv",
                    dict(step=current_steps, stage=current_stage, replay_episodes_cleared=removed),
                )
                print(
                    f"  curriculum -> {current_stage} at step {current_steps}; replay cleared",
                    flush=True,
                )
            if episode_index >= 1_000_000:
                raise RuntimeError("Training seed namespace exhausted")
            episode_seed = config.seed * 1_000_000 + episode_index
            observations = [env.reset(episode_seed)]
            states = [env.global_state()] if use_states else None
            previous = actor.initial_previous_actions()
            hidden = None
            actions_list, rewards, terminated = [], [], []
            deliveries, forwards, blocked = 0, 0, 0
            # End/reset exactly at the intervention boundary; no episode straddles tasks.
            limit = min(
                config.environment.episode_limit, stage_end(config, current_steps) - current_steps
            )
            for t in range(limit):
                epsilon = epsilon_at(config, current_steps + t)
                actions, hidden = actor.act(observations[-1], previous, hidden, epsilon, rng)
                transition = env.step(actions)
                actions_list.append(actions)
                rewards.append(transition.reward)
                terminated.append(transition.terminated)
                observations.append(transition.observations)
                if use_states:
                    states.append(env.global_state())
                previous = np.eye(env.n_actions, dtype=np.float32)[actions]
                deliveries += transition.deliveries
                forwards += transition.forward_attempts
                blocked += transition.blocked_forward_moves
                if transition.terminated or transition.truncated:
                    break
            episode = Episode(
                np.asarray(observations, dtype=np.float32),
                np.asarray(actions_list, dtype=np.int64),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(terminated, dtype=np.float32),
                states=np.asarray(states, dtype=np.float32) if use_states else None,
            )
            replay.add(episode)
            current_steps += len(episode)
            episode_index += 1
            if len(replay) >= config.warmup_episodes:
                update_metrics = [
                    learner.update(replay.sample(config.batch_size, replay_rng, device))
                    for _ in range(config.updates_per_episode)
                ]
                loss_info = {
                    key: float(np.mean([item[key] for item in update_metrics]))
                    for key in ("loss", "mean_abs_td_error", "grad_norm")
                }
                loss_info["updates"] = learner.updates
                actor.load_state_dict(learner.online.state_dict())
            else:
                # Do not carry stale loss values across a curriculum replay reset.
                loss_info = dict(
                    loss=None, mean_abs_td_error=None, grad_norm=None, updates=learner.updates
                )
            row = dict(
                step=current_steps,
                episode=episode_index,
                episode_seed=episode_seed,
                stage=current_stage,
                length=len(episode),
                deliveries=deliveries,
                deliveries_per_1000_steps=1000 * deliveries / len(episode),
                team_return=float(sum(rewards)),
                epsilon=epsilon,
                **loss_info,
                replay_episodes=len(replay),
                forward_attempts=forwards,
                blocked_forward_moves=blocked,
                wall_seconds=wall(),
                environment_steps_per_second=current_steps / max(wall(), 1e-9),
            )
            append_csv(output / "training.csv", {key: row[key] for key in EPISODE_COLUMNS})
            if (
                episode_index % config.log_interval_episodes == 0
                or current_steps == config.total_steps
            ):
                print(
                    f"{config.condition} seed={config.seed} step={current_steps}/{config.total_steps} "
                    f"stage={current_stage} deliveries={deliveries} loss={loss_info['loss']} "
                    f"steps/s={row['environment_steps_per_second']:.0f}",
                    flush=True,
                )
            if current_steps // config.eval_interval > max(last_eval, 0) // config.eval_interval:
                validation()
            if current_steps - last_save >= config.checkpoint_interval:
                save_torch(output / "last.pt", checkpoint())
                last_save = current_steps
        if stop_requested and current_steps < config.total_steps:
            raise KeyboardInterrupt
        if last_eval != current_steps:
            validation()
        save_torch(output / "last.pt", checkpoint())
        save_torch(output / "final.pt", checkpoint(resumable=False))
        metadata.update(
            status="completed",
            completed_steps=current_steps,
            episodes=episode_index,
            updates=learner.updates,
            wall_seconds=wall(),
            finished_at=utc_now(),
        )
    except KeyboardInterrupt:
        # SIGINT is deferred until a complete episode and its updates have committed.
        save_torch(output / "last.pt", checkpoint())
        metadata.update(
            status="interrupted",
            completed_steps=current_steps,
            episodes=episode_index,
            updates=learner.updates,
            wall_seconds=wall(),
            finished_at=utc_now(),
        )
        print(
            f"Interrupted; saved episode-boundary checkpoint at {current_steps} steps", flush=True
        )
    except Exception as error:
        metadata.update(
            status="failed", error=repr(error), completed_steps=current_steps, finished_at=utc_now()
        )
        raise
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        env.close()
        write_json(output / "manifest.json", metadata)
    return metadata
