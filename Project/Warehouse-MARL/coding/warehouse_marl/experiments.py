"""Sequential, restartable experiment matrix. Test episodes never tune the learner."""

import json
import time
from copy import deepcopy
from pathlib import Path

from .config import CONDITIONS
from .evaluation import actor_from_checkpoint, evaluate, save_evaluation
from .training import train
from .utils import utc_now, write_json


def run_suite(config, output, seeds=(0, 1, 2), test_episodes=50, skip_completed=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    suite_spec = dict(
        config=config.to_dict(),
        seeds=list(seeds),
        test_episodes=test_episodes,
        conditions=list(CONDITIONS),
    )
    suite_path = output / "suite.json"
    if suite_path.exists():
        if not skip_completed:
            raise FileExistsError(f"Suite exists: {output}; use --skip-completed to continue it")
        if json.loads(suite_path.read_text(encoding="utf-8")) != suite_spec:
            raise ValueError("Existing suite specification differs from the requested experiment")
    else:
        write_json(suite_path, suite_spec)
    write_json(output / "suite_status.json", {"status": "running", "updated_at": utc_now()})
    results = []
    for condition in CONDITIONS:
        for seed in seeds:
            run_config = deepcopy(config)
            run_config.condition, run_config.seed = condition, seed
            run_config.validate()
            run_path = output / condition / f"seed_{seed}"
            manifest_path = run_path / "manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                stored = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
                if stored != run_config.to_dict():
                    raise ValueError(f"Run settings differ: {run_path}")
                if manifest["status"] != "completed":
                    if not skip_completed or not (run_path / "last.pt").exists():
                        raise RuntimeError(f"Incomplete run {run_path}; resume its last.pt first")
                    manifest = train(run_config, run_path, run_path / "last.pt")
            else:
                manifest = train(run_config, run_path)
            if manifest["status"] != "completed":
                write_json(
                    output / "suite_status.json", {"status": "interrupted", "run": str(run_path)}
                )
                return results
            test_path = run_path / "test_evaluation"
            if not (test_path / "summary.json").exists():
                cfg, actor, checkpoint = actor_from_checkpoint(run_path / "final.pt")
                summary, records = evaluate(cfg, actor, test_episodes, "test")
                summary.update(
                    training_seed=seed,
                    training_steps=checkpoint["step"],
                    checkpoint="final.pt",
                    run=str(run_path),
                )
                save_evaluation(test_path, summary, records)
            results.append(str(run_path))
            print(
                f"Finished {condition} seed={seed}; {len(results)}/{len(CONDITIONS) * len(seeds)}",
                flush=True,
            )
    baseline_path = output / "random_baseline"
    if not (baseline_path / "summary.json").exists():
        summary, records = evaluate(config, None, test_episodes, "test")
        save_evaluation(baseline_path, summary, records)
    write_json(
        output / "suite_status.json", dict(status="completed", runs=results, updated_at=utc_now())
    )
    return results


def doctor(config, output, steps=500):
    """Check actual simulator/inference/learning throughput before budgeting long runs."""
    if config.algorithm == "mappo":
        from .mappo import doctor as mappo_doctor

        return mappo_doctor(config, output, steps)
    import numpy as np
    import torch

    from .environment import WarehouseEnv
    from .learner import Learner
    from .networks import MultiAgentQ
    from .replay import Episode, collate
    from .utils import provenance, resolve_device, seed_everything

    if steps < 2:
        raise ValueError("Doctor needs at least two steps")
    seed_everything(config.seed, config.torch_threads)
    device = resolve_device(config.device)
    env = WarehouseEnv(config.environment)
    network = MultiAgentQ(
        env.obs_dim, env.n_agents, env.n_actions, config.hidden_dim, config.share_parameters
    )
    actor = network.eval()
    rng = np.random.default_rng(0)
    timings = {}
    for mode in ("random", "recurrent_actor"):
        obs = env.reset(12345)
        observations, actions_list, rewards, terminated = [obs], [], [], []
        states = [env.global_state()] if config.algorithm == "qmix" else None
        previous, hidden = actor.initial_previous_actions(), None
        started = time.perf_counter()
        for _ in range(min(steps, config.environment.episode_limit)):
            if mode == "random":
                actions = rng.integers(env.n_actions, size=env.n_agents)
            else:
                actions, hidden = actor.act(obs, previous, hidden, 0.5, rng)
            transition = env.step(actions)
            previous = np.eye(env.n_actions, dtype=np.float32)[actions]
            obs = transition.observations
            observations.append(obs)
            if states is not None:
                states.append(env.global_state())
            actions_list.append(actions)
            rewards.append(transition.reward)
            terminated.append(transition.terminated)
        duration = time.perf_counter() - started
        timings[mode] = dict(
            steps=len(actions_list), seconds=duration, steps_per_second=len(actions_list) / duration
        )
    episode = Episode(
        np.asarray(observations),
        np.asarray(actions_list),
        np.asarray(rewards, np.float32),
        np.asarray(terminated, np.float32),
        states=np.asarray(states, np.float32) if states is not None else None,
    )
    learner = Learner(
        network, config, device, state_dim=env.state_dim if config.algorithm == "qmix" else None
    )
    batch = collate([episode] * config.batch_size, device)
    learner.update(batch)  # warm up kernels
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(5):
        metrics = learner.update(batch)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    seconds_per_update = (time.perf_counter() - started) / 5
    # Approximation excludes evaluation, checkpoints, and thermal throttling.
    estimate = config.total_steps / timings["recurrent_actor"]["steps_per_second"]
    estimate += (
        config.total_steps
        / config.environment.episode_limit
        * config.updates_per_episode
        * seconds_per_update
    )
    result = dict(
        provenance=provenance(),
        device=device,
        environment=env.config.__dict__,
        observation_dim=env.obs_dim,
        n_actions=env.n_actions,
        parameters=sum(p.numel() for p in network.parameters()),
        mixer_parameters=sum(p.numel() for p in learner.mixer.parameters())
        if learner.mixer is not None
        else 0,
        timings=timings,
        batch_size=config.batch_size,
        seconds_per_update=seconds_per_update,
        estimated_training_minutes_per_run=estimate / 60,
        estimated_training_hours_nine_runs=9 * estimate / 3600,
        estimate_excludes="evaluation, checkpoint I/O, and thermal throttling",
        finite_update=all(np.isfinite(metrics[k]) for k in ("loss", "grad_norm")),
    )
    env.close()
    write_json(output, result)
    return result
