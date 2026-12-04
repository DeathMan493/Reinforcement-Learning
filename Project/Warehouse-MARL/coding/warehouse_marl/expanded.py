"""Factorial layout/team/observability study with IQL, VDN, curriculum and QMIX.

Usage: python -m warehouse_marl.expanded {plan,run,status,analyze,transfer} --help
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from itertools import product
from pathlib import Path

from .config import ExpandedConfig, config_from_dict
from .environment import WarehouseEnv
from .evaluation import actor_from_checkpoint, evaluate, evaluation_seeds, save_evaluation
from .scenarios import TRANSFER_LAYOUT, available_layouts, layout_metadata
from .utils import load_checkpoint, provenance, utc_now, write_json

METHODS = ("iql", "vdn", "vdn_curriculum", "qmix", "mappo")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_jobs(spec):
    axes = [
        spec[key] for key in ("layouts", "robot_counts", "sensor_ranges", "conditions", "seeds")
    ]
    if any(not values or len(set(values)) != len(values) for values in axes):
        raise ValueError("Every study axis must be nonempty and contain no duplicates")
    layouts = available_layouts()
    if set(spec["layouts"]) - layouts.keys() or set(spec["robot_counts"]) - {2, 4}:
        raise ValueError("Unknown layout or unsupported robot count")
    if set(spec["conditions"]) - set(METHODS) or any(r < 0 for r in spec["sensor_ranges"]):
        raise ValueError("Unknown method or invalid observation range")
    if spec.get("study_kind") not in ("research", "integration_smoke"):
        raise ValueError("Declare research or integration_smoke study_kind")
    evaluation_seeds("test", spec["test_episodes"], spec["test_seed_offset"])
    overrides = spec.get("algorithm_overrides", {})
    if set(overrides) - set(METHODS) or any(
        set(v)
        & {"environment", "total_steps", "seed", "condition", "hidden_dim", "share_parameters"}
        for v in overrides.values()
    ):
        raise ValueError(
            "Algorithm overrides cannot change shared task, budget, seed or actor architecture"
        )
    jobs = []
    for layout, agents, sensor, condition, seed in product(*axes):
        values = deepcopy(spec["training"])
        values.update(deepcopy(spec.get("algorithm_overrides", {}).get(condition, {})))
        environment = values.pop("environment", {})
        environment.update(
            env_id=f"rware-tiny-{agents}ag-v2",
            n_agents=agents,
            sensor_range=sensor,
            layout=layouts[layout],
        )
        cls_values = (
            ExpandedConfig.from_dict(
                values | dict(condition="vdn", seed=seed, environment=environment)
            ).to_dict()
            if condition != "mappo"
            else values | dict(environment=environment)
        )
        config = config_from_dict(cls_values | dict(condition=condition, seed=seed))
        scenario = f"{layout}_agents{agents}_view{sensor}"
        key = f"{scenario}/{condition}/seed_{seed}"
        jobs.append(
            dict(
                key=key,
                scenario=scenario,
                layout=layout,
                agents=agents,
                sensor_range=sensor,
                condition=condition,
                seed=seed,
                config=config.to_dict(),
            )
        )
    return jobs


def preflight(jobs):
    metadata = {}
    for job in jobs:
        if job["scenario"] in metadata:
            continue
        config = config_from_dict(job["config"])
        with_env = WarehouseEnv(config.environment)
        try:
            observations = with_env.reset(123)
            state = with_env.global_state()
            assert observations.shape == (job["agents"], with_env.obs_dim)
            assert state.shape == (with_env.state_dim,)
            for _ in range(3):
                with_env.step([0] * job["agents"])
            metadata[job["scenario"]] = layout_metadata(config.environment.layout) | dict(
                observation_dim=with_env.obs_dim,
                state_dim=with_env.state_dim,
                agents=job["agents"],
                sensor_range=job["sensor_range"],
                actions=with_env.n_actions,
            )
        finally:
            with_env.close()
    return metadata


def plan(spec_path, output):
    output = Path(output)
    spec = read(spec_path)
    jobs = make_jobs(spec)
    source = provenance()["source_sha256"]
    if (output / "plan.json").exists():
        saved = read(output / "plan.json")
        if saved["specification"] != spec or saved["source_sha256"] != source:
            raise ValueError(
                "Existing study has different settings/source; choose a new output directory"
            )
        return saved
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refuse to initialize a nonempty study directory")
    metadata = preflight(jobs)
    saved = dict(
        registered_at=utc_now(),
        specification=spec,
        source_sha256=source,
        jobs=jobs,
        scenario_metadata=metadata,
        expected_runs=len(jobs),
        training_steps=sum(job["config"]["total_steps"] for job in jobs),
        evaluation_rule="Final fixed-budget policy; primary greedy actions; identical test seeds within each scenario; no test tuning. MAPPO stochastic evaluation is separately labelled.",
        interpretation="Retraining per scenario measures robustness across settings, not zero-shot generalization",
        qmix_information="Global state enters training mixer only; action policies receive local observations/history/identity",
        parameter_note="QMIX adds mixer parameters; larger observations and teams change network/input sizes. Runtime is hardware dependent.",
    )
    for job in jobs:
        write_json(output / "configs" / f"{job['key']}.json", job["config"])
    write_json(output / "plan.json", saved)
    write_json(output / "status.json", dict(status="planned", expected_runs=len(jobs)))
    print(
        f"Planned {len(jobs)} runs across {len(metadata)} scenarios; {saved['training_steps']:,} training steps",
        flush=True,
    )
    return saved


def process(arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        result = subprocess.run(
            [sys.executable, "-m", "warehouse_marl", *map(str, arguments)],
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Child job failed: {log}")


def train_job(output, job, resume):
    run = output / "jobs" / job["key"]
    arguments = ["train", "--output", run]
    if (run / "manifest.json").exists():
        manifest = read(run / "manifest.json")
        if read(run / "config.json") != job["config"]:
            raise ValueError(f"Stored run settings differ: {run}")
        if manifest["status"] == "completed":
            if manifest["completed_steps"] != job["config"]["total_steps"]:
                raise ValueError("Completed run has wrong budget")
            return
        if not resume or not (run / "last.pt").exists():
            raise RuntimeError(f"Incomplete run requires --resume and an existing last.pt: {run}")
        arguments += ["--resume", run / "last.pt"]
    else:
        arguments += ["--config", output / "configs" / f"{job['key']}.json"]
    process(arguments, output / "logs" / f"{job['key']}_train.log")
    if read(run / "manifest.json")["status"] != "completed":
        raise RuntimeError(f"Training interrupted: {run}")
    print(f"Trained {job['key']}", flush=True)


def evaluate_job(output, job, spec, random=False):
    directory = (
        output / "random_baselines" / job["scenario"]
        if random
        else output / "jobs" / job["key"] / "test_evaluation"
    )
    expected_seeds = evaluation_seeds("test", spec["test_episodes"], spec["test_seed_offset"])
    if (directory / "summary.json").exists():
        summary = read(directory / "summary.json")
        if (
            summary["seed_list"] != expected_seeds
            or summary["environment"] != job["config"]["environment"]
        ):
            raise ValueError("Stored evaluation does not match protocol")
        if not random and summary["training_steps"] != job["config"]["total_steps"]:
            raise ValueError("Stored evaluation has wrong training budget")
        if not random and (
            summary.get("training_seed") != job["seed"]
            or summary.get("policy") != job["condition"]
            or summary.get("checkpoint_sha256")
            != hashlib.sha256((output / "jobs" / job["key"] / "final.pt").read_bytes()).hexdigest()
        ):
            raise ValueError("Stored evaluation belongs to a different policy/checkpoint")
        return
    args = [
        "evaluate",
        "--output",
        directory,
        "--episodes",
        spec["test_episodes"],
        "--split",
        "test",
        "--seed-offset",
        spec["test_seed_offset"],
    ]
    args += (
        ["--random", "--config", output / "configs" / f"{job['key']}.json"]
        if random
        else ["--checkpoint", output / "jobs" / job["key"] / "final.pt"]
    )
    process(
        args,
        output / "logs" / (f"{job['scenario']}_random.log" if random else f"{job['key']}_test.log"),
    )
    print(f"Evaluated {'random ' + job['scenario'] if random else job['key']}", flush=True)


def parallel(function, arguments, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, *values) for values in arguments]
        for future in as_completed(futures):
            future.result()


def run_study(spec_path, output, workers=1, resume=False):
    if workers < 1:
        raise ValueError("workers must be positive")
    output = Path(output).resolve()
    saved = plan(spec_path, output)
    lock = output / "runner.lock"
    # Prevent two matrix runners from writing the same child runs concurrently.
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    try:
        write_json(output / "status.json", dict(status="training", started_at=utc_now()))
        parallel(train_job, [(output, job, resume) for job in saved["jobs"]], workers)
        write_json(output / "status.json", dict(status="evaluating", updated_at=utc_now()))
        parallel(
            evaluate_job, [(output, job, saved["specification"]) for job in saved["jobs"]], workers
        )
        first_per_scenario = {job["scenario"]: job for job in saved["jobs"]}
        parallel(
            evaluate_job,
            [(output, job, saved["specification"], True) for job in first_per_scenario.values()],
            workers,
        )
        analyze(output)
        write_json(
            output / "status.json",
            dict(status="completed", completed_at=utc_now(), runs=len(saved["jobs"])),
        )
    except BaseException as error:
        write_json(
            output / "status.json",
            dict(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=repr(error),
                updated_at=utc_now(),
            ),
        )
        raise
    finally:
        lock.unlink()


def status(output):
    output = Path(output)
    saved = read(output / "plan.json")
    counts = dict(planned=len(saved["jobs"]), trained=0, tested=0)
    for job in saved["jobs"]:
        directory = output / "jobs" / job["key"]
        if (directory / "manifest.json").exists():
            counts["trained"] += read(directory / "manifest.json")["status"] == "completed"
        counts["tested"] += (directory / "test_evaluation/summary.json").exists()
    return read(output / "status.json") | counts


def analyze(output):
    import torch

    output = Path(output)
    saved = read(output / "plan.json")
    if provenance()["source_sha256"] != saved["source_sha256"]:
        raise ValueError(
            "Source changed since registration; analysis must use the registered implementation"
        )
    rows, grouped = [], {}
    for job in saved["jobs"]:
        run = output / "jobs" / job["key"]
        manifest = read(run / "manifest.json")
        summary = read(run / "test_evaluation/summary.json")
        if manifest["status"] != "completed" or read(run / "config.json") != job["config"]:
            raise ValueError("Missing completed run or configuration mismatch")
        if manifest["provenance"]["source_sha256"] != saved["source_sha256"]:
            raise ValueError("Run used different source")
        checkpoint = load_checkpoint(run / "final.pt")
        if (
            checkpoint["config"] != job["config"]
            or checkpoint["step"] != job["config"]["total_steps"]
        ):
            raise ValueError("Checkpoint budget/configuration mismatch")
        if (
            checkpoint["updates"] != manifest["updates"]
            or summary.get("checkpoint_sha256")
            != hashlib.sha256((run / "final.pt").read_bytes()).hexdigest()
        ):
            raise ValueError("Checkpoint update count or evaluation checksum mismatch")
        if summary.get("training_seed") != job["seed"] or summary.get("policy") != job["condition"]:
            raise ValueError("Evaluation policy identity mismatch")
        for section in (
            ["online"]
            + (["mixer"] if job["condition"] == "qmix" else [])
            + (["critic"] if job["condition"] == "mappo" else [])
        ):
            if not all(torch.isfinite(value).all() for value in checkpoint[section].values()):
                raise ValueError("Nonfinite checkpoint")
        with (run / "training.csv").open(newline="", encoding="utf-8") as handle:
            training = list(csv.DictReader(handle))
        if sum(int(row["length"]) for row in training) != checkpoint["step"] or not all(
            float(row["team_return"]) == int(row["deliveries"]) for row in training
        ):
            raise ValueError("Training interaction/reward audit failed")
        expected = evaluation_seeds(
            "test",
            saved["specification"]["test_episodes"],
            saved["specification"]["test_seed_offset"],
        )
        with (run / "test_evaluation/episodes.csv").open(newline="", encoding="utf-8") as handle:
            episodes = list(csv.DictReader(handle))
        if summary["seed_list"] != expected or [int(row["seed"]) for row in episodes] != expected:
            raise ValueError("Unmatched test seeds")
        if summary["total_deliveries"] != sum(
            int(row["deliveries"]) for row in episodes
        ) or summary["total_steps"] != sum(int(row["steps"]) for row in episodes):
            raise ValueError("Test delivery-count audit failed")
        if summary["total_steps"] != len(expected) * job["config"]["environment"][
            "episode_limit"
        ] or not all(float(row["team_return"]) == int(row["deliveries"]) for row in episodes):
            raise ValueError("Test horizon/reward audit failed")
        if (
            summary["environment"] != job["config"]["environment"]
            or summary["training_steps"] != checkpoint["step"]
        ):
            raise ValueError("Test task/budget mismatch")
        throughput = summary["deliveries_per_1000_steps"]
        row = {
            key: job[key]
            for key in ("scenario", "layout", "agents", "sensor_range", "condition", "seed")
        }
        row.update(
            training_steps=checkpoint["step"],
            throughput=throughput,
            throughput_per_robot=throughput / job["agents"],
            zero_delivery_rate=summary["zero_delivery_episode_rate"],
            blocked_forward_rate=summary["blocked_forward_rate"],
            actor_parameters=sum(value.numel() for value in checkpoint["online"].values()),
            mixer_parameters=sum(value.numel() for value in checkpoint.get("mixer", {}).values()),
            critic_parameters=sum(value.numel() for value in checkpoint.get("critic", {}).values()),
        )
        rows.append(row)
        grouped.setdefault((job["scenario"], job["condition"]), []).append(row)
    aggregates = []
    for (scenario, condition), values in grouped.items():
        score = [v["throughput"] for v in values]
        random = read(output / "random_baselines" / scenario / "summary.json")
        if random["seed_list"] != expected or random["environment"] != next(
            job["config"]["environment"] for job in saved["jobs"] if job["scenario"] == scenario
        ):
            raise ValueError("Random baseline task/seed mismatch")
        aggregates.append(
            dict(
                scenario=scenario,
                condition=condition,
                n_training_seeds=len(values),
                mean=statistics.mean(score),
                sd=statistics.stdev(score) if len(score) > 1 else 0,
                mean_per_robot=statistics.mean(v["throughput_per_robot"] for v in values),
                zero_delivery_rate=statistics.mean(v["zero_delivery_rate"] for v in values),
                random_throughput=random["deliveries_per_1000_steps"],
            )
        )
    directory = output / "analysis"
    directory.mkdir(exist_ok=True)
    for name, data in [("per_seed", rows), ("per_scenario", aggregates)]:
        with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    write_json(
        directory / "results.json",
        dict(
            study_kind=saved["specification"]["study_kind"],
            runs=rows,
            aggregate=aggregates,
            audit_passed=True,
            uncertainty_unit="independent training seed, not test episode",
            warning="Integration smoke is software verification, not evidence of learned coordination"
            if saved["specification"]["study_kind"] == "integration_smoke"
            else "Compare matched scenarios; do not pool unlike tasks or claim cross-layout generalization from retraining",
        ),
    )
    lines = [
        "# Expanded study results",
        "",
        f"Study kind: **{saved['specification']['study_kind']}**.",
        "",
        "Each row is a separate matched task. SD is across training seeds; n=1 has no uncertainty estimate.",
        "",
        "| Scenario | Method | Seeds | Deliveries / 1,000 joint steps, mean ± SD | Per robot | Random |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['scenario']} | {row['condition']} | {row['n_training_seeds']} | {row['mean']:.3f} ± {row['sd']:.3f} | {row['mean_per_robot']:.3f} | {row['random_throughput']:.3f} |"
        )
    lines += [
        "",
        "Integration smoke scores do not demonstrate learning. Four robots have more joint-step interaction capacity than two; report both team and per-robot throughput. Blocked moves mix walls, shelves and robot interference and are not a collision/deadlock metric. Maps share size, shelf count and goals but differ in distances; topology is not the only changed geometric property.",
        "",
        "QMIX receives global state only in its training mixer and has additional training parameters. All actors remain decentralized. Retraining per map is scenario robustness; use the separate held-out transfer command for zero-shot evaluation.",
    ]
    (directory / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from .expanded_plots import plot_study

    plot_study(directory, saved["specification"], aggregates)
    return dict(audit_passed=True, runs=len(rows), matched_groups=len(aggregates))


def transfer(
    checkpoint, output, target="heldout", episodes=50, seed_offset=30000, policy_mode="greedy"
):
    import torch

    torch.set_num_threads(1)
    config, actor, state = actor_from_checkpoint(checkpoint)
    original = config.to_dict()
    from .warehouse_maps import WAREHOUSE_HELDOUT

    layout = (
        TRANSFER_LAYOUT
        if target == "heldout"
        else WAREHOUSE_HELDOUT
        if target == "warehouse_heldout"
        else available_layouts()[target]
    )
    if config.environment.layout == layout:
        raise ValueError("Transfer target must differ from the training map")
    config.environment.layout = layout
    env = WarehouseEnv(config.environment)
    try:
        if env.obs_dim != actor.obs_dim or env.n_agents != actor.n_agents:
            raise ValueError(
                "Zero-shot transfer requires compatible local observation and team dimensions"
            )
    finally:
        env.close()
    summary, records = evaluate(
        config, actor, episodes, "test", seed_offset=seed_offset, policy_mode=policy_mode
    )
    summary.update(
        evaluation_kind="zero_shot_cross_layout",
        target_layout=target,
        source_checkpoint=str(Path(checkpoint).resolve()),
        source_config=original,
        source_checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        training_steps=state["step"],
        limitation="One transferred policy is not a generalization guarantee; no target-map training or model selection performed",
    )
    save_evaluation(output, summary, records)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["plan", "run"]:
        child = sub.add_parser(command)
        child.add_argument("--spec", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        if command == "run":
            child.add_argument("--workers", type=int, default=1)
            child.add_argument("--resume", action="store_true")
    for command in ["status", "analyze"]:
        sub.add_parser(command).add_argument("--root", type=Path, required=True)
    child = sub.add_parser("transfer")
    child.add_argument("--checkpoint", type=Path, required=True)
    child.add_argument("--output", type=Path, required=True)
    child.add_argument(
        "--target-layout",
        choices=["heldout", "warehouse_heldout", *available_layouts()],
        default="heldout",
    )
    child.add_argument("--policy-mode", choices=["greedy", "stochastic"], default="greedy")
    child.add_argument("--episodes", type=int, default=50)
    child.add_argument("--seed-offset", type=int, default=30000)
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.spec, args.output)
    elif args.command == "run":
        run_study(args.spec, args.output, args.workers, args.resume)
    elif args.command == "transfer":
        print(
            json.dumps(
                transfer(
                    args.checkpoint,
                    args.output,
                    args.target_layout,
                    args.episodes,
                    args.seed_offset,
                    args.policy_mode,
                ),
                indent=2,
            )
        )
    else:
        print(
            json.dumps(
                status(args.root) if args.command == "status" else analyze(args.root), indent=2
            )
        )


if __name__ == "__main__":
    main()
