"""Compare new algorithms with retained small-task baselines on fresh common tests."""

import argparse
import csv
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch
from finalize_experiment_results import check_evaluation, rows
from run_expanded_study import compact_completed

from warehouse_marl.config import config_from_dict
from warehouse_marl.expanded import read
from warehouse_marl.utils import load_checkpoint, provenance, utc_now, write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/final_results_20261123/algorithm_bridge"
METHODS = ["iql", "vdn", "vdn_curriculum", "qmix", "mappo"]


def register():
    if ROOT.exists():
        raise FileExistsError("Bridge already registered")
    base = read(CODING / "runs/study_small_frozen_20261015/suite.json")["config"]
    jobs = []
    for method in METHODS:
        for seed in range(10, 16):
            key = f"{method}/seed_{seed}"
            values = deepcopy(base) | dict(condition=method, seed=seed)
            if method == "mappo":
                values.update(learning_rate=0.0003, critic_learning_rate=0.0005)
            config = config_from_dict(values)
            if method in {"qmix", "mappo"}:
                run = ROOT / "jobs" / key
                write_json(ROOT / "configs" / f"{key}.json", config.to_dict())
                retained = False
            else:
                origin = (
                    "study_small_frozen_20261015"
                    if seed < 13
                    else "completion_20261015/replication"
                )
                run = CODING / "runs" / origin / key
                assert read(run / "config.json") == config.to_dict()
                retained = True
            jobs.append(
                dict(
                    key=key,
                    method=method,
                    seed=seed,
                    run=str(run),
                    retained_policy=retained,
                    config=config.to_dict(),
                )
            )
    write_json(
        ROOT / "plan.json",
        dict(
            registered_at=utc_now(),
            jobs=jobs,
            training_budget_per_policy=100000,
            new_training_runs=12,
            retained_baselines=18,
            test_episodes=50,
            test_seed_offset=150000,
            primary="Final fixed-budget policies, greedy actions, six training seeds per method",
            secondary="All MAPPO policies also evaluated stochastically on the same episodes; no best-mode selection",
            source_sha256=provenance()["source_sha256"],
            note="Retained baselines come from two historical three-seed cohorts. Current evaluator, fresh common test seeds, no retraining of those policies. They are not new training runs. Small map remains a distinct task from warehouse maps.",
        ),
    )
    write_json(ROOT / "status.json", dict(status="planned"))
    print("Registered small-task bridge: 12 new policies and 18 retained policies", flush=True)


def child(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        subprocess.run(
            [sys.executable, "-m", "warehouse_marl", *map(str, command)],
            cwd=CODING,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def train_job(job):
    if job["retained_policy"]:
        return
    run = Path(job["run"])
    command = ["train", "--output", run]
    if (run / "manifest.json").exists():
        assert read(run / "config.json") == job["config"]
        if read(run / "manifest.json")["status"] == "completed":
            compact_completed(run)
            return
        command += ["--resume", run / "last.pt"]
    else:
        command += ["--config", ROOT / "configs" / f"{job['key']}.json"]
    child(command, ROOT / "logs" / f"{job['key']}_train.log")
    assert read(run / "manifest.json")["status"] == "completed"
    compact_completed(run)
    print(f"Bridge trained {job['key']}", flush=True)


def eval_job(task):
    job, mode = task
    output = ROOT / "evaluations" / job["key"] / mode
    checkpoint = Path(job["run"]) / "final.pt"
    if not (output / "summary.json").exists():
        child(
            [
                "evaluate",
                "--checkpoint",
                checkpoint,
                "--output",
                output,
                "--episodes",
                "50",
                "--seed-offset",
                "150000",
                "--policy-mode",
                mode,
            ],
            ROOT / "logs" / f"{job['key']}_{mode}.log",
        )
    check_evaluation(output, checkpoint)
    print(f"Bridge tested {job['key']} {mode}", flush=True)


def run(workers):
    plan = read(ROOT / "plan.json")
    assert plan["source_sha256"] == provenance()["source_sha256"]
    try:
        write_json(ROOT / "status.json", dict(status="training", updated_at=utc_now()))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(train_job, plan["jobs"]))
        write_json(ROOT / "status.json", dict(status="evaluating", updated_at=utc_now()))
        tasks = [
            (job, mode)
            for job in plan["jobs"]
            for mode in (["greedy", "stochastic"] if job["method"] == "mappo" else ["greedy"])
        ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(eval_job, tasks))
        baseline = ROOT / "random_baseline"
        if not (baseline / "summary.json").exists():
            child(
                [
                    "evaluate",
                    "--random",
                    "--config",
                    ROOT / "configs/qmix/seed_10.json",
                    "--output",
                    baseline,
                    "--episodes",
                    "50",
                    "--seed-offset",
                    "150000",
                ],
                ROOT / "logs/random.log",
            )
        records = []
        for job, mode in tasks:
            run_path = Path(job["run"])
            cfg = read(run_path / "config.json")
            manifest = read(run_path / "manifest.json")
            ckpt = load_checkpoint(run_path / "final.pt")
            assert cfg == ckpt["config"] == job["config"]
            assert (
                manifest["status"] == "completed" and ckpt["step"] == cfg["total_steps"] == 100000
            )
            if not job["retained_policy"]:
                assert manifest["provenance"]["source_sha256"] == plan["source_sha256"]
            for name in (
                ["online"]
                + (["mixer"] if job["method"] == "qmix" else [])
                + (["critic"] if job["method"] == "mappo" else [])
            ):
                assert all(torch.isfinite(v).all() for v in ckpt[name].values())
            training = rows(run_path / "training.csv")
            assert sum(int(r["length"]) for r in training) == 100000
            assert all(float(r["team_return"]) == int(r["deliveries"]) for r in training)
            value = check_evaluation(
                ROOT / "evaluations" / job["key"] / mode, run_path / "final.pt"
            )
            assert value["seed_list"] == list(range(2000150000, 2000150050))
            assert value["environment"] == cfg["environment"] and value["policy_mode"] == mode
            records.append(
                dict(
                    method=job["method"],
                    seed=job["seed"],
                    mode=mode,
                    retained_policy=job["retained_policy"],
                    throughput=value["deliveries_per_1000_steps"],
                    deliveries=value["total_deliveries"],
                    zero_delivery_rate=value["zero_delivery_episode_rate"],
                )
            )
        aggregate = []
        for method, mode in [(m, "greedy") for m in METHODS] + [("mappo", "stochastic")]:
            values = [r for r in records if r["method"] == method and r["mode"] == mode]
            assert len(values) == 6
            aggregate.append(
                dict(
                    method=method,
                    mode=mode,
                    n=6,
                    mean=statistics.mean(r["throughput"] for r in values),
                    sd=statistics.stdev(r["throughput"] for r in values),
                    zero_delivery_rate=statistics.mean(r["zero_delivery_rate"] for r in values),
                )
            )
        random = check_evaluation(baseline)
        for filename, data in [("per_seed", records), ("aggregate", aggregate)]:
            with (ROOT / f"{filename}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        write_json(
            ROOT / "results.json",
            dict(
                audit_passed=True,
                aggregate=aggregate,
                per_seed=records,
                random_throughput=random["deliveries_per_1000_steps"],
                new_training_runs=12,
                retained_baselines=18,
                training_seed_unit=True,
                note=plan["note"],
            ),
        )
        write_json(ROOT / "status.json", dict(status="completed", completed_at=utc_now()))
        print("Algorithm bridge completed and audited", flush=True)
    except BaseException as error:
        write_json(
            ROOT / "status.json",
            dict(status="needs_attention", error=repr(error), updated_at=utc_now()),
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "run"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    register() if args.action == "register" else run(args.workers)
