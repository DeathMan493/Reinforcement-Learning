"""Audit historical evidence, finish prespecified evaluations, and freeze result tables."""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from audit_study import audit

from warehouse_marl.expanded import analyze, read, status
from warehouse_marl.utils import load_checkpoint, provenance, utc_now, write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/final_results_20261123"
STUDY = ROOT / "warehouse_comparison"


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_evaluation(directory, checkpoint=None):
    value = read(directory / "summary.json")
    episodes = rows(directory / "episodes.csv")
    assert [int(r["seed"]) for r in episodes] == value["seed_list"]
    assert len(episodes) == value["episodes"]
    assert sum(int(r["deliveries"]) for r in episodes) == value["total_deliveries"]
    assert sum(int(r["steps"]) for r in episodes) == value["total_steps"]
    assert all(float(r["team_return"]) == int(r["deliveries"]) for r in episodes)
    assert (
        value["deliveries_per_1000_steps"]
        == 1000 * value["total_deliveries"] / value["total_steps"]
    )
    if checkpoint is not None:
        assert value.get("checkpoint_sha256", value.get("source_checkpoint_sha256")) == sha(
            checkpoint
        )
    return value


def historical():
    source = CODING / "runs/completion_20261015"
    suites = [CODING / "runs/study_small_frozen_20261015", source / "replication"]
    audits = [audit(path, require_resumable=False) for path in suites]
    pooled = read(source / "pooled_analysis/results.json")
    aggregates, records = {}, []
    for method in ["iql", "vdn", "vdn_curriculum"]:
        values = []
        for path in suites:
            for seed in read(path / "suite.json")["seeds"]:
                run = path / method / f"seed_{seed}"
                result = check_evaluation(run / "test_evaluation")
                values.append(result["deliveries_per_1000_steps"])
                records.append(
                    dict(
                        method=method,
                        seed=seed,
                        throughput=values[-1],
                        zero_delivery_rate=result["zero_delivery_episode_rate"],
                        run=str(run),
                    )
                )
        expected = pooled["aggregate_test_results"][method]
        assert len(values) == expected["n_training_seeds"] == 6
        assert abs(statistics.mean(values) - expected["mean_deliveries_per_1000_steps"]) < 1e-12
        assert abs(statistics.stdev(values) - expected["std_across_training_seeds"]) < 1e-12
        aggregates[method] = dict(
            mean=statistics.mean(values), sd=statistics.stdev(values), n=6, scores=values
        )
    random = check_evaluation(suites[0] / "random_baseline")
    assert (suites[0] / "random_baseline/episodes.csv").read_bytes() == (
        suites[1] / "random_baseline/episodes.csv"
    ).read_bytes()
    originals = {}
    for name in ["original_selected_test", "original_final_test", "original_random_test"]:
        originals[name] = check_evaluation(source / name)
    selection = read(source / "original_selection/selection.json")
    assert selection["selection_split"] == "validation"
    assert (
        selection["selected_step"]
        == max(selection["candidates"], key=lambda r: (r["validation_score"], -r["step"]))["step"]
    )
    assert sha(source / "original_selection/policy.pt") == selection["checkpoint_sha256"]
    selected_checkpoint = load_checkpoint(source / "original_selection/policy.pt")
    assert (
        originals["original_selected_test"]["training_steps"]
        == selected_checkpoint["step"]
        == selection["selected_step"]
    )
    assert (
        originals["original_selected_test"]["environment"]
        == selected_checkpoint["config"]["environment"]
    )
    if "checkpoint_sha256" in originals["original_selected_test"]:
        assert (
            originals["original_selected_test"]["checkpoint_sha256"]
            == selection["checkpoint_sha256"]
        )
    tuning = CODING / "runs/improvement_20261015"
    tuned = read(tuning / "results.json")
    assert tuned["status"] == "completed"
    assert sha(tuning / "protocol.json") == tuned["decision"]["protocol_sha256"]
    tuning_evaluations = [
        check_evaluation(p.parent) for p in (tuning / "test").rglob("summary.json")
    ]
    write_json(
        ROOT / "historical_audit.json",
        dict(
            passed=True,
            audited_at=utc_now(),
            suites=audits,
            small_map=aggregates,
            per_seed=records,
            random_throughput=random["deliveries_per_1000_steps"],
            original_map=originals,
            tuning=tuned,
            tuning_evaluations_checked=len(tuning_evaluations),
            scope="Earlier cohorts remain separate; no historical scores changed or pooled with new warehouses",
        ),
    )
    print(
        "Historical evidence audited: 18 small-map policies, original-map comparison and tuning evaluations",
        flush=True,
    )


def register_postprocessing():
    path = ROOT / "postprocessing_protocol.json"
    if path.exists():
        raise FileExistsError(path)
    jobs = read(STUDY / "plan.json")["jobs"]
    actions = []
    for job in jobs:
        if job["condition"] == "mappo":
            actions.append(
                dict(kind="stochastic_test", key=job["key"], episodes=30, seed_offset=100000)
            )
        if job["layout"] == "warehouse_small" and job["agents"] == 4 and job["sensor_range"] == 2:
            for mode in ["greedy", "stochastic"] if job["condition"] == "mappo" else ["greedy"]:
                actions.append(
                    dict(
                        kind="rotation_transfer",
                        key=job["key"],
                        mode=mode,
                        episodes=10,
                        seed_offset=120000,
                    )
                )
    write_json(
        path,
        dict(
            registered_at=utc_now(),
            source_sha256=provenance()["source_sha256"],
            actions=actions,
            selection="Every declared policy, never best-scoring seed or action mode",
            demos=[
                "historical curriculum VDN seed 10 final",
                "warehouse MAPPO small agents4 view2 seed80 final",
            ],
            demo_rule="First demo episode; descriptive illustration, excluded from test scores",
        ),
    )
    print(f"Registered {len(actions)} secondary evaluations", flush=True)


def secondary_action(action):
    run = STUDY / "jobs" / action["key"]
    checkpoint = run / "final.pt"
    if action["kind"] == "stochastic_test":
        output = run / "stochastic_test"
        command = [
            "-m",
            "warehouse_marl",
            "evaluate",
            "--checkpoint",
            str(checkpoint),
            "--policy-mode",
            "stochastic",
        ]
    else:
        output = ROOT / "rotation_transfer" / action["key"] / action["mode"]
        command = [
            "-m",
            "warehouse_marl.expanded",
            "transfer",
            "--checkpoint",
            str(checkpoint),
            "--target-layout",
            "warehouse_heldout",
            "--policy-mode",
            action["mode"],
        ]
    if (output / "summary.json").exists():
        summary = check_evaluation(output, checkpoint)
        assert (
            summary["episodes"] == action["episodes"]
            and summary["seed_offset"] == action["seed_offset"]
        )
        assert summary["policy_mode"] == action.get("mode", "stochastic")
        return
    command += [
        "--output",
        str(output),
        "--episodes",
        str(action["episodes"]),
        "--seed-offset",
        str(action["seed_offset"]),
    ]
    log = (
        ROOT
        / "secondary_logs"
        / (
            action["key"].replace("/", "_")
            + "_"
            + action["kind"]
            + "_"
            + action.get("mode", "stochastic")
            + ".log"
        )
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(
            [sys.executable, *command],
            cwd=CODING,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    check_evaluation(output, checkpoint)
    print(
        f"Secondary evaluated {action['kind']} {action['key']} {action.get('mode', 'stochastic')}",
        flush=True,
    )


def secondary(workers):
    assert status(STUDY)["status"] == "completed"
    bridge = ROOT / "algorithm_bridge"
    if read(bridge / "status.json")["status"] != "completed":
        write_json(
            ROOT / "finalization_status.json", dict(stage="algorithm_bridge", updated_at=utc_now())
        )
        subprocess.run(
            [sys.executable, "scripts/run_algorithm_bridge.py", "run", "--workers", str(workers)],
            cwd=CODING,
            check=True,
        )
    write_json(
        ROOT / "finalization_status.json", dict(stage="secondary_evaluation", updated_at=utc_now())
    )
    protocol = read(ROOT / "postprocessing_protocol.json")
    assert protocol["source_sha256"] == provenance()["source_sha256"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(secondary_action, protocol["actions"]))
    # Descriptive validation traces of fixed policies, never feedback for tuning.
    for method in ["vdn", "qmix", "mappo"]:
        checkpoint = STUDY / f"jobs/warehouse_small_agents4_view2/{method}/seed_80/final.pt"
        output = ROOT / "behavior_diagnostics" / method
        if not (output / "diagnosis.json").exists():
            with (ROOT / f"{method}_diagnostic.log").open("w", encoding="utf-8") as handle:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "warehouse_marl",
                        "diagnose",
                        "--checkpoint",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--episodes",
                        "3",
                        "--split",
                        "validation",
                    ],
                    cwd=CODING,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        write_json(
            output / "interpretation.json",
            dict(
                policy_selection="Fixed seed80 on small warehouse, four robots, sensor radius2; descriptive validation analysis only",
                source_checkpoint_sha256=sha(checkpoint),
                caveat="Stationary positions include turns and loading. Blocked moves include shelves, borders and robot interference; neither is a pure collision or deadlock count.",
            ),
        )
    for name, checkpoint in [
        (
            "historical_small_curriculum",
            CODING / "runs/study_small_frozen_20261015/vdn_curriculum/seed_10/final.pt",
        ),
        ("warehouse_mappo", STUDY / "jobs/warehouse_small_agents4_view2/mappo/seed_80/final.pt"),
    ]:
        output = ROOT / "demos" / name
        if not (output / "summary.json").exists():
            log = ROOT / f"{name}_demo.log"
            with log.open("w", encoding="utf-8") as handle:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "warehouse_marl",
                        "demo",
                        "--checkpoint",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--frame-stride",
                        "5",
                    ],
                    cwd=CODING,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        check_evaluation(output, checkpoint)
    print("Secondary evaluations and prespecified demos completed", flush=True)


def write_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def freeze():
    assert status(STUDY)["trained"] == status(STUDY)["tested"] == 108
    assert status(STUDY)["status"] == "completed"
    assert read(ROOT / "algorithm_bridge/status.json")["status"] == "completed"
    assert read(ROOT / "algorithm_bridge/results.json")["audit_passed"]
    analyze(STUDY)
    # Correct a legacy narrative sentence in the generic exporter. Numeric
    # results and the registered learner source remain untouched.
    note_path = STUDY / "analysis/RESULTS.md"
    original_text = note_path.read_text(encoding="utf-8")
    old_sentence = "Maps share size, shelf count and goals but differ in distances; topology is not the only changed geometric property."
    new_sentence = "Warehouse layouts differ in dimensions, shelf counts, distances and topology, and all have two delivery goals. Compare algorithms within each matched scenario; map differences cannot be attributed to congestion alone."
    assert old_sentence in original_text
    note_path.write_text(original_text.replace(old_sentence, new_sentence), encoding="utf-8")
    write_json(
        STUDY / "analysis/text_correction.json",
        dict(
            reason="Generic exporter wording described historical equal-size maps, not the larger warehouse maps",
            original=old_sentence,
            corrected=new_sentence,
            numerical_results_changed=False,
        ),
    )
    historical()
    suites = list(ET.parse(ROOT / "code_tests.xml").getroot().iter("testsuite"))
    assert all(int(s.get("errors", 0)) == int(s.get("failures", 0)) == 0 for s in suites)
    test_count = sum(int(s.get("tests", 0)) - int(s.get("skipped", 0)) for s in suites)
    assert test_count >= 75
    records, transfers = [], []
    for action in read(ROOT / "postprocessing_protocol.json")["actions"]:
        job = next(j for j in read(STUDY / "plan.json")["jobs"] if j["key"] == action["key"])
        run = STUDY / "jobs" / job["key"]
        output = (
            run / "stochastic_test"
            if action["kind"] == "stochastic_test"
            else ROOT / "rotation_transfer" / job["key"] / action["mode"]
        )
        value = check_evaluation(output, run / "final.pt")
        assert value["episodes"] == action["episodes"]
        record = {k: job[k] for k in ("scenario", "condition", "seed")}
        record.update(
            mode=value["policy_mode"],
            deliveries=value["total_deliveries"],
            steps=value["total_steps"],
            throughput=value["deliveries_per_1000_steps"],
            zero_delivery_rate=value["zero_delivery_episode_rate"],
        )
        (records if action["kind"] == "stochastic_test" else transfers).append(record)
    write_csv(ROOT / "mappo_stochastic_per_seed.csv", records)
    write_csv(ROOT / "rotation_transfer_per_seed.csv", transfers)
    result = read(STUDY / "analysis/results.json")
    training_counts = []
    for job in read(STUDY / "plan.json")["jobs"]:
        run = STUDY / "jobs" / job["key"]
        data = rows(run / "training.csv")
        validation = rows(run / "validation.csv")
        assert sum(int(r["length"]) for r in data) == 100000
        assert int(validation[-1]["step"]) == 100000
        training_counts.append(
            {k: job[k] for k in ["scenario", "condition", "seed"]}
            | dict(
                training_steps=100000,
                training_deliveries=sum(int(r["deliveries"]) for r in data),
                initial_validation_throughput=float(validation[0]["deliveries_per_1000_steps"]),
                final_validation_throughput=float(validation[-1]["deliveries_per_1000_steps"]),
                caveat="Exploratory training deliveries are not final-policy test performance",
            )
        )
    write_csv(ROOT / "warehouse_training_delivery_counts.csv", training_counts)
    assert len(records) == 36 and len(transfers) == 12
    for path in (STUDY / "random_baselines").glob("*/summary.json"):
        check_evaluation(path.parent)
    aggregate = []
    for scenario in sorted({r["scenario"] for r in records}):
        values = [r for r in records if r["scenario"] == scenario]
        assert len(values) == 3
        aggregate.append(
            dict(
                scenario=scenario,
                condition="mappo",
                mode="stochastic",
                n=3,
                mean=statistics.mean(v["throughput"] for v in values),
                sd=statistics.stdev(v["throughput"] for v in values),
                zero_delivery_rate=statistics.mean(v["zero_delivery_rate"] for v in values),
            )
        )
    write_csv(ROOT / "mappo_stochastic_per_scenario.csv", aggregate)
    transfer_aggregate = []
    for method, mode in [
        ("vdn", "greedy"),
        ("qmix", "greedy"),
        ("mappo", "greedy"),
        ("mappo", "stochastic"),
    ]:
        values = [r for r in transfers if r["condition"] == method and r["mode"] == mode]
        assert len(values) == 3
        transfer_aggregate.append(
            dict(
                condition=method,
                mode=mode,
                n=3,
                mean=statistics.mean(v["throughput"] for v in values),
                sd=statistics.stdev(v["throughput"] for v in values),
                zero_delivery_rate=statistics.mean(v["zero_delivery_rate"] for v in values),
            )
        )
    write_csv(ROOT / "rotation_transfer_aggregate.csv", transfer_aggregate)
    retention = list((STUDY / "jobs").glob("*/*/seed_*/replay_retention.json"))
    assert len(retention) == 108
    for path in retention:
        receipt = read(path)
        assert receipt["policy_equality_verified"] and receipt["retained_policy_sha256"] == sha(
            path.parent / "final.pt"
        )
    record = dict(
        status="completed",
        completed_at=utc_now(),
        tests_passed=test_count,
        historical_audit_passed=True,
        historical_small_map=read(ROOT / "historical_audit.json")["small_map"],
        historical_small_map_random=read(ROOT / "historical_audit.json")["random_throughput"],
        development_pilots=dict(
            qmix_extension=read(CODING / "runs/extensions_20261102/COMPLETION.json"),
            mappo_warehouse=read(CODING / "runs/mappo_warehouse_20261102/COMPLETION.json"),
            interpretation="Earlier development and implementation checks, separate from final research comparisons; never pooled with their new training seeds",
        ),
        warehouse_audit_passed=result["audit_passed"],
        warehouse_training_runs=108,
        training_steps=10800000,
        algorithm_bridge=read(ROOT / "algorithm_bridge/results.json"),
        total_new_training_runs=120,
        total_new_training_steps=12000000,
        primary_test_episodes=3240,
        random_baseline_episodes=360,
        secondary_stochastic_test_episodes=1080,
        rotation_transfer_episodes=120,
        primary_aggregate=result["aggregate"],
        training_delivery_records="warehouse_training_delivery_counts.csv",
        secondary_aggregate=aggregate,
        rotation_transfer_aggregate=transfer_aggregate,
        selected_success_demo="demos/historical_successful_example/SELECTION_DISCLOSURE.json",
        native_warehouse_demo="demos/native_warehouse_successful_example/SELECTION_DISCLOSURE.json",
        source_sha256=provenance()["source_sha256"],
        interpretation="Bounded 100k-step simulation comparison. Separate from the unrun 500k-step study and historical tasks. All outcomes retained.",
    )
    disclosure = read(ROOT / record["selected_success_demo"])
    assert disclosure["visualization_only"] and disclosure["exact_original_episode_reproduced"]
    native = read(ROOT / record["native_warehouse_demo"])
    assert native["visualization_only"] and native["exact_original_episode_reproduced"]
    for relative, digest in record["source_sha256"].items():
        source = CODING / relative
        assert sha(source) == digest
        target = ROOT / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    write_json(ROOT / "source_snapshot/source_hashes.json", record["source_sha256"])
    orchestration = {}
    for name in [
        "prepare_final_experiments.py",
        "finalize_experiment_results.py",
        "finish_final_results.py",
        "run_algorithm_bridge.py",
        "plot_final_results.py",
        "verify_final_demo.py",
        "render_historical_warehouse.py",
        "run_expanded_study.py",
        "audit_study.py",
    ]:
        source = CODING / "scripts" / name
        target = ROOT / "source_snapshot/scripts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        orchestration[name] = sha(source)
    record["orchestration_sha256"] = orchestration
    write_json(ROOT / "source_snapshot/orchestration_hashes.json", orchestration)
    from plot_final_results import plot_results

    plot_results(ROOT, result=record)
    write_json(ROOT / "FINAL_RESULTS.json", record)
    inventory = {
        str(p.relative_to(ROOT)): sha(p)
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.name
        not in {"SHA256SUMS.json", "runner.lock", "finalizer.lock", "finalization_status.json"}
        and p.suffix != ".tmp"
    }
    write_json(ROOT / "SHA256SUMS.json", inventory)
    print(
        json.dumps(
            {k: v for k, v in record.items() if isinstance(v, (str, int, float, bool))},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["historical", "register", "secondary", "freeze"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "historical":
        historical()
    elif args.action == "register":
        register_postprocessing()
    elif args.action == "secondary":
        secondary(args.workers)
    else:
        freeze()
