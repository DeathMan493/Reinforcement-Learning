"""Bounded validation-only tuning, followed by independent seed confirmation."""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from warehouse_marl.config import ExperimentConfig
from warehouse_marl.selection import select_checkpoint
from warehouse_marl.utils import utc_now, write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/improvement_20261015"
OLD = CODING / "runs/study_small_frozen_20261015/vdn_curriculum"
VARIANTS = {
    "baseline": {},
    "lower_lr": {"learning_rate": 0.00025},
    "longer_horizon": {"gamma": 0.995},
}
SCREEN_SEEDS = [10, 11, 12]
CONFIRM_SEEDS = [40, 41, 42]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_variant(scores):
    """Prespecified mean score; baseline first, then lower_lr, on exact ties."""
    return max(VARIANTS, key=lambda name: statistics.mean(scores[name]))


def prepare():
    if (ROOT / "protocol.json").exists():
        return
    if ROOT.exists() and any(ROOT.iterdir()):
        raise FileExistsError("Refuse to register over an existing experiment")
    base = read(OLD / "seed_10/config.json")
    configurations = {}
    for name, changes in VARIANTS.items():
        config = base | changes
        config["seed"] = 0
        ExperimentConfig.from_dict(config)
        path = ROOT / f"configs/{name}.json"
        write_json(path, config)
        configurations[name] = dict(changes=changes, config_sha256=sha(path))
    write_json(
        ROOT / "protocol.json",
        dict(
            registered_at=utc_now(),
            task="Declared 5x5 warehouse, two agents, unchanged team-delivery reward",
            configurations=configurations,
            screen_seeds=SCREEN_SEEDS,
            confirmation_seeds=CONFIRM_SEEDS,
            steps_per_run=100000,
            screening_validation=dict(episodes=30, seed_offset=200),
            confirmation_test=dict(episodes=50, seed_offset=1000),
            checkpoint_rule="Maximum logged five-episode validation throughput; earliest step tie",
            variant_rule="Maximum mean screening-validation throughput across three training seeds; baseline/lower_lr/longer_horizon order for exact ties",
            confirmation_rule="Compare winner and baseline, including selected and final policies; if baseline wins train baseline only",
            primary_outcome="Selected-policy test deliveries per 1000 joint steps; mean and SD across fresh training seeds",
            restrictions="No settings or selection changes based on test results; no further automatic search; retain negative results",
            source_sha256={
                str(p.relative_to(CODING)): sha(p)
                for p in sorted((CODING / "warehouse_marl").glob("*.py"))
            },
            baseline_reuse="Screening baseline reuses seeds 10-12; known historical tests are not used for selection. Six new screening runs and up to six new confirmation runs.",
        ),
    )
    (ROOT / "PROTOCOL.md").write_text(
        "# Prospective improvement experiment\n\n"
        "Registered before new training or evaluation. See protocol.json for exact settings and hashes.\n\n"
        "Screen curriculum VDN baseline (learning rate 0.0005, gamma 0.99), lower learning rate "
        "(0.00025 only), and longer reward horizon (gamma 0.995 only). All use 100,000 joint "
        "steps, identical rewards/map/networks and three matched training seeds 10–12. "
        "Reuse the three historical baseline runs without using their test scores.\n\n"
        "Select each run's checkpoint using its logged five-episode validation score, earliest "
        "step on ties. Evaluate those policies on 30 different validation seeds, offset 200. "
        "Choose the setting with the largest mean score across the three trained policies; "
        "exact ties prefer baseline, then lower_lr, then longer_horizon.\n\n"
        "Train the chosen setting and baseline from scratch on seeds 40, 41 and 42. If the "
        "baseline wins, train only baseline. Apply the identical checkpoint selection rule "
        "to both. Evaluate selected and final checkpoints on 50 matching previously unused "
        "test seeds, offset 1000 (2,000,001,000–2,000,001,049), plus random actions. "
        "No retuning after these tests. Primary comparison is selected versus selected; "
        "final versus selected is a separate checkpoint-selection ablation.\n\n"
        "Report all screening scores and all confirmation seeds, including failures. "
        "Training seed is the unit of variability, not test episode. Three confirmation "
        "seeds support a limited comparison, not statistical superiority. Historical and "
        "new test distributions are not pooled. Compute cost includes all search runs. "
        "Concurrent wall times are not a controlled speed benchmark. No report/PPT changes.\n",
        encoding="utf-8",
    )
    print("Protocol registered", flush=True)


def check_protocol():
    protocol = read(ROOT / "protocol.json")
    for name, record in protocol["configurations"].items():
        assert sha(ROOT / f"configs/{name}.json") == record["config_sha256"]
    for relative, digest in protocol["source_sha256"].items():
        assert sha(CODING / relative) == digest, f"Source changed during experiment: {relative}"


def command(arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        result = subprocess.run(
            [sys.executable, "-m", "warehouse_marl", *map(str, arguments)],
            cwd=CODING,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Job failed; inspect {log}")
    print(f"Completed {log.relative_to(ROOT)}", flush=True)


def parallel(jobs):
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(function, *arguments) for function, arguments in jobs]
        for future in as_completed(futures):
            future.result()


def train(name, seed, phase):
    run = ROOT / f"{phase}/{name}/seed_{seed}"
    expected = read(ROOT / f"configs/{name}.json") | {"seed": seed}
    if (run / "manifest.json").exists():
        assert read(run / "config.json") == expected
        if read(run / "manifest.json")["status"] == "completed":
            return
        raise RuntimeError(f"Incomplete run must be explicitly recovered: {run}")
    command(
        ["train", "--config", ROOT / f"configs/{name}.json", "--seed", seed, "--output", run],
        ROOT / f"logs/{phase}_{name}_{seed}.log",
    )


def selected(run, output):
    if (output / "selection.json").exists():
        record = read(output / "selection.json")
        assert record["source_run"] == str(run.resolve())
        assert sha(output / "policy.pt") == record["checkpoint_sha256"]
    else:
        select_checkpoint(run, output)
    return output / "policy.pt"


def evaluate(checkpoint, output, split, episodes, offset, config=None):
    if (output / "summary.json").exists():
        summary = read(output / "summary.json")
        assert summary["split"] == split and summary["episodes"] == episodes
        assert summary["seed_offset"] == offset
        if checkpoint:
            assert summary["checkpoint"] == str(checkpoint)
        return
    args = [
        "evaluate",
        "--output",
        output,
        "--split",
        split,
        "--episodes",
        episodes,
        "--seed-offset",
        offset,
    ]
    args += ["--checkpoint", checkpoint] if checkpoint else ["--random", "--config", config]
    command(args, ROOT / "logs" / ("_".join(output.relative_to(ROOT).parts) + ".log"))


def screen():
    parallel(
        [
            (train, (name, seed, "screen"))
            for name in VARIANTS
            if name != "baseline"
            for seed in SCREEN_SEEDS
        ]
    )
    jobs = []
    for name in VARIANTS:
        for seed in SCREEN_SEEDS:
            run = (
                OLD / f"seed_{seed}" if name == "baseline" else ROOT / f"screen/{name}/seed_{seed}"
            )
            assert read(run / "config.json") == read(ROOT / f"configs/{name}.json") | {"seed": seed}
            policy = selected(run, ROOT / f"screen_selection/{name}/seed_{seed}")
            jobs.append(
                (
                    evaluate,
                    (policy, ROOT / f"screen_validation/{name}/seed_{seed}", "validation", 30, 200),
                )
            )
    parallel(jobs)
    scores = {
        name: [
            read(ROOT / f"screen_validation/{name}/seed_{seed}/summary.json")[
                "deliveries_per_1000_steps"
            ]
            for seed in SCREEN_SEEDS
        ]
        for name in VARIANTS
    }
    decision = dict(
        selected_variant=choose_variant(scores),
        scores=scores,
        means={name: statistics.mean(values) for name, values in scores.items()},
        frozen_before_confirmation_test=utc_now(),
        protocol_sha256=sha(ROOT / "protocol.json"),
    )
    path = ROOT / "decision.json"
    if path.exists():
        existing = read(path)
        assert (
            existing["selected_variant"] == decision["selected_variant"]
            and existing["scores"] == scores
        )
    else:
        write_json(path, decision)
    print(json.dumps(decision, indent=2), flush=True)


def confirm():
    decision = read(ROOT / "decision.json")
    names = list(dict.fromkeys(["baseline", decision["selected_variant"]]))
    parallel([(train, (name, seed, "confirmation")) for name in names for seed in CONFIRM_SEEDS])
    jobs = []
    for name in names:
        for seed in CONFIRM_SEEDS:
            run = ROOT / f"confirmation/{name}/seed_{seed}"
            policy = selected(run, ROOT / f"confirmation_selection/{name}/seed_{seed}")
            for kind, checkpoint in [("selected", policy), ("final", run / "final.pt")]:
                jobs.append(
                    (
                        evaluate,
                        (checkpoint, ROOT / f"test/{name}/{kind}/seed_{seed}", "test", 50, 1000),
                    )
                )
    jobs.append(
        (evaluate, (None, ROOT / "test/random", "test", 50, 1000, ROOT / "configs/baseline.json"))
    )
    parallel(jobs)
    finish(names)


def finish(names):
    check_protocol()
    rows, aggregates = [], {}
    for name in names:
        aggregates[name] = {}
        for kind in ["selected", "final"]:
            values = []
            for seed in CONFIRM_SEEDS:
                path = ROOT / f"test/{name}/{kind}/seed_{seed}"
                summary = read(path / "summary.json")
                assert summary["seed_list"] == list(range(2_000_001_000, 2_000_001_050))
                with (path / "episodes.csv").open(newline="", encoding="utf-8") as handle:
                    episodes = list(csv.DictReader(handle))
                assert (
                    sum(int(row["deliveries"]) for row in episodes) == summary["total_deliveries"]
                )
                assert sum(int(row["steps"]) for row in episodes) == summary["total_steps"] == 25000
                value = summary["deliveries_per_1000_steps"]
                values.append(value)
                rows.append(
                    dict(
                        variant=name,
                        policy=kind,
                        seed=seed,
                        checkpoint_step=summary["training_steps"],
                        throughput=value,
                        zero_delivery_rate=summary["zero_delivery_episode_rate"],
                    )
                )
            aggregates[name][kind] = dict(
                mean=statistics.mean(values),
                sd=statistics.stdev(values),
                training_seeds=CONFIRM_SEEDS,
                scores=values,
            )
    random = read(ROOT / "test/random/summary.json")["deliveries_per_1000_steps"]
    new_runs = list((ROOT / "screen").glob("*/seed_*/manifest.json")) + list(
        (ROOT / "confirmation").glob("*/seed_*/manifest.json")
    )
    for manifest_path in new_runs:
        manifest = read(manifest_path)
        assert manifest["status"] == "completed" and manifest["completed_steps"] == 100000
        assert (
            manifest["provenance"]["source_sha256"] == read(ROOT / "protocol.json")["source_sha256"]
        )
    with (ROOT / "confirmation_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        status="completed",
        completed_at=utc_now(),
        decision=read(ROOT / "decision.json"),
        confirmation=aggregates,
        random_throughput=random,
        new_training_runs=len(new_runs),
        new_training_steps=100000 * len(new_runs),
        reused_screening_baseline_steps=300000,
        source_and_budget_audit_passed=True,
    )
    write_json(ROOT / "results.json", result)
    lines = [
        "# Improvement experiment results",
        "",
        "Protocol: PROTOCOL.md / protocol.json. Original results remain unchanged.",
        "",
        "## Validation-only screening",
        "",
        "| Setting | Screening scores (seeds 10, 11, 12) | Mean |",
        "|---|---|---:|",
    ]
    for name, values in result["decision"]["scores"].items():
        lines.append(
            f"| {name} | {', '.join(f'{v:.3f}' for v in values)} | {statistics.mean(values):.3f} |"
        )
    lines += [
        "",
        f"Chosen before confirmation tests: **{result['decision']['selected_variant']}**.",
        "",
        "## Independent confirmation",
        "",
        "50 matching fresh test episodes per trained policy; training seeds 40, 41, 42.",
        "Throughput is deliveries per 1,000 joint steps; SD is across three trained policies.",
        "",
        "| Setting | Checkpoint rule | Scores by training seed | Mean ± SD |",
        "|---|---|---|---:|",
    ]
    for name, policies in aggregates.items():
        for kind, row in policies.items():
            lines.append(
                f"| {name} | {kind} | {', '.join(f'{v:.3f}' for v in row['scores'])} | {row['mean']:.3f} ± {row['sd']:.3f} |"
            )
    lines += [
        "",
        f"Matched random baseline: {random:.3f}.",
        "",
        f"Compute: {len(new_runs)} new runs × 100,000 steps = {result['new_training_steps']:,} new joint steps, plus 300,000 reused baseline steps and all validation/test interactions.",
        "",
        "## Interpretation limits",
        "",
        "Primary comparison: chosen setting's selected policies versus baseline selected policies. Do not compare only the best seed or a selected policy against a final-only baseline.",
        "Three confirmation seeds and one small map do not establish general or statistically significant superiority. Checkpoint selection uses five validation episodes and may overfit those episodes. All tests use untouched episode seeds; no setting is changed after testing.",
        "Historical and new test scores must not be pooled. No further automatic tuning is authorized by this protocol. Reports and slides have not been updated.",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "screen", "confirm", "all"])
    args = parser.parse_args()
    prepare()
    check_protocol()
    if args.phase in ("screen", "all"):
        screen()
    if args.phase in ("confirm", "all"):
        confirm()
