"""Audit and record completed experiments without creating reports or presentations."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from audit_study import audit

from warehouse_marl.utils import write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/completion_20261015"
INITIAL = CODING / "runs/study_small_frozen_20261015"
REPLICATION = ROOT / "replication"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_map_records():
    selection = read(ROOT / "original_selection/selection.json")
    source = CODING / "runs/original_map_probe_20261015/vdn_curriculum"
    expected = max(selection["candidates"], key=lambda row: (row["validation_score"], -row["step"]))
    assert selection["selection_split"] == "validation"
    assert selection["selected_step"] == expected["step"] == 250000
    digest = hashlib.sha256((ROOT / "original_selection/policy.pt").read_bytes()).hexdigest()
    assert digest == selection["checkpoint_sha256"]
    assert digest == hashlib.sha256((source / "policy_step_250000.pt").read_bytes()).hexdigest()
    records = []
    for name, directory in [
        ("validation_selected", "original_selected_test"),
        ("final_budget", "original_final_test"),
        ("random", "original_random_test"),
    ]:
        summary = read(ROOT / directory / "summary.json")
        assert summary["split"] == "test"
        assert summary["seed_list"] == list(range(2_000_000_100, 2_000_000_150))
        assert summary["environment"]["layout"] is None
        assert summary["total_steps"] == 25000 and summary["episodes"] == 50
        with (ROOT / directory / "episodes.csv").open(encoding="utf-8", newline="") as handle:
            episodes = list(csv.DictReader(handle))
        assert [int(row["seed"]) for row in episodes] == summary["seed_list"]
        assert sum(int(row["deliveries"]) for row in episodes) == summary["total_deliveries"]
        records.append(
            dict(
                policy=name,
                checkpoint_step=summary.get("training_steps"),
                episodes=50,
                deliveries=summary["total_deliveries"],
                deliveries_per_1000_steps=summary["deliveries_per_1000_steps"],
                zero_delivery_rate=summary["zero_delivery_episode_rate"],
            )
        )
    assert records[0]["checkpoint_step"] == 250000 and records[1]["checkpoint_step"] == 500000
    return records


def source_audit():
    frozen = CODING / "source_snapshots/frozen_20261015"
    recorded = read(frozen / "source_hashes.json")
    changes = []
    protected = {
        "learner.py",
        "replay.py",
        "networks.py",
        "environment.py",
        "training.py",
        "config.py",
        "utils.py",
    }
    for relative, expected in recorded.items():
        path = Path(relative.replace("\\", "/"))
        assert hashlib.sha256((frozen / path).read_bytes()).hexdigest() == expected
        current = hashlib.sha256((CODING / path).read_bytes()).hexdigest()
        if current != expected:
            assert path.name not in protected, f"Learning pipeline changed: {path}"
            changes.append(str(path))
    return dict(
        frozen_source_verified=True,
        learning_pipeline_unchanged=True,
        changed_existing_modules=changes,
        new_module="warehouse_marl/selection.py",
    )


def main():
    test_suites = ET.parse(ROOT / "code_tests.xml").getroot().iter("testsuite")
    tests_passed = 0
    for suite in test_suites:
        assert int(suite.get("failures", "0")) == 0 and int(suite.get("errors", "0")) == 0
        tests_passed += int(suite.get("tests", "0")) - int(suite.get("skipped", "0"))
    assert tests_passed >= 33
    assert (ROOT / "backcompat_vdn_seed10/episodes.csv").read_bytes() == (
        INITIAL / "vdn/seed_10/test_evaluation/episodes.csv"
    ).read_bytes()
    first_audit, replication_audit = audit(INITIAL), audit(REPLICATION)
    assert first_audit["passed"] and replication_audit["passed"]
    assert (INITIAL / "random_baseline/episodes.csv").read_bytes() == (
        REPLICATION / "random_baseline/episodes.csv"
    ).read_bytes()
    pooled = read(ROOT / "pooled_analysis/results.json")
    assert len(pooled["runs"]) == 18
    assert all(row["n_training_seeds"] == 6 for row in pooled["aggregate_test_results"].values())
    assert all(
        sorted(row["training_seeds"]) == [10, 11, 12, 13, 14, 15]
        for row in pooled["aggregate_test_results"].values()
    )
    original = original_map_records()
    with (ROOT / "original_map_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(original[0]))
        writer.writeheader()
        writer.writerows(original)
    source = source_audit()
    write_json(ROOT / "source_audit.json", source)
    write_json(REPLICATION / "audit.json", replication_audit)
    lines = [
        "# Experiment completion notes",
        "",
        "Measured results only. Reports and slides have not been updated for these experiments.",
        "",
        "## Fixed small-map final-budget policies",
        "",
        "Six independent training seeds per method; 100,000 joint training steps each.",
        "The replication used unchanged learning settings and the same 50 test episode seeds.",
        "",
        "| Method | Training seeds | Test deliveries / 1,000 steps, mean ± SD | Mean zero-delivery rate |",
        "|---|---:|---:|---:|",
    ]
    for method, result in pooled["aggregate_test_results"].items():
        lines.append(
            f"| {method} | 6 | {result['mean_deliveries_per_1000_steps']:.3f} ± {result['std_across_training_seeds']:.3f} | {result['mean_zero_delivery_rate']:.1%} |"
        )
    lines += [
        "",
        "SD is across six trained policies. This is one declared 5×5 map; the reused test",
        "distribution is already known from the first round. No test-based hyperparameter tuning occurred.",
        "The matched small-map random baseline scores 0.680 deliveries per 1,000 steps.",
        "",
        "## Separate training rounds",
        "",
        "| Round | Method | Training seeds | Test deliveries / 1,000 steps, mean ± SD |",
        "|---|---|---|---:|",
    ]
    for label, directory in [("Initial", INITIAL), ("Replication", REPLICATION)]:
        results = read(directory / "analysis/results.json")["aggregate_test_results"]
        for method, result in results.items():
            seeds = ", ".join(map(str, sorted(result["training_seeds"])))
            lines.append(
                f"| {label} | {method} | {seeds} | {result['mean_deliveries_per_1000_steps']:.3f} ± {result['std_across_training_seeds']:.3f} |"
            )
    lines += [
        "",
        "Curriculum VDN has the highest pooled mean, but IQL has the highest mean in",
        "the new three-seed replication. Large seed variability and the change in ordering",
        "do not establish a consistent curriculum advantage or statistical superiority.",
        "Training processes overlapped; recorded wall times are not a controlled runtime comparison.",
        "",
        "## Original-map checkpoint selection",
        "",
        "One 500,000-step training run; checkpoint selected by validation only, with an",
        "earliest-step tie break. All policies use 50 matching fresh test episode seeds",
        "2,000,000,100 through 2,000,000,149. This is not an additional training-seed replication.",
        "",
        "| Policy | Checkpoint step | Test deliveries | Deliveries / 1,000 steps | Zero-delivery rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in original:
        lines.append(
            f"| {row['policy']} | {row['checkpoint_step'] if row['checkpoint_step'] is not None else '—'} | {row['deliveries']} | {row['deliveries_per_1000_steps']:.3f} | {row['zero_delivery_rate']:.1%} |"
        )
    lines += [
        "",
        "The selected policy retains useful delivery behavior lost by the final checkpoint.",
        "This is a model-selection result, not an improvement to the learner or proof of",
        "reliable general coordination. The original final-budget failure remains recorded.",
        "Selection inspected a completed 500,000-step run; the chosen policy's 250,000-step",
        "checkpoint is not a claim that the entire selection procedure cost only 250,000 steps.",
        "",
        "## Verification",
        "",
        "Both nine-run suites pass configuration, budget, source-version, delivery-count",
        "and matched-test-seed audits. The original source snapshot is checksum-verified.",
        "Network, replay, rewards, optimizer and training code remain unchanged.",
        "New functionality adds validation-only selection, fresh evaluation seed offsets,",
        "and duplicate-safe combined analysis. See PROTOCOL.md and the JSON/CSV records.",
    ]
    (ROOT / "EXPERIMENT_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        ROOT / "COMPLETION.json",
        dict(
            status="completed",
            code_tests_passed=tests_passed,
            small_map_training_runs=18,
            training_seeds_per_method=6,
            original_map_test_episodes_per_policy=50,
            source_audit=source,
            original_map_results=original,
            pooled_small_map_results=pooled["aggregate_test_results"],
        ),
    )
    print(json.dumps(read(ROOT / "COMPLETION.json"), indent=2))


if __name__ == "__main__":
    main()
