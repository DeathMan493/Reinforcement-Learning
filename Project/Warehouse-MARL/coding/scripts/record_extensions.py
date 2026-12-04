"""Record verified implementation status separately from research results."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from warehouse_marl.expanded import read, status
from warehouse_marl.utils import provenance, utc_now, write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/extensions_20261102"


def main():
    smoke = CODING / "runs/expanded_final_smoke_20261102"
    research = CODING / "runs/expanded_study_20261102"
    assert status(smoke)["trained"] == status(smoke)["tested"] == 48
    assert read(smoke / "status.json")["status"] == "completed"
    assert read(smoke / "analysis/results.json")["audit_passed"]
    assert read(smoke / "plan.json")["source_sha256"] == provenance()["source_sha256"]
    suites = list(ET.parse(ROOT / "code_tests.xml").getroot().iter("testsuite"))
    assert all(int(s.get("failures", 0)) == int(s.get("errors", 0)) == 0 for s in suites)
    tests = sum(int(s.get("tests", 0)) - int(s.get("skipped", 0)) for s in suites)
    assert tests >= 60
    assert read(ROOT / "backcompat.json")["passed"]
    snapshot = CODING / "source_snapshots/pre_extensions_20261102"
    for relative, expected in read(snapshot / "source_hashes.json").items():
        assert hashlib.sha256((snapshot / relative).read_bytes()).hexdigest() == expected
    retained = list((smoke / "jobs").glob("*/*/seed_*/replay_retention.json"))
    assert len(retained) == 48
    for path in retained:
        receipt = read(path)
        assert receipt["policy_equality_verified"]
        assert (
            receipt["retained_policy_sha256"]
            == hashlib.sha256((path.parent / "final.pt").read_bytes()).hexdigest()
        )
        assert not (path.parent / "last.pt").exists()
    assert status(research)["trained"] == status(research)["tested"] == 0
    assert read(research / "plan.json")["source_sha256"] == provenance()["source_sha256"]
    pilot = read(ROOT / "qmix_pilot/manifest.json")
    assert pilot["status"] == "completed" and pilot["completed_steps"] == 100000
    with (ROOT / "qmix_pilot/validation.csv").open(newline="", encoding="utf-8") as handle:
        validations = list(csv.DictReader(handle))
    with (ROOT / "qmix_pilot/training.csv").open(newline="", encoding="utf-8") as handle:
        training = list(csv.DictReader(handle))
    transfer = read(ROOT / "heldout_transfer/summary.json")
    record = dict(
        status="implementation_verified",
        completed_at=utc_now(),
        tests_passed=tests,
        extensions=["multiple_layouts", "two_and_four_robots", "sensor_range_comparison", "qmix"],
        additional_feature="held_out_layout_transfer",
        integration=dict(
            runs=48,
            scenarios=12,
            steps_per_run=500,
            audit_passed=True,
            results="../expanded_final_smoke_20261102/analysis/results.json",
            interpretation="Software verification only; not learning evidence",
        ),
        original_iql_vdn_cpu_behavior_unchanged=True,
        pre_extension_source_verified=True,
        completed_replay_compaction_verified=True,
        qmix_pilot=dict(
            training_steps=100000,
            seed=63,
            updates=pilot["updates"],
            exploratory_training_deliveries=sum(int(row["deliveries"]) for row in training),
            validation_scores=[float(row["deliveries_per_1000_steps"]) for row in validations],
            interpretation="One development pilot; no successful greedy delivery behavior established",
        ),
        transfer_check=dict(
            episodes=transfer["episodes"],
            deliveries=transfer["total_deliveries"],
            interpretation="Functional transfer check, not successful generalization",
        ),
        full_research_study=dict(
            planned_runs=144,
            completed_runs=0,
            training_steps=14400000,
            specification="../../configs/expanded_study.json",
        ),
        source_sha256=provenance()["source_sha256"],
    )
    write_json(ROOT / "COMPLETION.json", record)
    lines = [
        "# Extension implementation results",
        "",
        "Implementation and integration verification are complete; the full factorial research study has not started.",
        "",
        f"- {tests} tests pass; all 48 final integration runs and their evaluations pass artifact/source/checksum audits.",
        "- Original IQL/VDN CPU training weights and non-timing records reproduce exactly.",
        "- Completed replay compaction preserves final weights; interrupted checkpoints are retained.",
        "- Open, aisle and bottleneck maps; two/four agents; one/two-cell observation ranges; IQL, VDN, curriculum VDN and QMIX are supported.",
        "- A separate held-out-layout transfer command is implemented and exercised.",
        "",
        "## QMIX feasibility pilot",
        "",
        f"Seed 63: 100,000 joint training steps, {pilot['updates']} optimizer updates, {record['qmix_pilot']['exploratory_training_deliveries']} exploratory training deliveries. Validation throughput at all retained points: {record['qmix_pilot']['validation_scores']}.",
        "",
        "Greedy validation behavior did not make deliveries. The three-episode held-out-layout check also made zero deliveries. These outcomes do not establish learned coordination or transfer; negative results are retained. Diagnostics show blocked movement and stationary behavior, not a proven deadlock classification.",
        "",
        "## Research work still separate",
        "",
        "The registered full matrix has 144 runs and 14,400,000 training joint steps, plus validation and testing. None of those research runs has started. Follow coding/EXPANDED_STUDY.md; do not present integration scores or this single pilot as a full method comparison. Existing reports and slides remain unchanged.",
    ]
    (ROOT / "EXPERIMENT_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: record[key]
                for key in ["status", "tests_passed", "integration", "full_research_study"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
