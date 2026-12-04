"""Audit and record MAPPO/warehouse implementation separately from research claims."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from warehouse_marl.expanded import read, status
from warehouse_marl.scenarios import layout_metadata
from warehouse_marl.utils import load_checkpoint, provenance, utc_now, write_json
from warehouse_marl.warehouse_maps import WAREHOUSE_LAYOUTS

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/mappo_warehouse_20261102"
SMOKE = CODING / "runs/warehouse_smoke_20261102"
RESEARCH = CODING / "runs/warehouse_study_20261102"


def main():
    current = provenance()["source_sha256"]
    progress = status(SMOKE)
    assert progress["status"] == "completed" and progress["trained"] == progress["tested"] == 60
    assert read(SMOKE / "analysis/results.json")["audit_passed"]
    assert read(SMOKE / "plan.json")["source_sha256"] == current
    retention = list((SMOKE / "jobs").glob("*/*/seed_*/replay_retention.json"))
    assert len(retention) == 60
    for path in retention:
        assert read(path)["policy_equality_verified"]
        assert (
            read(path)["retained_policy_sha256"]
            == hashlib.sha256((path.parent / "final.pt").read_bytes()).hexdigest()
        )
    suites = list(ET.parse(ROOT / "code_tests.xml").getroot().iter("testsuite"))
    assert all(int(s.get("failures", 0)) == int(s.get("errors", 0)) == 0 for s in suites)
    count = sum(int(s.get("tests", 0)) - int(s.get("skipped", 0)) for s in suites)
    assert count >= 75
    before = CODING / "source_snapshots/pre_mappo_20261102"
    for relative, digest in read(before / "source_hashes.json").items():
        assert hashlib.sha256((before / relative).read_bytes()).hexdigest() == digest
    pilot = ROOT / "pilot"
    manifest = read(pilot / "manifest.json")
    checkpoint = load_checkpoint(pilot / "final.pt")
    assert (
        manifest["status"] == "completed"
        and checkpoint["step"] == manifest["completed_steps"] == 100000
    )
    assert manifest["updates"] == checkpoint["updates"] == 250
    assert manifest["provenance"]["source_sha256"] == current
    for section in ["online", "critic"]:
        assert all(torch.isfinite(value).all() for value in checkpoint[section].values())
    digest = hashlib.sha256((pilot / "final.pt").read_bytes()).hexdigest()
    modes = {}
    for mode in ["greedy", "stochastic"]:
        directory = ROOT / f"validation_{mode}"
        summary = read(directory / "summary.json")
        assert summary["split"] == "validation" and summary["policy_mode"] == mode
        assert summary["checkpoint_sha256"] == digest
        assert summary["seed_list"] == list(range(1_000_001_000, 1_000_001_010))
        with (directory / "episodes.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert sum(int(row["deliveries"]) for row in rows) == summary["total_deliveries"]
        assert summary["total_steps"] == sum(int(row["steps"]) for row in rows) == 10000
        modes[mode] = dict(
            episodes=10,
            deliveries=summary["total_deliveries"],
            deliveries_per_1000_steps=summary["deliveries_per_1000_steps"],
            zero_delivery_rate=summary["zero_delivery_episode_rate"],
        )
    with (pilot / "training.csv").open(newline="", encoding="utf-8") as handle:
        training = list(csv.DictReader(handle))
    assert sum(int(row["length"]) for row in training) == 100000
    assert all(float(row["team_return"]) == int(row["deliveries"]) for row in training)
    with (pilot / "validation.csv").open(newline="", encoding="utf-8") as handle:
        validation = list(csv.DictReader(handle))
    transfer = read(ROOT / "heldout_transfer/summary.json")
    assert (
        transfer["source_checkpoint_sha256"] == digest and transfer["policy_mode"] == "stochastic"
    )
    assert transfer["target_layout"] == "warehouse_heldout" and transfer["episodes"] == 3
    assert status(RESEARCH)["trained"] == status(RESEARCH)["tested"] == 0
    assert len(read(RESEARCH / "plan.json")["jobs"]) == 108
    assert read(RESEARCH / "plan.json")["source_sha256"] == current
    result = dict(
        status="implementation_verified",
        recorded_at=utc_now(),
        tests_passed=count,
        warehouse_maps={
            name: layout_metadata(layout) for name, layout in WAREHOUSE_LAYOUTS.items()
        },
        integration=dict(
            runs=60,
            scenarios=12,
            methods=5,
            steps_per_run=500,
            audit_passed=True,
            interpretation="Software verification only; not learned performance",
        ),
        pilot=dict(
            seed=73,
            training_steps=100000,
            episodes=manifest["episodes"],
            updates=250,
            exploratory_training_deliveries=sum(int(row["deliveries"]) for row in training),
            validation_points=[
                dict(step=int(row["step"]), score=float(row["deliveries_per_1000_steps"]))
                for row in validation
            ],
            secondary_validation=modes,
            trained_policy_sha256=digest,
            interpretation="One development pilot, no algorithm ranking or training-seed uncertainty estimate",
        ),
        transfer=dict(
            episodes=3,
            deliveries=transfer["total_deliveries"],
            score=transfer["deliveries_per_1000_steps"],
            interpretation="Rotation-transfer functionality check, not proof of generalization",
        ),
        research=dict(planned_runs=108, completed_runs=0, training_steps=54000000),
        pre_mappo_source_snapshot_verified=True,
        source_sha256=current,
    )
    write_json(ROOT / "COMPLETION.json", result)
    lines = [
        "# MAPPO and warehouse-scale implementation notes",
        "",
        f"{count} tests pass; all 60 larger-map integration runs completed and passed source/configuration/checkpoint/metric audits.",
        "These are implementation checks, not evidence of superior coordination. Earlier studies and reports remain unchanged.",
        "",
        "## Maps",
        "",
        "| Map | Rows × columns | Shelves | Goals |",
        "|---|---:|---:|---:|",
    ]
    for name, meta in result["warehouse_maps"].items():
        lines.append(
            f"| {name} | {meta['height']}×{meta['width']} | {meta['shelves']} | {meta['goals']} |"
        )
    lines += [
        "",
        "## One-seed MAPPO pilot",
        "",
        f"Seed 73; 100,000 joint training steps; 100 episodes; 250 PPO minibatch updates. Exploratory training deliveries: {result['pilot']['exploratory_training_deliveries']}.",
        "",
        "Both final-policy validation modes were declared before evaluation and use the same ten validation episodes. No best-mode or best-seed selection is performed.",
        "",
        "| Mode | Episodes | Deliveries | Deliveries / 1,000 joint steps | Zero-delivery episodes |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, row in modes.items():
        lines.append(
            f"| {mode} | 10 | {row['deliveries']} | {row['deliveries_per_1000_steps']:.3f} | {row['zero_delivery_rate']:.0%} |"
        )
    lines += [
        "",
        "This is validation of a single development policy, not a comparison across algorithms or independent training seeds. Training counts include exploratory actions and must not be confused with evaluation performance.",
        "",
        f"The separate three-episode stochastic rotation-transfer check made {transfer['total_deliveries']} deliveries. It was not used for training or model selection and is not a generalization guarantee.",
        "",
        "A GIF under validation_stochastic/episode.gif shows the first prespecified validation episode, not a selected successful trajectory. Pilot losses use PPO/value objectives, not Q-learning TD losses.",
        "",
        "## Remaining empirical work",
        "",
        "The full 108-run study is registered, with 500,000 steps per run and three training seeds. It has not started. Its 54 million training steps exclude validation and testing. Run using coding/MAPPO_WAREHOUSE.md, record all outcomes, and do not claim MAPPO or larger maps improve performance without the matching experiment evidence.",
    ]
    (ROOT / "EXPERIMENT_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in [
                    "status",
                    "tests_passed",
                    "integration",
                    "pilot",
                    "transfer",
                    "research",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
