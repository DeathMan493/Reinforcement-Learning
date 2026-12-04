"""Audit a completed frozen suite without changing its policies or scores."""

import argparse
import csv
import json
from pathlib import Path

import torch

from warehouse_marl.utils import load_checkpoint


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root, require_resumable=True):
    specification = read_json(root / "suite.json")
    assert read_json(root / "suite_status.json")["status"] == "completed"
    base = specification["config"]
    evaluation_seeds = list(range(2_000_000_000, 2_000_000_000 + specification["test_episodes"]))
    source_versions, records = set(), []
    for method in specification["conditions"]:
        for seed in specification["seeds"]:
            run = root / method / f"seed_{seed}"
            config = read_json(run / "config.json")
            expected = base | {"condition": method, "seed": seed}
            assert config == expected, f"Configuration mismatch: {run}"
            manifest = read_json(run / "manifest.json")
            assert manifest["status"] == "completed"
            assert manifest["completed_steps"] == base["total_steps"]
            assert manifest["updates"] > 0
            source_versions.add(json.dumps(manifest["provenance"]["source_sha256"], sort_keys=True))
            test = read_json(run / "test_evaluation" / "summary.json")
            assert test["split"] == "test" and test["seed_list"] == evaluation_seeds
            assert test["training_steps"] == base["total_steps"]
            assert test["checkpoint"] == "final.pt"
            assert test["training_seed"] == seed and test["policy"] == method
            assert test["environment"] == base["environment"]
            with (run / "test_evaluation" / "episodes.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                episodes = list(csv.DictReader(handle))
            assert [int(row["seed"]) for row in episodes] == evaluation_seeds
            assert sum(int(row["deliveries"]) for row in episodes) == test["total_deliveries"]
            assert sum(int(row["steps"]) for row in episodes) == test["total_steps"]
            assert (
                test["total_steps"] == len(evaluation_seeds) * base["environment"]["episode_limit"]
            )
            assert (run / "final.pt").is_file()
            if require_resumable:
                assert (run / "last.pt").is_file()
            checkpoint = load_checkpoint(run / "final.pt")
            assert checkpoint["config"] == config
            assert checkpoint["step"] == base["total_steps"]
            assert checkpoint["updates"] == manifest["updates"]
            assert all(torch.isfinite(value).all() for value in checkpoint["online"].values())
            with (run / "training.csv").open(encoding="utf-8", newline="") as handle:
                training = list(csv.DictReader(handle))
            assert int(training[-1]["step"]) == base["total_steps"]
            assert all(float(row["team_return"]) == int(row["deliveries"]) for row in training)
            assert sum(int(row["length"]) for row in training) == base["total_steps"]
            if method == "vdn_curriculum":
                with (run / "curriculum.csv").open(encoding="utf-8", newline="") as handle:
                    switches = list(csv.DictReader(handle))
                assert len(switches) == 1
                assert int(switches[0]["step"]) == base["curriculum_switch_step"]
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "steps": manifest["completed_steps"],
                    "updates": manifest["updates"],
                    "test_episodes": test["episodes"],
                }
            )
    assert len(source_versions) == 1, "Suite used different implementation versions"
    random = read_json(root / "random_baseline" / "summary.json")
    assert random["seed_list"] == evaluation_seeds and random["split"] == "test"
    assert random["environment"] == base["environment"]
    reproduced = []
    for path in root.glob("*/seed_*/reproduction_check/episodes.csv"):
        assert (
            path.read_bytes()
            == (path.parent.parent / "test_evaluation" / "episodes.csv").read_bytes()
        )
        reproduced.append(str(path.parent.parent.relative_to(root)))
    return {
        "passed": True,
        "runs": records,
        "identical_source_version": True,
        "resumable_files_required": require_resumable,
        "matched_test_seeds": evaluation_seeds,
        "exact_episode_reproduction_checks": reproduced,
        "scope": "Configuration/artifact audit; not a proof of learning quality",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--policies-only",
        action="store_true",
        help="Audit an inference-only review package without last.pt replay snapshots",
    )
    args = parser.parse_args()
    result = audit(args.root, require_resumable=not args.policies_only)
    (args.root / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
