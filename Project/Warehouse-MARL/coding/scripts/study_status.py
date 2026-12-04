"""Read-only progress summary for a sequential, checkpointed study."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    spec = json.loads((args.root / "suite.json").read_text(encoding="utf-8"))
    rows = []
    for method in spec["conditions"]:
        for seed in spec["seeds"]:
            path = args.root / method / f"seed_{seed}"
            manifest_path = path / "manifest.json"
            manifest = (
                json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists()
                else {}
            )
            steps = manifest.get("completed_steps", 0)
            training_csv = path / "training.csv"
            if training_csv.exists():
                with training_csv.open(encoding="utf-8", newline="") as handle:
                    records = list(csv.DictReader(handle))
                if records:
                    steps = int(records[-1]["step"])
            evaluation_done = (path / "test_evaluation/summary.json").exists()
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "status": manifest.get("status", "pending"),
                    "steps": steps,
                    "budget": spec["config"]["total_steps"],
                    "test_evaluated": evaluation_done,
                }
            )
    complete = sum(row["status"] == "completed" and row["test_evaluated"] for row in rows)
    print(
        json.dumps(
            {"completed_and_evaluated": complete, "total_runs": len(rows), "runs": rows}, indent=2
        )
    )


if __name__ == "__main__":
    main()
