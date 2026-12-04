"""Read-only progress summary for the bounded improvement experiment."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs/improvement_20261015"))
    root = parser.parse_args().root
    rows = []
    for phase in ["screen", "confirmation"]:
        for path in sorted((root / phase).glob("*/seed_*/manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            steps = manifest.get("completed_steps", 0)
            training = path.parent / "training.csv"
            if training.exists():
                with training.open(newline="", encoding="utf-8") as handle:
                    records = list(csv.DictReader(handle))
                if records:
                    steps = int(records[-1]["step"])
            rows.append(
                dict(run=str(path.parent.relative_to(root)), steps=steps, status=manifest["status"])
            )
    print(
        json.dumps(
            dict(
                training=rows,
                screening_validations_completed=len(
                    list((root / "screen_validation").glob("*/seed_*/summary.json"))
                ),
                decision_saved=(root / "decision.json").exists(),
                test_evaluations_completed=len(list((root / "test").rglob("summary.json"))),
                results_recorded=(root / "results.json").exists(),
                final_audit_recorded=(root / "audit.json").exists(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
