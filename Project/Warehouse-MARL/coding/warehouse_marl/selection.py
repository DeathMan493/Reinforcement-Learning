"""Explicit validation-only model selection; never silently replaces final.pt."""

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

from .utils import load_checkpoint, write_json


def select_checkpoint(run, output):
    run, output = Path(run), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Selection output is not empty: {output}")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["completed_steps"] != config["total_steps"]:
        raise ValueError("Model selection requires a completed run")
    with (run / "validation.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    candidates, seen = [], set()
    for row in rows:
        if row.get("split") != "validation":
            raise ValueError("Checkpoint selection accepts validation rows only")
        step, score = int(row["step"]), float(row["deliveries_per_1000_steps"])
        if (
            step in seen
            or not 0 <= step <= config["total_steps"]
            or not math.isfinite(score)
            or score < 0
        ):
            raise ValueError("Invalid or duplicate validation checkpoint")
        seen.add(step)
        path = run / f"policy_step_{step}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Validation policy snapshot is missing: {path}")
        candidates.append((score, step, path))
    if not candidates:
        raise ValueError("No validation checkpoints")
    score, step, source = max(candidates, key=lambda item: (item[0], -item[1]))
    state = load_checkpoint(source)
    if state["step"] != step or state["config"] != config or state.get("resumable", True):
        raise ValueError("Selected snapshot does not match its validation record/configuration")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    record = dict(
        source_run=str(run.resolve()),
        source_checkpoint=source.name,
        checkpoint_sha256=digest,
        output_checkpoint="policy.pt",
        selection_split="validation",
        selection_metric="deliveries_per_1000_steps",
        tie_break="earliest_step",
        selected_step=step,
        validation_score=score,
        training_seed=config["seed"],
        condition=config["condition"],
        candidates=[dict(step=s, validation_score=v) for v, s, _ in candidates],
        interpretation="Validation-selected policy; separate from the canonical final-budget result",
    )
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output / "policy.pt")
    write_json(output / "selection.json", record)
    return record
