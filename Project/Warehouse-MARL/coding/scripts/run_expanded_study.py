"""Run the expanded matrix and compact verified, completed replay checkpoints.

Only last.pt in completed jobs belonging to the registered study is removed.
Final policies, validation snapshots, metrics, and interrupted runs are retained.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from warehouse_marl.utils import load_checkpoint, utc_now, write_json

CODING = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def compact_completed(run):
    path = run / "last.pt"
    if not path.exists() or not (run / "manifest.json").exists():
        return 0
    manifest = read(run / "manifest.json")
    if manifest["status"] != "completed":
        return 0
    config = read(run / "config.json")
    final, replay = load_checkpoint(run / "final.pt"), load_checkpoint(path)
    if not replay.get("resumable") or final.get("resumable", True):
        raise ValueError("Unexpected checkpoint roles; refusing compaction")
    for checkpoint in [final, replay]:
        if (
            checkpoint["config"] != config
            or checkpoint["step"] != config["total_steps"]
            or checkpoint["updates"] != manifest["updates"]
        ):
            raise ValueError("Completed checkpoint/configuration mismatch; refusing compaction")
    for section in (
        ["online"]
        + (["mixer"] if "mixer" in final else [])
        + (["critic"] if "critic" in final else [])
    ):
        if final[section].keys() != replay[section].keys() or not all(
            torch.equal(value, replay[section][key]) for key, value in final[section].items()
        ):
            raise ValueError("Final and replay policies differ; refusing compaction")
    size = path.stat().st_size
    write_json(
        run / "replay_retention.json",
        dict(
            compacted_at=utc_now(),
            completed_replay_removed=True,
            removed_artifact="last.pt",
            bytes_reclaimed=size,
            removed_checkpoint_sha256=digest(path),
            retained_policy="final.pt",
            retained_policy_sha256=digest(run / "final.pt"),
            policy_equality_verified=True,
            reason="Completed run; final policy and all metrics retained. Interrupted checkpoints are never compacted.",
        ),
    )
    path.unlink()
    return size


def compact_study(output):
    plan_path = output / "plan.json"
    if not plan_path.exists():
        return 0
    reclaimed = 0
    jobs_root = (output / "jobs").resolve()
    for job in read(plan_path)["jobs"]:
        run = (jobs_root / job["key"]).resolve()
        if not run.is_relative_to(jobs_root):
            raise ValueError("Job path escapes the study directory")
        reclaimed += compact_completed(run)
    return reclaimed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=CODING / "configs/warehouse_study.json")
    parser.add_argument("--output", type=Path, default=CODING / "runs/warehouse_study_20261102")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-completed-replay", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    command = [
        sys.executable,
        "-m",
        "warehouse_marl.expanded",
        "run",
        "--spec",
        str(args.spec.resolve()),
        "--output",
        str(output),
        "--workers",
        str(args.workers),
    ]
    if args.resume:
        command.append("--resume")
    reclaimed = 0
    process = subprocess.Popen(command, cwd=CODING)
    try:
        while process.poll() is None:
            if not args.keep_completed_replay:
                reclaimed += compact_study(output)
            time.sleep(2)
    except BaseException:
        # Stop accepting work; the child owns its episode-boundary checkpoint handling.
        print(
            "Runner interrupted. Check study status and child processes before resuming.",
            flush=True,
        )
        raise
    if not args.keep_completed_replay:
        reclaimed += compact_study(output)
    if process.returncode:
        raise SystemExit(process.returncode)
    write_json(
        output / "storage_summary.json",
        dict(
            completed_at=utc_now(),
            keep_completed_replay=args.keep_completed_replay,
            bytes_reclaimed_this_invocation=reclaimed,
            retention="Final policies and metrics retained; incomplete resumable checkpoints retained",
        ),
    )
    print(
        f"Study complete; reclaimed {reclaimed / 1024**3:.2f} GiB of verified completed replay checkpoints."
    )


if __name__ == "__main__":
    main()
