"""Wait for the registered matrix, then finish evaluation and audit automatically."""

import subprocess
import sys
import time
from pathlib import Path

from warehouse_marl.expanded import read, status
from warehouse_marl.utils import utc_now, write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/final_results_20261123"


def main():
    progress = ROOT / "finalization_status.json"
    lock = ROOT / "finalizer.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(__import__("os").getpid()))
    try:
        previous = None
        while True:
            state = status(ROOT / "warehouse_comparison")
            if state["status"] in {"failed", "interrupted"}:
                raise RuntimeError(f"Matrix needs attention: {state}")
            current = (state["status"], state["trained"], state["tested"])
            write_json(progress, dict(stage="warehouse_matrix", updated_at=utc_now(), matrix=state))
            if current != previous:
                print(
                    f"Matrix {state['status']}: {state['trained']}/108 trained, {state['tested']}/108 tested",
                    flush=True,
                )
                previous = current
            if state["status"] == "completed":
                break
            time.sleep(15)
        # The storage wrapper finishes compaction just after the matrix status changes.
        deadline = time.monotonic() + 120
        while not (ROOT / "warehouse_comparison/storage_summary.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Matrix finished but storage audit did not finish")
            time.sleep(2)
        for action in ["secondary", "freeze"]:
            write_json(progress, dict(stage=action, updated_at=utc_now()))
            subprocess.run(
                [sys.executable, "scripts/finalize_experiment_results.py", action],
                cwd=CODING,
                check=True,
            )
        assert read(ROOT / "FINAL_RESULTS.json")["status"] == "completed"
        write_json(
            progress, dict(stage="completed", completed_at=utc_now(), result="FINAL_RESULTS.json")
        )
        print("Final results complete and audited", flush=True)
    except BaseException as error:
        write_json(progress, dict(stage="needs_attention", error=repr(error), updated_at=utc_now()))
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
