"""Prevent automatic system sleep only while final experiments are running."""

import ctypes
import json
import os
import time
from pathlib import Path


def main():
    if os.name != "nt":
        return
    progress = Path(__file__).resolve().parents[1] / "runs/final_results_20261123/finalization_status.json"
    # Thread-scoped request: screen can turn off and system settings stay unchanged.
    continuous, system_required = 0x80000000, 0x00000001
    if not ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required):
        raise OSError("Could not request wakefulness during training")
    print("Automatic sleep inhibited while final experiments run; display may turn off", flush=True)
    try:
        while True:
            if progress.exists():
                state = json.loads(progress.read_text(encoding="utf-8"))
                if state["stage"] in {"completed", "needs_attention"}:
                    break
            time.sleep(20)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(continuous)
        print("Training wakefulness request released", flush=True)


if __name__ == "__main__":
    main()
