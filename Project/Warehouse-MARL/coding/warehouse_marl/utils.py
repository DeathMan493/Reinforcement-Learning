import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_csv(path, row):
    path = Path(path)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def seed_everything(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this Python environment cannot use it")
    torch.empty(0, device=requested)  # fail early for invalid devices
    return requested


def provenance():
    packages = {}
    for name in ("torch", "rware", "gymnasium", "numpy", "matplotlib", "Pillow", "imageio"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    source_root = Path(__file__).resolve().parent
    source_hashes = {
        str(p.relative_to(source_root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_root.glob("*.py"))
    }
    return dict(
        python=sys.version,
        executable=sys.executable,
        platform=platform.platform(),
        processor=platform.processor(),
        packages=packages,
        git_revision=revision,
        cuda_available=torch.cuda.is_available(),
        torch_cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        source_sha256=source_hashes,
    )


def reconcile_logs(output, checkpoint_step):
    """Keep rows from committed checkpoint state; preserve newer crash-tail rows in backups."""
    recovered = []
    for name in ("training.csv", "validation.csv", "curriculum.csv"):
        path = Path(output) / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        retained = [r for r in rows if int(r["step"]) <= checkpoint_step]
        if len(retained) == len(rows):
            continue
        backup = path.with_name(
            f"{path.stem}.pre_resume_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
        )
        path.replace(backup)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(retained)
        recovered.append(
            dict(file=name, removed_tail_rows=len(rows) - len(retained), backup=str(backup))
        )
    return recovered


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_torch(path, state):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    # Checkpoints contain replay/RNG state: only load locally created, trusted files.
    return torch.load(Path(path), map_location="cpu", weights_only=False)
