"""Package code, documentation and measured evidence without local environments/replay."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "coding/runs/study_small_frozen_20261015"
PROBE = ROOT / "coding/runs/original_map_probe_20261015"
COMPLETION = ROOT / "coding/runs/completion_20261015"
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}


def candidates():
    """Explicit inclusions prevent packaging the venv, unrelated runs or temporary files."""
    for name in ("README.md", "pyproject.toml", "requirements.txt"):
        yield ROOT / "coding" / name
    yield ROOT / ".gitignore"
    for directory in ("warehouse_marl", "configs", "tests", "scripts", "tools", "source_snapshots"):
        for path in (ROOT / "coding" / directory).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".ps1", ".json", ".md", ".toml", ".txt"}:
                yield path
    for path in (ROOT / "documentation").rglob("*"):
        if path.is_file() and not {"archive", "synopsis_work"}.intersection(
            path.relative_to(ROOT / "documentation").parts
        ):
            yield path
    for evidence in (
        STUDY,
        COMPLETION,
        ROOT / "coding/runs/validation_small_20261015",
        ROOT / "coding/runs/diagnosis_20261015",
        ROOT / "coding/runs/pilots_20261014",
        ROOT / "coding/runs/smoke_20261014",
    ):
        for path in evidence.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".csv", ".md", ".png", ".gif"}:
                yield path
            elif path.name in ("final.pt", "policy.pt"):
                yield path
    # Include completed original-map evidence, not a partially written run.
    for run in (ROOT / "coding/runs/validation_20261015/tiny_vdn", PROBE / "vdn_curriculum"):
        manifest = run / "manifest.json"
        if (
            manifest.exists()
            and json.loads(manifest.read_text(encoding="utf-8"))["status"] == "completed"
        ):
            for path in run.rglob("*"):
                if path.is_file() and (
                    path.suffix in {".json", ".csv", ".md", ".png", ".gif"}
                    or path.name == "final.pt"
                ):
                    yield path
    probe_manifest = PROBE / "vdn_curriculum/manifest.json"
    if (
        probe_manifest.exists()
        and json.loads(probe_manifest.read_text(encoding="utf-8"))["status"] == "completed"
    ):
        for extra in (PROBE / "random_validation", PROBE / "analysis"):
            for path in extra.rglob("*"):
                if path.is_file() and path.suffix in {".json", ".csv", ".md", ".png"}:
                    yield path


def package(output):
    if output.exists():
        raise FileExistsError(f"Refusing to replace an existing package: {output}")
    audit = json.loads((STUDY / "audit.json").read_text(encoding="utf-8"))
    if not audit["passed"] or len(audit["runs"]) != 9:
        raise ValueError("Package requires the completed, audited nine-run study")
    if COMPLETION.exists() and (
        not (COMPLETION / "COMPLETION.json").exists()
        or json.loads((COMPLETION / "COMPLETION.json").read_text(encoding="utf-8"))["status"]
        != "completed"
    ):
        raise ValueError("Completion experiments are unfinished; do not package partial results")
    recorded = json.loads((STUDY / "iql/seed_10/manifest.json").read_text(encoding="utf-8"))
    current_matches = True
    for relative, expected in recorded["provenance"]["source_sha256"].items():
        path = ROOT / "coding" / relative.replace("\\", "/")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            current_matches = False
            original = (
                ROOT / "coding/source_snapshots/frozen_20261015" / relative.replace("\\", "/")
            )
            if (
                not original.is_file()
                or hashlib.sha256(original.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(
                    f"Original frozen implementation is missing or changed: {relative}"
                )
    files = sorted({p for p in candidates() if not EXCLUDED_PARTS.intersection(p.parts)})
    manifest = {
        "purpose": "Course project review package; faculty formatting and scope review remain pending",
        "canonical_study": str(STUDY.relative_to(ROOT)).replace("\\", "/"),
        "core_source_matches_frozen_study": current_matches,
        "frozen_source_snapshot": None
        if current_matches
        else "coding/source_snapshots/frozen_20261015/warehouse_marl",
        "excluded": [
            "local Python environment",
            "replay/optimizer last.pt",
            "intermediate policies",
            "obsolete synopsis drafts",
            "private rendering work",
        ],
        "files": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.partial")
    if temporary.exists():
        raise FileExistsError(f"Unfinished package exists: {temporary}")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            archive.writestr(relative, data)
            manifest["files"].append(
                {"path": relative, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
        for item in manifest["files"]:
            if hashlib.sha256(archive.read(item["path"])).hexdigest() != item["sha256"]:
                raise RuntimeError(f"Archive checksum mismatch: {item['path']}")
    temporary.rename(output)
    print(
        json.dumps(
            {
                "package": str(output),
                "files": len(files),
                "bytes": output.stat().st_size,
                "checksum_verification": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "coding/dist/Warehouse_MARL_Review_20261015.zip"
    )
    package(parser.parse_args().output.resolve())
