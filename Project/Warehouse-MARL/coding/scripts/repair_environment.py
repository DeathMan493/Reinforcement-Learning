"""Regenerate console launchers after this project's virtual environment is moved.

Run with coding/.venv/Scripts/python.exe after recreating activation scripts.
This operates only on distributions installed inside the project virtualenv;
shared system packages are left alone. No packages are downloaded or removed.
"""

import sys
from importlib.metadata import distributions
from pathlib import Path

from pip._vendor.distlib.scripts import ScriptMaker


def main():
    coding_root = Path(__file__).resolve().parents[1]
    expected = coding_root / ".venv"
    if Path(sys.prefix).resolve() != expected.resolve():
        raise RuntimeError(f"Use {expected / 'Scripts/python.exe'} to run this repair")
    scripts = expected / "Scripts"
    site_packages = expected / "Lib/site-packages"
    maker = ScriptMaker(None, str(scripts))
    maker.executable = sys.executable
    maker.clobber = True
    maker.variants = {""}
    repaired = []
    for distribution in distributions(path=[str(site_packages)]):
        for entry in distribution.entry_points:
            if entry.group == "console_scripts":
                maker.make(f"{entry.name} = {entry.value}")
                repaired.append(entry.name)
    print(f"Regenerated {len(repaired)} console launchers for {sys.executable}")


if __name__ == "__main__":
    main()
