#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_DIRS = ("include", "src")
PROJECT_FILES = ("Makefile",)
SCRIPT_FILES = (
    "build_package.py",
    "compile_msys2.ps1",
    "generate_data.py",
    "generate_data.ps1",
    "python_with_numpy.ps1",
    "run_correctness_suite.py",
    "run_experiments.py",
    "run_scaler.ps1",
    "verify_scaler.py",
    "verify_scaler.ps1",
)
EXCLUDE_NAMES = {"__pycache__", ".pytest_cache"}
EXCLUDE_SUFFIXES = {".bin", ".o", ".exe", ".zip", ".pdf"}


def should_include(path: Path) -> bool:
    if any(part in EXCLUDE_NAMES for part in path.parts):
        return False
    return path.suffix not in EXCLUDE_SUFFIXES


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    deliverables = root / "deliverables"
    deliverables.mkdir(exist_ok=True)
    zip_path = deliverables / "parallel_scaler_sources.zip"

    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for filename in PROJECT_FILES:
            path = root / filename
            if path.exists():
                archive.write(path, Path("parallel_scaler") / filename)

        for directory in PROJECT_DIRS:
            base = root / directory
            if not base.exists():
                continue
            for path in base.rglob("*"):
                if path.is_file() and should_include(path.relative_to(root)):
                    archive.write(path, Path("parallel_scaler") / path.relative_to(root))

        scripts_dir = root / "scripts"
        for filename in SCRIPT_FILES:
            path = scripts_dir / filename
            if path.exists() and should_include(path.relative_to(root)):
                archive.write(path, Path("parallel_scaler") / "scripts" / filename)

    print(f"created={zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
