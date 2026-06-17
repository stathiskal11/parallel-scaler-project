from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def make_dataset(path: Path, rows: int, cols: int, seed: int, kind: str) -> None:
    rng = np.random.default_rng(seed)
    if kind == "constant_column":
        data = rng.normal(size=(rows, cols)).astype(np.float64)
        data[:, 0] = 3.5
    elif kind == "large_offset":
        data = (1.0e6 + rng.normal(size=(rows, cols))).astype(np.float64)
    else:
        data = rng.normal(size=(rows, cols)).astype(np.float64)

    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(path)


def run(command: list[str], env: dict[str, str]) -> None:
    print("RUN " + " ".join(command))
    completed = subprocess.run(command, env=env, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}")


def expect_failure(command: list[str], env: dict[str, str]) -> None:
    print("EXPECT_FAIL " + " ".join(command))
    completed = subprocess.run(command, env=env, text=True)
    if completed.returncode == 0:
        raise RuntimeError("command unexpectedly succeeded")


def windows_short_path(path: Path) -> str:
    text = str(path)
    if os.name != "nt":
        return text

    try:
        get_short_path_name = ctypes.windll.kernel32.GetShortPathNameW
        get_short_path_name.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_short_path_name.restype = ctypes.c_uint32

        required = get_short_path_name(text, None, 0)
        if required == 0:
            return text

        buffer = ctypes.create_unicode_buffer(required)
        written = get_short_path_name(text, buffer, required)
        return buffer.value if written else text
    except Exception:
        return text


def windows_mpi_path(path: Path) -> str:
    if os.name != "nt":
        return str(path)
    if path.exists():
        return windows_short_path(path)
    return str(Path(windows_short_path(path.parent)) / path.name)


def verify(root: Path,
           input_path: Path,
           output_path: Path,
           rows: int,
           cols: int,
           mode: str,
           block_rows: int,
           env: dict[str, str]) -> None:
    run([
        sys.executable,
        str(root / "scripts" / "verify_scaler.py"),
        str(input_path),
        str(output_path),
        str(rows),
        str(cols),
        mode,
        "--block-rows",
        str(block_rows),
    ], env)


def run_scaler(root: Path,
               binary: Path,
               case_name: str,
               input_path: Path,
               rows: int,
               cols: int,
               mode: str,
               block_rows: int,
               env: dict[str, str]) -> None:
    output_path = root / "results" / "correctness_suite" / f"{case_name}_{binary.stem}_{mode}.bin"
    run([
        str(binary),
        str(input_path),
        str(output_path),
        str(rows),
        str(cols),
        mode,
        str(block_rows),
    ], env)
    verify(root, input_path, output_path, rows, cols, mode, block_rows, env)


def run_mpi(root: Path,
            mpiexec: Path,
            procs: int,
            case_name: str,
            input_path: Path,
            rows: int,
            cols: int,
            mode: str,
            block_rows: int,
            env: dict[str, str]) -> None:
    binary = root / executable_name("scaler_mpi")
    output_path = root / "results" / "correctness_suite" / f"{case_name}_mpi_np{procs}_{mode}.bin"
    run([
        str(mpiexec),
        "-n",
        str(procs),
        windows_mpi_path(binary),
        windows_mpi_path(input_path),
        windows_mpi_path(output_path),
        str(rows),
        str(cols),
        mode,
        str(block_rows),
    ], env)
    verify(root, input_path, output_path, rows, cols, mode, block_rows, env)


def executable_name(base: str) -> str:
    return base + (".exe" if os.name == "nt" else "")


def resolve_mpiexec(value: str) -> Path | None:
    path = Path(value)
    if path.exists():
        return path
    found = shutil.which(value)
    return Path(found) if found else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run scaler correctness edge-case suite.")
    parser.add_argument("--msys-root", default=r"C:\msys64")
    parser.add_argument(
        "--mpiexec",
        default=r"C:\Program Files\MATLAB\MATLAB Runtime\R2024a\bin\win64\msmpi\mpiexec.exe" if os.name == "nt" else "mpirun",
    )
    parser.add_argument("--skip-mpi", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PATH"] = (
        str(Path(args.msys_root) / "mingw64" / "bin")
        + os.pathsep
        + str(Path(args.msys_root) / "usr" / "bin")
        + os.pathsep
        + env.get("PATH", "")
    )
    env["OMP_NUM_THREADS"] = "4"

    binaries = [
        root / executable_name("scaler_serial"),
        root / executable_name("scaler_simd"),
        root / executable_name("scaler_omp"),
        root / executable_name("scaler"),
    ]
    missing = [binary for binary in binaries if not binary.exists()]
    if missing:
        raise SystemExit("Missing executables: " + ", ".join(str(path) for path in missing))

    cases = [
        ("prime_blocks", 37, 7, 5, "normal"),
        ("single_column", 53, 1, 8, "normal"),
        ("block_gt_rows", 11, 4, 100, "normal"),
        ("constant_column", 29, 3, 6, "constant_column"),
    ]

    for index, (name, rows, cols, block_rows, kind) in enumerate(cases):
        input_path = root / "results" / "correctness_suite" / f"{name}.bin"
        make_dataset(input_path, rows, cols, 100 + index, kind)
        for binary in binaries:
            for mode in ("standard", "minmax"):
                run_scaler(root, binary, name, input_path, rows, cols, mode, block_rows, env)

    invalid_path = root / "results" / "correctness_suite" / "invalid_same_input_output.bin"
    make_dataset(invalid_path, 5, 2, 999, "normal")
    expected_size = invalid_path.stat().st_size
    expect_failure([
        str(root / executable_name("scaler_serial")),
        str(invalid_path),
        str(invalid_path),
        "5",
        "2",
        "standard",
        "2",
    ], env)
    if invalid_path.stat().st_size != expected_size:
        raise RuntimeError("input file was modified after rejected same input/output invocation")

    short_path = root / "results" / "correctness_suite" / "invalid_size.bin"
    np.array([1.0, 2.0, 3.0], dtype=np.float64).tofile(short_path)
    expect_failure([
        str(root / executable_name("scaler_serial")),
        str(short_path),
        str(root / "results" / "correctness_suite" / "invalid_size_out.bin"),
        "2",
        "2",
        "standard",
        "1",
    ], env)

    mpiexec = resolve_mpiexec(args.mpiexec)
    if not args.skip_mpi and mpiexec is not None and (root / executable_name("scaler_mpi")).exists():
        mpi_dir = mpiexec.parent
        mpi_runtime_dir = mpi_dir.parent
        mpi_env = env.copy()
        mpi_env["PATH"] = (
            str(mpi_dir)
            + os.pathsep
            + str(mpi_runtime_dir)
            + os.pathsep
            + mpi_env.get("PATH", "")
        )
        mpi_cases = [
            ("mpi_uneven_collectives", 9, 4, 4, "normal", 2),
            ("mpi_more_processes_than_rows", 3, 5, 2, "normal", 5),
            ("mpi_prime_blocks", 37, 7, 5, "normal", 4),
        ]
        for index, (name, rows, cols, block_rows, kind, procs) in enumerate(mpi_cases):
            input_path = root / "results" / "correctness_suite" / f"{name}.bin"
            make_dataset(input_path, rows, cols, 200 + index, kind)
            for mode in ("standard", "minmax"):
                run_mpi(root, mpiexec, procs, name, input_path, rows, cols, mode, block_rows, mpi_env)
    else:
        print("SKIP MPI correctness cases: mpiexec or scaler_mpi not available")

    print("CORRECTNESS_SUITE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
