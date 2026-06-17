from __future__ import annotations

import argparse
import csv
import ctypes
import os
import re
import subprocess
from pathlib import Path


KEY_VALUE_RE = re.compile(r"(\w+)=([^\s]+)")


def comma_ints(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_timing(stdout: str) -> dict[str, str]:
    parsed = dict(KEY_VALUE_RE.findall(stdout))
    if "total_seconds" not in parsed:
        raise RuntimeError(f"could not parse timing output:\n{stdout}")
    return parsed


def run_command(command: list[str], env: dict[str, str]) -> dict[str, str]:
    completed = subprocess.run(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "command failed:\n"
            + " ".join(command)
            + "\nstdout:\n"
            + completed.stdout
            + "\nstderr:\n"
            + completed.stderr
        )
    return parse_timing(completed.stdout)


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


def mpi_count_flag(mpirun: str) -> str:
    if os.name == "nt" and Path(mpirun).name.lower() == "mpiexec.exe":
        return "-n"
    return "-np"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run project performance experiments.")
    parser.add_argument("--input", required=True, help="Input raw binary dataset")
    parser.add_argument("--N", required=True, type=int, help="Rows")
    parser.add_argument("--D", required=True, type=int, help="Columns")
    parser.add_argument("--mode", choices=("standard", "minmax"), default="standard")
    parser.add_argument("--block-rows", type=int, default=100000)
    parser.add_argument(
        "--binaries",
        default="./scaler_serial,./scaler_simd,./scaler_omp",
        help="Comma-separated binaries to run",
    )
    parser.add_argument("--threads", type=comma_ints, default=comma_ints("1,2,4,8,16"))
    parser.add_argument("--mpi-procs", type=comma_ints, default=comma_ints("1,2,4,8,16"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--csv", default="results/experiments.csv")
    parser.add_argument("--keep-output", action="store_true")
    args = parser.parse_args()

    results_path = Path(args.csv)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir = results_path.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    binaries = [item.strip() for item in args.binaries.split(",") if item.strip()]

    for binary in binaries:
        binary_path = Path(binary)
        if not binary_path.exists():
            print(f"skip_missing={binary}")
            continue
        executable_path = binary_path.resolve()

        is_mpi = "mpi" in binary_path.name
        is_openmp = "omp" in binary_path.name or binary_path.name == "scaler"
        worker_counts = args.mpi_procs if is_mpi else (args.threads if is_openmp else [1])

        for workers in worker_counts:
            for repetition in range(1, args.repetitions + 1):
                output = output_dir / f"{binary_path.name}_{workers}_{repetition}_{args.mode}.bin"
                command = [
                    str(executable_path),
                    args.input,
                    str(output),
                    str(args.N),
                    str(args.D),
                    args.mode,
                    str(args.block_rows),
                ]
                env = os.environ.copy()
                if is_mpi:
                    mpi_dir = Path(args.mpirun).parent
                    mpi_runtime_dir = mpi_dir.parent
                    env["PATH"] = (
                        str(mpi_dir)
                        + os.pathsep
                        + str(mpi_runtime_dir)
                        + os.pathsep
                        + env.get("PATH", "")
                    )
                    input_path = Path(args.input).resolve()
                    command = [args.mpirun, mpi_count_flag(args.mpirun), str(workers)] + command
                    command[3] = windows_mpi_path(binary_path.resolve())
                    command[4] = windows_mpi_path(input_path)
                    command[5] = windows_mpi_path(output.resolve())
                elif is_openmp:
                    env["OMP_NUM_THREADS"] = str(workers)

                parsed = run_command(command, env)
                parsed["binary"] = binary_path.name
                parsed["workers"] = str(workers)
                parsed["repetition"] = str(repetition)
                rows.append(parsed)
                print(",".join(f"{key}={value}" for key, value in parsed.items()))

                if not args.keep_output:
                    output.unlink(missing_ok=True)

    fieldnames = [
        "binary",
        "version",
        "workers",
        "repetition",
        "mode",
        "N",
        "D",
        "block_rows",
        "stats_seconds",
        "transform_seconds",
        "total_seconds",
    ]
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"csv={results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
