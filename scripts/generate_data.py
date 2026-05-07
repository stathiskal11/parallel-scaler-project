#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic regression-like data in raw binary format."
    )
    parser.add_argument("--samples", type=positive_int, required=True, help="Rows N")
    parser.add_argument("--features", type=positive_int, required=True, help="Columns D")
    parser.add_argument("--output", required=True, help="Output raw binary file for X")
    parser.add_argument(
        "--dtype",
        default="float64",
        choices=("float32", "float64"),
        help="Data type written to disk. Use float64 for the C++ implementation.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--noise", type=float, default=0.1, help="Noise for optional y")
    parser.add_argument(
        "--chunk-rows",
        type=positive_int,
        default=100000,
        help="Rows generated and written at a time",
    )
    parser.add_argument(
        "--distribution",
        choices=("normal", "uniform"),
        default="normal",
        help="Distribution used for X",
    )
    parser.add_argument(
        "--targets-output",
        default=None,
        help="Optional raw binary output for regression targets y",
    )
    args = parser.parse_args()

    dtype = np.dtype(args.dtype)
    rng = np.random.default_rng(args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    target_file = None
    coefficients = None
    if args.targets_output:
        target_path = Path(args.targets_output)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_file = target_path.open("wb")
        coefficients = rng.normal(size=args.features).astype(dtype)

    with output.open("wb") as x_file:
        for start in range(0, args.samples, args.chunk_rows):
            rows = min(args.chunk_rows, args.samples - start)
            if args.distribution == "normal":
                x = rng.normal(loc=0.0, scale=1.0, size=(rows, args.features)).astype(dtype)
            else:
                x = rng.uniform(low=-1.0, high=1.0, size=(rows, args.features)).astype(dtype)

            x.tofile(x_file)

            if target_file is not None and coefficients is not None:
                y = x @ coefficients
                y += args.noise * rng.normal(size=rows).astype(dtype)
                y.astype(dtype, copy=False).tofile(target_file)

    if target_file is not None:
        target_file.close()

    print("generated=1")
    print(f"samples={args.samples}")
    print(f"features={args.features}")
    print(f"dtype={args.dtype}")
    print(f"output={output}")
    print(f"bytes={os.path.getsize(output)}")
    if args.targets_output:
        print(f"targets_output={args.targets_output}")
        print(f"targets_bytes={os.path.getsize(args.targets_output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
