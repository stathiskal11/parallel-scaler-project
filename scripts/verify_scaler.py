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


def compute_reference_stats(data: np.memmap, rows: int, cols: int, block_rows: int):
    sums = np.zeros(cols, dtype=np.float64)
    sumsq = np.zeros(cols, dtype=np.float64)
    min_values = np.full(cols, np.inf, dtype=np.float64)
    max_values = np.full(cols, -np.inf, dtype=np.float64)

    for start in range(0, rows, block_rows):
        stop = min(start + block_rows, rows)
        block = np.asarray(data[start:stop], dtype=np.float64)
        sums += block.sum(axis=0, dtype=np.float64)
        sumsq += np.einsum("ij,ij->j", block, block, dtype=np.float64)
        min_values = np.minimum(min_values, block.min(axis=0))
        max_values = np.maximum(max_values, block.max(axis=0))

    mean = sums / rows
    variance = sumsq / rows - mean * mean
    variance = np.maximum(variance, 0.0)
    stddev = np.sqrt(variance)
    return mean, stddev, min_values, max_values


def main() -> int:
    parser = argparse.ArgumentParser(description="Check scaler output correctness.")
    parser.add_argument("input", help="Input raw binary file")
    parser.add_argument("output", help="Output raw binary file produced by scaler")
    parser.add_argument("N", type=positive_int, help="Rows")
    parser.add_argument("D", type=positive_int, help="Columns")
    parser.add_argument("mode", choices=("standard", "minmax"), help="Scaling mode")
    parser.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    parser.add_argument("--block-rows", type=positive_int, default=100000)
    parser.add_argument("--atol", type=float, default=1e-9)
    args = parser.parse_args()

    dtype = np.dtype(args.dtype)
    expected_bytes = args.N * args.D * dtype.itemsize
    for path in (args.input, args.output):
        actual = os.path.getsize(path)
        if actual != expected_bytes:
            raise SystemExit(
                f"size mismatch for {path}: expected {expected_bytes} bytes, got {actual}"
            )

    x = np.memmap(args.input, dtype=dtype, mode="r", shape=(args.N, args.D))
    y = np.memmap(args.output, dtype=dtype, mode="r", shape=(args.N, args.D))

    mean, stddev, min_values, max_values = compute_reference_stats(
        x, args.N, args.D, args.block_rows
    )
    safe_stddev = np.where(stddev == 0.0, 1.0, stddev)
    ranges = max_values - min_values
    safe_ranges = np.where(ranges == 0.0, 1.0, ranges)

    max_abs_error = 0.0
    sum_abs_error = 0.0
    count = 0
    output_sum = np.zeros(args.D, dtype=np.float64)
    output_sumsq = np.zeros(args.D, dtype=np.float64)
    output_min = np.full(args.D, np.inf, dtype=np.float64)
    output_max = np.full(args.D, -np.inf, dtype=np.float64)

    for start in range(0, args.N, args.block_rows):
        stop = min(start + args.block_rows, args.N)
        in_block = np.asarray(x[start:stop], dtype=np.float64)
        out_block = np.asarray(y[start:stop], dtype=np.float64)

        if args.mode == "standard":
            reference = (in_block - mean) / safe_stddev
        else:
            reference = (in_block - min_values) / safe_ranges

        diff = np.abs(out_block - reference)
        max_abs_error = max(max_abs_error, float(diff.max(initial=0.0)))
        sum_abs_error += float(diff.sum(dtype=np.float64))
        count += diff.size

        output_sum += out_block.sum(axis=0, dtype=np.float64)
        output_sumsq += np.einsum("ij,ij->j", out_block, out_block, dtype=np.float64)
        output_min = np.minimum(output_min, out_block.min(axis=0))
        output_max = np.maximum(output_max, out_block.max(axis=0))

    mean_abs_error = sum_abs_error / count
    output_mean = output_sum / args.N
    output_variance = np.maximum(output_sumsq / args.N - output_mean * output_mean, 0.0)
    output_stddev = np.sqrt(output_variance)

    print(f"mode={args.mode}")
    print(f"N={args.N}")
    print(f"D={args.D}")
    print(f"max_abs_error={max_abs_error:.17g}")
    print(f"mean_abs_error={mean_abs_error:.17g}")
    if args.mode == "standard":
        print(f"max_abs_output_mean={np.max(np.abs(output_mean)):.17g}")
        print(f"max_abs_output_std_minus_one={np.max(np.abs(output_stddev - 1.0)):.17g}")
    else:
        print(f"min_output={np.min(output_min):.17g}")
        print(f"max_output={np.max(output_max):.17g}")

    if max_abs_error <= args.atol:
        print("status=PASS")
        return 0

    print("status=FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
