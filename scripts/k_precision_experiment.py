#!/usr/bin/env python3
"""Vary total K while accumulating mma_k blocks through fp32 C."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mma_k_precision.core import (
    baseline_matmul,
    block_k_accumulate,
    diff_stats,
    format_atol,
    make_uniform_inputs,
    mismatch_count_and_rate,
    parse_atols,
)


M = 1024
N = 1024
K_VALUES = (32, 64, 128, 256, 512, 1024, 2048, 4192)
MMA_K = 16
DEFAULT_ATOLS = (1e-5, 1e-6)


@dataclass(frozen=True)
class ExperimentResult:
    k: int
    mismatch_counts: dict[float, int]
    mismatch_rates: dict[float, float]
    p99_abs_diff: float
    mean_abs_diff: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare one full-K wide reduce against mma_k=16 wide-reduce "
            "blocks followed by fp32 accumulation."
        )
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--atols",
        default=",".join(f"{atol:g}" for atol in DEFAULT_ATOLS),
        help="Comma-separated absolute tolerances used to define mismatches.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="Relative tolerance used to define mismatches.",
    )
    return parser.parse_args()


def run_single_experiment(
    a_full: np.ndarray,
    b_full: np.ndarray,
    k: int,
    atol_values: tuple[float, ...],
    rtol: float,
) -> ExperimentResult:
    a = a_full[:, :k]
    b = b_full[:k, :]

    ref = baseline_matmul(a, b, M, N)
    out = block_k_accumulate(a, b, M, N, MMA_K)
    p99_abs_diff, mean_abs_diff = diff_stats(ref, out)

    mismatch_counts: dict[float, int] = {}
    mismatch_rates: dict[float, float] = {}
    for atol in atol_values:
        mismatch_count, mismatch_rate = mismatch_count_and_rate(ref, out, atol, rtol)
        mismatch_counts[atol] = mismatch_count
        mismatch_rates[atol] = mismatch_rate

    return ExperimentResult(
        k=k,
        mismatch_counts=mismatch_counts,
        mismatch_rates=mismatch_rates,
        p99_abs_diff=p99_abs_diff,
        mean_abs_diff=mean_abs_diff,
    )


def print_summary_table(
    results: list[ExperimentResult],
    atol_values: tuple[float, ...],
) -> None:
    if len(atol_values) != 2:
        raise ValueError("Markdown wide table output expects exactly two atol values.")

    loose_atol, strict_atol = atol_values
    loose_label = format_atol(loose_atol)
    strict_label = format_atol(strict_atol)

    print(
        "| K | C 暴露次数 `K / 16` | "
        f"{loose_label} total mismatch | {loose_label} total rate | "
        f"{strict_label} total mismatch | {strict_label} total rate | "
        "p99 abs diff | mean abs diff |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for result in results:
        print(
            f"| {result.k} | {result.k // MMA_K} | "
            f"{result.mismatch_counts[loose_atol]:,} | "
            f"{result.mismatch_rates[loose_atol]:.2%} | "
            f"{result.mismatch_counts[strict_atol]:,} | "
            f"{result.mismatch_rates[strict_atol]:.2%} | "
            f"{result.p99_abs_diff:.4e} | {result.mean_abs_diff:.4e} |"
        )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    a_full, b_full = make_uniform_inputs(rng, M, N, max(K_VALUES))
    atol_values = parse_atols(args.atols)

    print("Experiment configuration:")
    print(f"  shape: M={M}, N={N}, K in {list(K_VALUES)}")
    print("  input dtype: fp16")
    print("  output dtype: fp32")
    print("  input distribution: np.random.uniform(-1, 1)")
    print("  baseline: full-K wide reduce + cast to fp32")
    print("  test path: mma_k=16 wide reduce + cast to fp32 + fp32 accumulation")
    print(f"  mismatch tolerances: atol in {list(atol_values)}, rtol={args.rtol:g}")
    print()

    results = [
        run_single_experiment(
            a_full=a_full,
            b_full=b_full,
            k=k,
            atol_values=atol_values,
            rtol=args.rtol,
        )
        for k in K_VALUES
    ]
    print_summary_table(results, atol_values)


if __name__ == "__main__":
    main()
