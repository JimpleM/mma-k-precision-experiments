#!/usr/bin/env python3
"""Measure fixed-K mismatch for different block-K wide-reduce widths."""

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
K = 3072
BK_VALUES = (16, 32, 64, 96)
DEFAULT_ATOLS = (1e-5, 1e-6)


@dataclass(frozen=True)
class ExperimentResult:
    atol: float
    bk: int
    mismatch_count: int
    mismatch_rate: float
    p99_abs_diff: float
    mean_abs_diff: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare one full-K wide reduce against block-K wide reduces "
            "followed by fp32 accumulation at fixed K=3072."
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


def run_single_bk(
    ref: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    bk: int,
    atol_values: tuple[float, ...],
    rtol: float,
) -> list[ExperimentResult]:
    out = block_k_accumulate(a, b, M, N, bk)
    p99_abs_diff, mean_abs_diff = diff_stats(ref, out)

    results = []
    for atol in atol_values:
        mismatch_count, mismatch_rate = mismatch_count_and_rate(ref, out, atol, rtol)
        results.append(
            ExperimentResult(
                atol=atol,
                bk=bk,
                mismatch_count=mismatch_count,
                mismatch_rate=mismatch_rate,
                p99_abs_diff=p99_abs_diff,
                mean_abs_diff=mean_abs_diff,
            )
        )
    return results


def print_summary_table(
    results_by_atol: dict[float, list[ExperimentResult]],
    atol_values: tuple[float, ...],
) -> None:
    if len(atol_values) != 2:
        raise ValueError("Markdown wide table output expects exactly two atol values.")

    loose_atol, strict_atol = atol_values
    loose_label = format_atol(loose_atol)
    strict_label = format_atol(strict_atol)
    loose_by_bk = {result.bk: result for result in results_by_atol[loose_atol]}
    strict_by_bk = {result.bk: result for result in results_by_atol[strict_atol]}

    print(
        "| bK | C 暴露次数 `3072 / bK` | "
        f"{loose_label} mismatch | {loose_label} rate | "
        f"{strict_label} mismatch | {strict_label} rate | "
        "p99 abs diff | mean abs diff |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bk in BK_VALUES:
        loose = loose_by_bk[bk]
        strict = strict_by_bk[bk]
        print(
            f"| {bk} | {K // bk} | "
            f"{loose.mismatch_count:,} | {loose.mismatch_rate:.2%} | "
            f"{strict.mismatch_count:,} | {strict.mismatch_rate:.2%} | "
            f"{loose.p99_abs_diff:.4e} | {loose.mean_abs_diff:.4e} |"
        )


def main() -> None:
    args = parse_args()
    atol_values = parse_atols(args.atols)
    rng = np.random.default_rng(args.seed)
    a, b = make_uniform_inputs(rng, M, N, K)
    ref = baseline_matmul(a, b, M, N)

    print("Experiment configuration:")
    print(f"  shape: M={M}, N={N}, K={K}")
    print(f"  bK values: {list(BK_VALUES)}")
    print("  input dtype: fp16")
    print("  output dtype: fp32")
    print("  input distribution: np.random.uniform(-1, 1)")
    print("  baseline: full-K wide reduce + cast to fp32")
    print("  test path: block-K wide reduce + cast to fp32 + fp32 accumulation")
    print(f"  mismatch tolerances: atol in {list(atol_values)}, rtol={args.rtol:g}")
    print()

    results_by_atol: dict[float, list[ExperimentResult]] = {}
    for atol in atol_values:
        results_by_atol[atol] = []

    for bk in BK_VALUES:
        for result in run_single_bk(
            ref=ref,
            a=a,
            b=b,
            bk=bk,
            atol_values=atol_values,
            rtol=args.rtol,
        ):
            results_by_atol[result.atol].append(result)

    print_summary_table(results_by_atol, atol_values)


if __name__ == "__main__":
    main()
