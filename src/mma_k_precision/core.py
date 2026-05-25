"""Shared numerical kernels for MMA K precision experiments."""

from __future__ import annotations

import numpy as np


def parse_atols(raw_atols: str) -> tuple[float, ...]:
    atols = tuple(float(value.strip()) for value in raw_atols.split(",") if value.strip())
    if not atols:
        raise ValueError("At least one atol value is required.")
    return atols


def format_atol(atol: float) -> str:
    return f"{atol:g}".replace("e-0", "e-").replace("e+0", "e+")


def make_uniform_inputs(
    rng: np.random.Generator,
    m: int,
    n: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    a = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float16)
    b = rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float16)
    return a, b


def baseline_matmul(a: np.ndarray, b: np.ndarray, m: int, n: int) -> np.ndarray:
    a_mat = a.reshape(m, -1).astype(np.float64)
    b_mat = b.reshape(-1, n).astype(np.float64)
    c_mat = a_mat @ b_mat
    return c_mat.astype(np.float32)


def block_k_accumulate(
    a: np.ndarray,
    b: np.ndarray,
    m: int,
    n: int,
    block_k: int,
) -> np.ndarray:
    a_mat = a.reshape(m, -1).astype(np.float64)
    b_mat = b.reshape(-1, n).astype(np.float64)
    k = a_mat.shape[1]

    c_mat = np.zeros((m, n), dtype=np.float32)
    for k_start in range(0, k, block_k):
        k_end = min(k_start + block_k, k)
        block = a_mat[:, k_start:k_end] @ b_mat[k_start:k_end, :]
        c_mat += block.astype(np.float32)

    return c_mat.flatten(order="C").astype(np.float32).reshape(m, n)


def diff_stats(ref: np.ndarray, out: np.ndarray) -> tuple[float, float]:
    abs_diff = np.abs(ref - out)
    return float(np.percentile(abs_diff, 99)), float(abs_diff.mean())


def mismatch_count_and_rate(
    ref: np.ndarray,
    out: np.ndarray,
    atol: float,
    rtol: float,
) -> tuple[int, float]:
    mismatch_mask = ~np.isclose(ref, out, atol=atol, rtol=rtol)
    mismatch_count = int(np.count_nonzero(mismatch_mask))
    return mismatch_count, mismatch_count / ref.size

