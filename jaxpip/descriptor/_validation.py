"""Basis validation, normalization, and exact integer orbit hashing."""

from __future__ import annotations

import hashlib
import itertools
import math
from typing import Any, Tuple

import jax
import numpy as np

from jaxpip.types import InvariantBasis



def _validate_alpha(alpha: Any) -> float:
    """Validate that ``alpha`` is a finite strictly positive real number."""
    if isinstance(alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"alpha must be a finite positive number, got {alpha!r}")
    if isinstance(alpha, (np.ndarray, jax.Array)) and np.dtype(alpha.dtype) == np.bool_:
        raise ValueError(f"alpha must be a finite positive number, got {alpha!r}")
    try:
        val = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"alpha must be a finite positive number, got {alpha!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"alpha must be finite and strictly positive (> 0), got {alpha!r}"
        )
    return val


def _validate_nested_basis(
    basis_set: InvariantBasis,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate a nested ``InvariantBasis`` via ``_validate_flat_basis`` and
    return ``(raw_flat_u8, raw_orbit_len)``."""
    if isinstance(basis_set, (str, bytes)) or not hasattr(basis_set, "__len__"):
        raise ValueError(
            f"basis_set must be a non-empty sequence of polynomial orbits, got {type(basis_set).__name__}"
        )
    raw_num_poly = len(basis_set)
    if raw_num_poly < 1:
        raise ValueError("basis_set must contain at least 1 polynomial orbit")

    raw_orbit_len = np.empty(raw_num_poly, dtype=np.int32)
    for i, orb in enumerate(basis_set):
        if isinstance(orb, (str, bytes)) or not hasattr(orb, "__len__"):
            raise ValueError(
                f"basis_set[{i}] must be a non-empty sequence of monomials"
            )
        n_orb = len(orb)
        if n_orb < 1:
            raise ValueError(
                f"basis_set[{i}] must contain at least 1 monomial"
            )
        raw_orbit_len[i] = n_orb

    rows = list(itertools.chain.from_iterable(basis_set))
    row_types = set(map(type, rows))
    if row_types <= {list, tuple}:
        elem_types = set(map(type, itertools.chain.from_iterable(rows)))
        if bool in elem_types or any(issubclass(t, np.bool_) for t in elem_types):
            raise ValueError("basis_set exponents must be integers, not bool")
    else:
        for row in rows:
            if isinstance(row, np.ndarray):
                if row.dtype == np.bool_:
                    raise ValueError("basis_set exponents must be integers, not bool")
            elif isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
                raise ValueError(
                    "Each monomial in basis_set must be a sequence of integers"
                )
            else:
                elem_types = set(map(type, row))
                if bool in elem_types or any(
                    issubclass(t, np.bool_) for t in elem_types
                ):
                    raise ValueError("basis_set exponents must be integers, not bool")
    try:
        raw_arr = np.asarray(rows)
    except ValueError as exc:
        raise ValueError(
            "All monomials in basis_set must have identical length"
        ) from exc

    seg = np.repeat(np.arange(raw_num_poly, dtype=np.int32), raw_orbit_len)
    B_u8, _ = _validate_flat_basis(raw_arr, seg)
    return B_u8, raw_orbit_len


def _validate_flat_basis(
    basis_matrix: Any, poly_seg_ids: Any
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate a flat ``(B, s)`` basis and return it as ``(uint8, int32)`` arrays.

    ``basis_matrix`` must be a 2-D integer array with values in ``[0, 255]``
    and ``D = N * (N - 1) / 2`` columns (one per internuclear pair).  ``poly_seg_ids``
    must be a 1-D integer array of the same length as ``basis_matrix`` has rows,
    non-decreasing, and covering ``0 .. P - 1`` contiguously, so that the rows of
    every polynomial are one contiguous block.  Violations raise ``ValueError``.
    """
    B = np.asarray(basis_matrix)
    seg = np.asarray(poly_seg_ids)
    if B.ndim != 2:
        raise ValueError(
            f"basis_matrix must be 2-D (M, D), got shape {B.shape}"
        )
    if B.shape[0] < 1:
        raise ValueError("basis_matrix must have at least 1 row")
    if not np.issubdtype(B.dtype, np.integer):
        raise ValueError(
            f"basis_matrix must be an integer array, got dtype {B.dtype}"
        )
    if B.size and (int(B.min()) < 0 or int(B.max()) > 255):
        raise ValueError(
            f"basis_matrix values must lie in [0, 255], got "
            f"[{int(B.min())}, {int(B.max())}]"
        )
    num_dist = int(B.shape[1])
    # D = N (N - 1) / 2  <=>  8 D + 1 = (2 N - 1)^2 must be a perfect square (N >= 2)
    root = math.isqrt(8 * num_dist + 1)
    if num_dist < 1 or root * root != 8 * num_dist + 1:
        raise ValueError(
            f"basis_matrix must have D = N * (N - 1) / 2 columns "
            f"(one per internuclear pair), got D = {num_dist}"
        )
    if seg.ndim != 1:
        raise ValueError(
            f"poly_seg_ids must be 1-D (M,), got shape {seg.shape}"
        )
    if not np.issubdtype(seg.dtype, np.integer):
        raise ValueError(
            f"poly_seg_ids must be an integer array, got dtype {seg.dtype}"
        )
    if seg.shape[0] != B.shape[0]:
        raise ValueError(
            f"poly_seg_ids has length {seg.shape[0]} but basis_matrix has "
            f"{B.shape[0]} rows"
        )
    if seg.size:
        if int(seg.min()) < 0:
            raise ValueError(f"poly_seg_ids must be >= 0, got {seg[:8].tolist()}...")
        # Direct elementwise comparison avoids unsigned underflow and narrow
        # signed overflow in np.diff(seg).
        if bool(np.any(seg[1:] < seg[:-1])):
            raise ValueError(
                f"poly_seg_ids must be non-decreasing, got {seg[:8].tolist()}..."
            )
        # Non-decreasing non-negative seg covers 0 .. P - 1 contiguously iff
        # seg[0] == 0 and adjacent steps never exceed 1 (O(1) extra memory,
        # preventing huge allocations on malformed large seg.max()).
        if int(seg[0]) != 0:
            raise ValueError(
                "poly_seg_ids must cover 0 .. P - 1 contiguously; segment 0 is empty"
            )
        # Since 0 <= seg[:-1] <= seg[1:], seg[1:] - seg[:-1] cannot underflow
        # or overflow for any signed or unsigned integer dtype.
        gaps = np.flatnonzero((seg[1:] - seg[:-1]) > 1)
        if gaps.size:
            missing = int(seg[int(gaps[0])]) + 1
            raise ValueError(
                f"poly_seg_ids must cover 0 .. P - 1 contiguously; segment {missing} is empty"
            )
        if int(seg[-1]) >= B.shape[0]:
            raise ValueError(
                f"poly_seg_ids max ({int(seg[-1])}) must be < basis_matrix rows ({B.shape[0]})"
            )
    return B.astype(np.uint8, copy=False), seg.astype(np.int32, copy=False)


def _hash_u8_matvec(
    mat_u8: np.ndarray, hv: np.ndarray, chunk_rows: int = 16384
) -> np.ndarray:
    """Compute ``mat_u8.astype(np.int64) @ hv`` in bounded-memory chunks."""
    n = int(mat_u8.shape[0])
    out = np.empty(n, dtype=np.int64)
    for a in range(0, n, chunk_rows):
        b = min(a + chunk_rows, n)
        out[a:b] = mat_u8[a:b].astype(np.int64) @ hv
    return out
