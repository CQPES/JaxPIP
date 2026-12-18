"""Pass 1 exact invariant-ring reduction with sparse profitability guards."""

from __future__ import annotations

from typing import Any, Tuple

import jax.numpy as jnp
import numpy as np

from jaxpip.descriptor._validation import _hash_u8_matvec

_MAX_RING_TARGETS: int = 8_192
_MAX_RING_MATRIX_BYTES: int = 512 * 1024 * 1024
_MAX_RING_SOLVE_FLOPS: int = 32_000_000_000



def _ring_step_is_profitable(
    n_sel: int,
    n_irr: int,
    n_sol: int,
    saved_monos: int,
    degree: int,
    nnz_prod: int,
    nnz_irr: int,
) -> bool:
    """Reject a ring step whose arithmetic exceeds the monomials it removes.

    Mostly dense matrices must pass the exact dense-GEMM FLOPs check.  For
    sparse matrices (at most half nonzero), nonzero arithmetic is the useful
    cost model: the existing BLAS-backed ring path is substantially faster
    than flat gather/product evaluation for those matrices, and a FLOPs-only
    rejection would discard measured wins.
    """
    saved_work = saved_monos * degree
    dense_work = (n_sel + n_irr) * n_sol
    sparse_work = nnz_prod + nnz_irr
    if sparse_work * 2 > dense_work:
        return dense_work <= saved_work
    return sparse_work <= saved_work


def _select_pivots_sparse(
    M: np.ndarray,
    col_priority: np.ndarray,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse-aware column-prioritized Gaussian elimination in pure NumPy."""
    n_rows, n_cols = M.shape
    col_order = np.argsort(-col_priority, kind="stable")
    row_nnz = np.count_nonzero(np.abs(M) > 1e-12, axis=1)
    row_order = np.argsort(row_nnz, kind="stable").copy()
    A = np.ascontiguousarray(M[row_order][:, col_order], dtype=np.float64)

    sol_local_cols: list[int] = []
    irr_local_cols: list[int] = []
    cur_r = 0
    for c in range(n_cols):
        if cur_r >= n_rows:
            irr_local_cols.append(c)
            continue
        col_slice = A[cur_r:, c]
        piv_off = int(np.argmax(np.abs(col_slice)))
        piv_val = col_slice[piv_off]
        if abs(piv_val) < tol:
            irr_local_cols.append(c)
            continue
        piv_r = cur_r + piv_off
        if piv_r != cur_r:
            tmp = A[cur_r].copy()
            A[cur_r] = A[piv_r]
            A[piv_r] = tmp
            row_order[cur_r], row_order[piv_r] = row_order[piv_r], row_order[cur_r]
        sol_local_cols.append(c)
        if c + 1 < n_cols and cur_r + 1 < n_rows:
            sub_col = A[cur_r + 1 :, c]
            nz_r = np.flatnonzero(np.abs(sub_col) > 1e-12)
            if nz_r.size:
                rows_idx = (cur_r + 1) + nz_r
                factors = A[rows_idx, c] / piv_val
                piv_tail = A[cur_r, c + 1 :]
                nz_c = np.flatnonzero(np.abs(piv_tail) > 1e-12)
                if nz_c.size:
                    cols_idx = (c + 1) + nz_c
                    A[np.ix_(rows_idx, cols_idx)] -= (
                        factors[:, None] * A[cur_r, cols_idx][None, :]
                    )
                A[rows_idx, c] = 0.0
        cur_r += 1

    rank = len(sol_local_cols)
    return (
        row_order[:rank].astype(np.int32),
        col_order[np.asarray(sol_local_cols, dtype=np.int32)].astype(np.int32),
        col_order[np.asarray(irr_local_cols, dtype=np.int32)].astype(np.int32),
    )


def compile_invariant_ring(
    flat_u8, orbit_len, by_deg, orb_offsets, raw_hashes, has_dup_orbits,
    rng_h, max_deg, num_dist, num_poly, dtype, min_saved_monos,
    *, max_targets=None, max_matrix_bytes=None, max_solve_flops=None,
    select_pivots=None, step_is_profitable=None,
):
    """Return ``(irred_by_deg, deg_plans)`` after exact per-degree reduction.

    Optional collaborators default to this module's canonical implementations.
    The plan orchestrator injects its compatibility aliases so monkeypatching
    either the historical ``_plan`` namespace or this module behaves identically.
    """
    if max_targets is None:
        max_targets = _MAX_RING_TARGETS
    if max_matrix_bytes is None:
        max_matrix_bytes = _MAX_RING_MATRIX_BYTES
    if max_solve_flops is None:
        max_solve_flops = _MAX_RING_SOLVE_FLOPS
    if select_pivots is None:
        select_pivots = _select_pivots_sparse
    if step_is_profitable is None:
        step_is_profitable = _ring_step_is_profitable
    irred_by_deg: dict[int, list[int]] = {}
    deg_plans = []
    if not (
        np.array_equal(
            flat_u8.sum(axis=1, dtype=np.int32),
            np.repeat(
                flat_u8.sum(axis=1, dtype=np.int32)[orb_offsets[:-1]], orbit_len
            ),
        )
        and max_deg >= 2
        and flat_u8.shape[1] > 0
        and flat_u8.shape[0] >= min_saved_monos * 2
    ):
        for k in range(num_poly):
            irred_by_deg.setdefault(int(flat_u8.sum(axis=1, dtype=np.int32)[orb_offsets[k]]), []).append(k)
        return irred_by_deg, deg_plans

    flat_orb_id = np.repeat(np.arange(num_poly, dtype=np.int32), orbit_len)
    unique_ok = False
    flat_hashes = np.empty(0, dtype=np.int64)
    order_h = np.empty(0, dtype=np.int64)
    sorted_h = np.empty(0, dtype=np.int64)
    for attempt in range(5):
        if attempt == 0 and not has_dup_orbits:
            flat_hashes = raw_hashes
        else:
            hv = rng_h.integers(
                1,
                max(2, (1 << 61) // max(1, (max_deg + 1) * num_dist)),
                size=num_dist,
                dtype=np.int64,
            )
            flat_hashes = _hash_u8_matvec(flat_u8, hv)
        order_h = np.argsort(flat_hashes)
        sorted_h = flat_hashes[order_h]
        if flat_hashes.size <= 1 or bool(np.all(np.diff(sorted_h) != 0)):
            unique_ok = True
            break

    if not unique_ok:
        for k in range(num_poly):
            irred_by_deg.setdefault(int(flat_u8.sum(axis=1, dtype=np.int32)[orb_offsets[k]]), []).append(k)
        return irred_by_deg, deg_plans

    sorted_orb_of_h = flat_orb_id[order_h]
    first_hashes = flat_hashes[orb_offsets[:-1]]
    irred_by_deg[0] = by_deg[0]
    irred_by_deg[1] = by_deg[1]

    for d in range(2, max_deg + 1):
        targets = by_deg[d]
        if not targets:
            irred_by_deg[d] = []
            continue
        total_deg_monos = int(
            orbit_len[np.asarray(targets, dtype=np.int32)].sum()
        )
        if total_deg_monos < min_saved_monos:
            irred_by_deg[d] = targets
            continue

        n_t = len(targets)
        # Singleton orbits cannot benefit from permutation
        # compression.  Check this before enumerating products:
        # low-symmetry bases can otherwise have enormous target
        # sets even when their total monomial count is modest.
        if total_deg_monos <= n_t or n_t > max_targets:
            irred_by_deg[d] = targets
            continue
        g_to_t = np.full(num_poly, -1, dtype=np.int32)
        g_to_t[np.asarray(targets, dtype=np.int32)] = np.arange(
            n_t, dtype=np.int32
        )

        pair_i: list[int] = []
        pair_j: list[int] = []
        for d1 in range(1, d // 2 + 1):
            d2 = d - d1
            if d1 == d2:
                l_all = by_deg[d1]
                for a_pos, i in enumerate(l_all):
                    for j in l_all[a_pos:]:
                        pair_i.append(i)
                        pair_j.append(j)
            else:
                l1 = (
                    irred_by_deg[d1]
                    if (d1 in irred_by_deg and len(irred_by_deg[d1]) > 0)
                    else by_deg[d1]
                )
                l2 = by_deg[d2]
                for i in l1:
                    for j in l2:
                        pair_i.append(i)
                        pair_j.append(j)
        if not pair_i:
            irred_by_deg[d] = targets
            continue

        pair_i_arr = np.asarray(pair_i, dtype=np.int32)
        pair_j_arr = np.asarray(pair_j, dtype=np.int32)
        swap_mask = orbit_len[pair_i_arr] < orbit_len[pair_j_arr]
        if np.any(swap_mask):
            pair_i_arr, pair_j_arr = (
                np.where(swap_mask, pair_j_arr, pair_i_arr),
                np.where(swap_mask, pair_i_arr, pair_j_arr),
            )

        n_pairs = pair_i_arr.size
        j_lens = orbit_len[pair_j_arr]
        total_terms = int(j_lens.sum())
        if total_terms == 0 or total_terms > 5_000_000:
            irred_by_deg[d] = targets
            continue

        prod_pair_id = np.repeat(
            np.arange(n_pairs, dtype=np.int32), j_lens
        )
        j_starts = orb_offsets[pair_j_arr]
        rel_idx = np.arange(total_terms, dtype=np.int32) - np.repeat(
            np.cumsum(j_lens) - j_lens, j_lens
        )
        j_flat_idx = np.repeat(j_starts, j_lens) + rel_idx
        sum_hashes = (
            first_hashes[pair_i_arr[prod_pair_id]] + flat_hashes[j_flat_idx]
        )

        pos = np.clip(
            np.searchsorted(sorted_h, sum_hashes), 0, sorted_h.size - 1
        )
        matched = sorted_h[pos] == sum_hashes
        hit_orb = np.where(matched, sorted_orb_of_h[pos], -1)
        hit_col = np.where(
            hit_orb >= 0, g_to_t[np.maximum(hit_orb, 0)], -1
        )

        bad_counts = np.bincount(
            prod_pair_id,
            weights=(hit_col < 0).astype(np.int32),
            minlength=n_pairs,
        )
        good_pairs = np.where(bad_counts == 0)[0]
        if (
            good_pairs.size == 0
            or good_pairs.size * n_t * np.dtype(np.float64).itemsize
            > max_matrix_bytes
        ):
            irred_by_deg[d] = targets
            continue

        valid_mask = bad_counts[prod_pair_id] == 0
        gp_compact = np.full(n_pairs, -1, dtype=np.int32)
        gp_compact[good_pairs] = np.arange(
            good_pairs.size, dtype=np.int32
        )
        compact_r = gp_compact[prod_pair_id[valid_mask]]
        flat_rc = compact_r.astype(np.int64) * n_t + hit_col[valid_mask]
        w_i = orbit_len[pair_i_arr[prod_pair_id[valid_mask]]].astype(
            np.float64
        )
        M_gp = np.bincount(
            flat_rc, weights=w_i, minlength=good_pairs.size * n_t
        ).reshape(good_pairs.size, n_t)

        t_lens = orbit_len[np.asarray(targets, dtype=np.int32)].astype(
            np.float64
        )
        M = M_gp / t_lens[None, :]
        int_ok = np.all(np.abs(M - np.rint(M)) < 1e-9, axis=1)
        good_pairs = good_pairs[int_ok]
        M = np.rint(M[int_ok])
        if good_pairs.size == 0:
            irred_by_deg[d] = targets
            continue

        sel_r, sol_c, irr_c = select_pivots(M, t_lens)
        saved_monos = int(t_lens[sol_c].sum()) if sol_c.size else 0
        if (
            sol_c.size == 0
            or saved_monos < min_saved_monos
            # Solving with n right-hand sides costs about 2*n**3/3.
            or 2 * int(sol_c.size) ** 3 > 3 * max_solve_flops
        ):
            irred_by_deg[d] = targets
            continue

        M_sel = M[sel_r]
        M_sol = M_sel[:, sol_c]
        M_irr = M_sel[:, irr_c]
        try:
            inv_M_sol_T = np.linalg.solve(
                M_sol.T, np.eye(sol_c.size, dtype=np.float64)
            )
        except np.linalg.LinAlgError:
            irred_by_deg[d] = targets
            continue

        W_irr = (
            -M_irr.T @ inv_M_sol_T
            if irr_c.size
            else np.zeros((0, sol_c.size))
        )
        W_comb = (
            np.vstack([inv_M_sol_T, W_irr]) if irr_c.size else inv_M_sol_T
        )
        max_w_limit = 32.0 if dtype == jnp.float32 else 1.0e4
        if (
            not np.all(np.isfinite(W_comb))
            or float(np.max(np.abs(W_comb))) > max_w_limit
        ):
            irred_by_deg[d] = targets
            continue

        inv_M_sol_T[np.abs(inv_M_sol_T) < 1e-13] = 0.0
        W_irr[np.abs(W_irr) < 1e-13] = 0.0
        if not step_is_profitable(
            sel_r.size,
            irr_c.size,
            sol_c.size,
            saved_monos,
            d,
            int(np.count_nonzero(inv_M_sol_T)),
            int(np.count_nonzero(W_irr)),
        ):
            irred_by_deg[d] = targets
            continue
        irr_g = [targets[int(c)] for c in irr_c]
        sol_g = [targets[int(c)] for c in sol_c]
        irred_by_deg[d] = irr_g
        chosen_gp = good_pairs[sel_r]
        deg_plans.append(
            (
                d,
                pair_i_arr[chosen_gp],
                pair_j_arr[chosen_gp],
                inv_M_sol_T,
                W_irr,
                irr_g,
                sol_g,
            )
        )
    return irred_by_deg, deg_plans
