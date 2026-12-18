from __future__ import annotations

import collections
import hashlib
import itertools
import math
from typing import Any, Callable, Optional, Tuple

import equinox as eqx
import jax
from jax import custom_batching
from jax import numpy as jnp
import numpy as np

from jaxpip.descriptor._star_chord import (
    StarChordPlan,
    _star_chord_compression_is_profitable,
    compile_star_chord_irred,
)
from jaxpip.types import BasisInfo, InvariantBasis

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    _HAS_PALLAS_TRITON = True
except Exception:
    pl = None
    plgpu = None
    _HAS_PALLAS_TRITON = False

# Snapshot original eqx.nn.Linear.__call__ and jnp.matmul at import time so we
# can detect/bypass jax2onnx._activate_plugin_worlds() monkeypatching in O(1).
_ORIG_EQX_LINEAR_CALL = eqx.nn.Linear.__call__
_ORIG_JNP_MATMUL = jnp.matmul

# Pass 1 materializes several dense FP64 matrices of the same shape.  Bound
# both the solve dimension and each temporary independently of the basis size.
_MAX_RING_TARGETS: int = 8_192
_MAX_RING_MATRIX_BYTES: int = 512 * 1024 * 1024
_MAX_RING_SOLVE_FLOPS: int = 32_000_000_000


def _pallas_triton_supported(platform: str | None = None) -> bool:
    """Return whether the active device can run Pallas-Triton (sm_80 or newer).

    ``CompiledBasisPlan`` uses ``jax.devices()[0]`` for ``self.platform``, so the
    capability check deliberately uses device 0 of the requested platform too.
    Missing or malformed capability metadata fails closed.
    """
    if not _HAS_PALLAS_TRITON:
        return False
    if platform is not None and platform != "gpu":
        return False
    try:
        devices = jax.devices("gpu")
        if not devices:
            return False
        capability = getattr(devices[0], "compute_capability", None)
        if isinstance(capability, int) and not isinstance(capability, bool):
            major, minor = capability, 0
        elif isinstance(capability, (tuple, list)) and len(capability) >= 2:
            major, minor = int(capability[0]), int(capability[1])
        elif isinstance(capability, str):
            parts = capability.split(".")
            if len(parts) < 2:
                return False
            major, minor = int(parts[0]), int(parts[1])
        else:
            return False
    except Exception:
        return False
    return (major, minor) >= (8, 0)


def is_export_or_symbolic_tracing(arr: jax.Array) -> bool:
    """Return True during jax2onnx conversion or symbolic shape export."""
    if eqx.nn.Linear.__call__ is not _ORIG_EQX_LINEAR_CALL:
        return True
    return any(not isinstance(d, int) for d in arr.shape)


def has_ad_tracer(*arrays: Any) -> bool:
    """Return True if any array (or nested BatchTracer payload) carries an AD tracer."""
    for a in arrays:
        cur = a
        for _ in range(6):
            tname = type(cur).__name__
            if tname in ("JVPTracer", "GradTracer", "LinearizeTracer"):
                return True
            if tname == "BatchTracer" and hasattr(cur, "val"):
                cur = cur.val
            else:
                break
    return False


def has_jvp_tracer(*arrays: Any) -> bool:
    """Return True if any array (or nested BatchTracer payload) carries a JVPTracer."""
    for a in arrays:
        cur = a
        for _ in range(6):
            tname = type(cur).__name__
            if tname == "JVPTracer":
                return True
            if tname == "BatchTracer" and hasattr(cur, "val"):
                cur = cur.val
            else:
                break
    return False


def _mm_hi(a: jax.Array, b: jax.Array) -> jax.Array:
    """Matmul pinned to HIGHEST precision so Tensor Core GPUs cannot drop to TF32.

    Calls the pre-monkeypatch ``jnp.matmul`` so ``jax2onnx``'s ``JnpMatmulPlugin``
    (whose vmap batch rule mishandles 1D x 2D matmuls) is bypassed and JAX
    lowers directly to ``lax.dot_general`` with ``Precision.HIGHEST``.
    """
    return _ORIG_JNP_MATMUL(a, b, precision=jax.lax.Precision.HIGHEST)


@jax.custom_vjp
def _mm_hi_export_safe(a: jax.Array, b: jax.Array) -> jax.Array:
    """HIGHEST-precision matmul whose VJP emits only standard (1, 0) contractions.

    Avoids ``dot_general(..., dimension_numbers=(((0,), (0,)), ...))`` in
    reverse-mode AD of two-variable matmuls, which ``jax2onnx``'s Gemm fast-path
    miscompiles without ``transA=1``.
    """
    return _mm_hi(a, b)


def _mm_hi_export_safe_fwd(a: jax.Array, b: jax.Array):
    return _mm_hi(a, b), (a, b)


def _mm_hi_export_safe_bwd(res, dz: jax.Array):
    a, b = res
    da = _mm_hi(dz, jnp.swapaxes(b, -1, -2))
    db = _mm_hi(jnp.swapaxes(a, -1, -2), dz)
    return da, db


_mm_hi_export_safe.defvjp(_mm_hi_export_safe_fwd, _mm_hi_export_safe_bwd)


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


def _extract_factors_fast(flat_exps_u8: np.ndarray, max_deg: int) -> np.ndarray:
    """Vectorized extraction of (max_deg, M) 1-based distance indices (0 = pad 1.0)."""
    n_mono, _ = flat_exps_u8.shape
    max_deg = max(1, int(max_deg))
    if n_mono == 0:
        return np.zeros((max_deg, 0), dtype=np.int32)
    mono_idx, dist_idx = np.nonzero(flat_exps_u8)
    if mono_idx.size == 0:
        return np.zeros((max_deg, n_mono), dtype=np.int32)
    counts = flat_exps_u8[mono_idx, dist_idx].astype(np.int32)
    rep_mono = np.repeat(mono_idx, counts)
    rep_dist1 = np.repeat(dist_idx.astype(np.int32) + 1, counts)
    mono_totals = np.bincount(mono_idx, weights=counts, minlength=n_mono).astype(
        np.int32
    )
    starts = np.zeros(n_mono, dtype=np.int32)
    np.cumsum(mono_totals[:-1], out=starts[1:])
    slots = np.arange(rep_mono.size, dtype=np.int32) - starts[rep_mono]
    factor_mat = np.zeros((max_deg, n_mono), dtype=np.int32)
    factor_mat[slots, rep_mono] = rep_dist1
    return factor_mat


class PallasOrbitEvaluator:
    """Fused Pallas Triton GPU evaluator for large irreducible monomial sets.

    Eliminates the O(B * M) global HBM intermediate tensor completely:
    - Forward: single-orbit register butterfly reduction (zero atomics when
      max_orb_len <= 64, 1 block-level atomic_add per 128-mono tile otherwise).
    - Backward: 3D multi-split (n_split, B, D) prefix-suffix register product
      in FP64 / huge batches, or memory-bounded chunked SGEMM in FP32 medium
      batches to leverage 80+ TFLOPS FP32 Tensor/SIMT cores without atomics.
    """

    def __init__(
        self,
        exps_u8: np.ndarray,
        orb_lens: np.ndarray,
        max_deg: int,
        num_dist: int,
        dtype: Any,
    ) -> None:
        self.num_orbits = int(orb_lens.size)
        self.num_monos = int(exps_u8.shape[0])
        self.num_dist = int(num_dist)
        self.max_deg = max(1, int(max_deg))
        self.dtype = dtype

        max_orb_len = int(orb_lens.max()) if orb_lens.size else 1
        if max_orb_len <= 32:
            block_m_fwd = 32
        elif max_orb_len <= 64:
            block_m_fwd = 64
        else:
            block_m_fwd = 128
        self.block_m_fwd = block_m_fwd
        self.single_tile_per_orbit = max_orb_len <= block_m_fwd

        orb_offsets = np.zeros(self.num_orbits + 1, dtype=np.int32)
        np.cumsum(orb_lens, out=orb_offsets[1:])

        tiles_per_orb = np.maximum(1, (orb_lens + block_m_fwd - 1) // block_m_fwd)
        n_fwd_tiles = int(tiles_per_orb.sum())
        self.n_fwd_tiles = n_fwd_tiles

        fwd_factors = _extract_factors_fast(exps_u8, self.max_deg)
        padded_fwd_len = n_fwd_tiles * block_m_fwd
        tiled_factors = np.zeros((self.max_deg, padded_fwd_len), dtype=np.int32)
        tiled_valid = np.zeros(padded_fwd_len, dtype=np.bool_)
        tile_orb_id = np.repeat(
            np.arange(self.num_orbits, dtype=np.int32), tiles_per_orb
        )

        tile_offsets = np.zeros(self.num_orbits + 1, dtype=np.int32)
        np.cumsum(tiles_per_orb, out=tile_offsets[1:])
        if self.num_monos > 0:
            m_orb = np.repeat(np.arange(self.num_orbits, dtype=np.int32), orb_lens)
            rel_in_orb = np.arange(self.num_monos, dtype=np.int32) - orb_offsets[m_orb]
            dst_idx = tile_offsets[m_orb] * block_m_fwd + rel_in_orb
            tiled_factors[:, dst_idx] = fwd_factors
            tiled_valid[dst_idx] = True

        self.fwd_factors_j = jnp.asarray(tiled_factors, dtype=jnp.int32)
        self.fwd_valid_j = jnp.asarray(tiled_valid, dtype=jnp.bool_)
        self.fwd_tile_orb_j = jnp.asarray(tile_orb_id, dtype=jnp.int32)

        block_m_bwd = 64 if self.num_monos <= 4096 else 128
        self.block_m_bwd = block_m_bwd
        n_bwd_tiles = max(1, (self.num_monos + block_m_bwd - 1) // block_m_bwd)
        self.n_bwd_tiles = n_bwd_tiles
        pad_bwd_len = n_bwd_tiles * block_m_bwd

        bwd_factors = np.zeros((self.max_deg, pad_bwd_len), dtype=np.int32)
        bwd_seg = np.zeros(pad_bwd_len, dtype=np.int32)
        bwd_valid = np.zeros(pad_bwd_len, dtype=np.bool_)
        if self.num_monos > 0:
            bwd_factors[:, : self.num_monos] = fwd_factors
            bwd_seg[: self.num_monos] = np.repeat(
                np.arange(self.num_orbits, dtype=np.int32), orb_lens
            )
            bwd_valid[: self.num_monos] = True

        self.bwd_factors_j = jnp.asarray(bwd_factors, dtype=jnp.int32)
        self.bwd_seg_j = jnp.asarray(bwd_seg, dtype=jnp.int32)
        self.bwd_valid_j = jnp.asarray(bwd_valid, dtype=jnp.bool_)

        # Compact uint8 chunks for zero-atomic FP32 cuBLAS SGEMM backward
        # Only worthwhile for medium-to-small D (<= 96); for large D, sparse
        # factor kernels or 1-wave row-major GEMM avoid >95% zero-multiply waste.
        if (
            self.num_monos > 32768
            and self.num_dist <= 96
            and jnp.dtype(dtype) == jnp.float32
        ):
            chunk_sgemm = 32768
            n_sgemm_chunks = max(1, (self.num_monos + chunk_sgemm - 1) // chunk_sgemm)
            pad_sg = n_sgemm_chunks * chunk_sgemm
            sg_fac = np.zeros((self.max_deg, pad_sg), dtype=np.int32)
            sg_seg = np.full(pad_sg, self.num_orbits, dtype=np.int32)
            sg_val = np.zeros(pad_sg, dtype=np.bool_)
            sg_exp = np.zeros((pad_sg, self.num_dist), dtype=np.uint8)
            if self.num_monos > 0:
                sg_fac[:, : self.num_monos] = fwd_factors
                sg_seg[: self.num_monos] = bwd_seg[: self.num_monos]
                sg_val[: self.num_monos] = True
                sg_exp[: self.num_monos] = exps_u8
            self._sg_chunk = chunk_sgemm
            self._sg_fac_j = jnp.asarray(
                sg_fac.T.reshape(n_sgemm_chunks, chunk_sgemm, self.max_deg),
                dtype=jnp.int32,
            )
            self._sg_seg_j = jnp.asarray(
                sg_seg.reshape(n_sgemm_chunks, chunk_sgemm), dtype=jnp.int32
            )
            self._sg_val_j = jnp.asarray(
                sg_val.reshape(n_sgemm_chunks, chunk_sgemm), dtype=jnp.bool_
            )
            self._sg_exp_j = jnp.asarray(
                sg_exp.reshape(n_sgemm_chunks, chunk_sgemm, self.num_dist),
                dtype=jnp.uint8,
            )
        else:
            self._sg_chunk = 0
            self._sg_fac_j = None
            self._sg_seg_j = None
            self._sg_val_j = None
            self._sg_exp_j = None

        self._call_1d = self._build_callable()

    def eval_2d_fwd(self, y_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        y_pad = jnp.concatenate([jnp.ones((B, 1), dtype=dt), y_2d], axis=1)
        K = self.max_deg
        BM = self.block_m_fwd
        P = self.num_orbits
        single_tile = self.single_tile_per_orbit

        if B == 1:
            def fwd_b1_kernel(yp_ref, fac_ref, val_ref, orb_ref, *out_refs):
                out_ref = out_refs[-1]
                pid_t = pl.program_id(0)
                ms = pl.dslice(pid_t * BM, BM)
                valid = plgpu.load(val_ref.at[ms])
                f0 = plgpu.load(fac_ref.at[0, ms])
                prod = plgpu.load(yp_ref.at[0, f0])
                for c in range(1, K):
                    fc = plgpu.load(fac_ref.at[c, ms])
                    prod = prod * plgpu.load(yp_ref.at[0, fc])
                s = jnp.sum(jnp.where(valid, prod, jnp.zeros_like(prod)))
                if single_tile:
                    plgpu.store(out_ref.at[0, pid_t], s)
                else:
                    orb = plgpu.load(orb_ref.at[pid_t])
                    plgpu.atomic_add(out_ref, (0, orb), s)

            if single_tile:
                return pl.pallas_call(
                    fwd_b1_kernel,
                    out_shape=jax.ShapeDtypeStruct((1, P), dt),
                    grid=(self.n_fwd_tiles,),
                    backend="triton",
                )(y_pad, self.fwd_factors_j, self.fwd_valid_j, self.fwd_tile_orb_j)
            z = jnp.zeros((1, P), dtype=dt)
            return pl.pallas_call(
                fwd_b1_kernel,
                out_shape=jax.ShapeDtypeStruct((1, P), dt),
                grid=(self.n_fwd_tiles,),
                input_output_aliases={4: 0},
                backend="triton",
            )(y_pad, self.fwd_factors_j, self.fwd_valid_j, self.fwd_tile_orb_j, z)

        BB = 16 if B <= 32 else (32 if B <= 512 else 64)
        grid_b = (B + BB - 1) // BB

        def fwd_2d_kernel(yp_ref, fac_ref, val_ref, orb_ref, *out_refs):
            out_ref = out_refs[-1]
            pid_t = pl.program_id(0)
            pid_b = pl.program_id(1)
            b_offs = pid_b * BB + jnp.arange(BB)
            b_mask = b_offs < B
            ms = pl.dslice(pid_t * BM, BM)
            valid = plgpu.load(val_ref.at[ms])
            m2d = b_mask[:, None] & valid[None, :]

            f0 = plgpu.load(fac_ref.at[0, ms])
            prod = plgpu.load(
                yp_ref.at[b_offs[:, None], f0[None, :]], mask=m2d, other=0.0
            )
            for c in range(1, K):
                fc = plgpu.load(fac_ref.at[c, ms])
                vc = plgpu.load(
                    yp_ref.at[b_offs[:, None], fc[None, :]], mask=m2d, other=1.0
                )
                prod = prod * vc
            s = jnp.sum(prod, axis=1)
            if single_tile:
                plgpu.store(out_ref.at[b_offs, pid_t], s, mask=b_mask)
            else:
                orb = plgpu.load(orb_ref.at[pid_t])
                plgpu.atomic_add(out_ref, (b_offs, orb), s, mask=b_mask)

        if single_tile:
            return pl.pallas_call(
                fwd_2d_kernel,
                out_shape=jax.ShapeDtypeStruct((B, P), dt),
                grid=(self.n_fwd_tiles, grid_b),
                backend="triton",
            )(y_pad, self.fwd_factors_j, self.fwd_valid_j, self.fwd_tile_orb_j)
        z = jnp.zeros((B, P), dtype=dt)
        return pl.pallas_call(
            fwd_2d_kernel,
            out_shape=jax.ShapeDtypeStruct((B, P), dt),
            grid=(self.n_fwd_tiles, grid_b),
            input_output_aliases={4: 0},
            backend="triton",
        )(y_pad, self.fwd_factors_j, self.fwd_valid_j, self.fwd_tile_orb_j, z)

    def _eval_2d_bwd_fp32_sgemm(self, y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        """Zero-atomic memory-bounded chunked SGEMM backward for FP32 batched training."""
        B = y_2d.shape[0]
        dt = y_2d.dtype
        K = self.max_deg
        y_pad = jnp.concatenate([jnp.ones((B, 1), dtype=dt), y_2d], axis=1)
        gp_pad = jnp.concatenate([gp_2d, jnp.zeros((B, 1), dtype=dt)], axis=1)

        def body(gy_acc, item):
            f_blk, seg_blk, v_blk, e_blk = item  # (C, K), (C,), (C,), (C, D)
            m_blk = y_pad[:, f_blk[:, 0]] * v_blk.astype(dt)[None, :]
            for c in range(1, K):
                m_blk = m_blk * y_pad[:, f_blk[:, c]]
            gm_blk = gp_pad[:, seg_blk] * m_blk  # (B, C)
            return gy_acc + _mm_hi(gm_blk, e_blk.astype(dt)), None

        gy0 = jnp.zeros((B, self.num_dist), dtype=dt)
        gy_y, _ = jax.lax.scan(
            body,
            gy0,
            (self._sg_fac_j, self._sg_seg_j, self._sg_val_j, self._sg_exp_j),
        )
        safe_y = jnp.where(y_2d != 0.0, y_2d, jnp.ones_like(y_2d))
        return jnp.where(y_2d != 0.0, gy_y / safe_y, jnp.zeros_like(y_2d))

    def eval_2d_bwd(self, y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        if dt == jnp.float32 and B >= 32 and self._sg_exp_j is not None:
            return self._eval_2d_bwd_fp32_sgemm(y_2d, gp_2d)

        D = self.num_dist
        y_pad = jnp.concatenate([jnp.ones((B, 1), dtype=dt), y_2d], axis=1)
        K = self.max_deg
        BM = self.block_m_bwd
        NT = self.n_bwd_tiles

        if B == 1:
            n_split = min(NT, 64) if NT > 8 else 1

            def bwd_b1_kernel(yp_ref, fac_ref, seg_ref, val_ref, gp_ref, _, gy_ref):
                pid_t = pl.program_id(0)
                split_id = pid_t % n_split
                ms = pl.dslice(pid_t * BM, BM)
                valid = plgpu.load(val_ref.at[ms])
                seg = plgpu.load(seg_ref.at[ms])
                gp = plgpu.load(gp_ref.at[0, seg], mask=valid, other=0.0)

                fs = [plgpu.load(fac_ref.at[c, ms]) for c in range(K)]
                vs = [plgpu.load(yp_ref.at[0, fs[c]]) for c in range(K)]

                prefs = [None] * K
                prefs[0] = gp
                for c in range(1, K):
                    prefs[c] = prefs[c - 1] * vs[c - 1]

                suff = jnp.ones_like(gp)
                for c in range(K - 1, -1, -1):
                    contrib = prefs[c] * suff
                    mc = valid & (fs[c] > 0)
                    d_idx = jnp.maximum(fs[c] - 1, 0)
                    plgpu.atomic_add(gy_ref, (split_id, d_idx), contrib, mask=mc)
                    suff = suff * vs[c]

            gy_part = jnp.zeros((n_split, D), dtype=dt)
            gy_part = pl.pallas_call(
                bwd_b1_kernel,
                out_shape=jax.ShapeDtypeStruct((n_split, D), dt),
                grid=(NT,),
                input_output_aliases={5: 0},
                backend="triton",
            )(
                y_pad,
                self.bwd_factors_j,
                self.bwd_seg_j,
                self.bwd_valid_j,
                gp_2d,
                gy_part,
            )
            return jnp.sum(gy_part, axis=0, keepdims=True)

        BB = 16 if B <= 32 else (32 if B <= 512 else 64)
        grid_b = (B + BB - 1) // BB
        n_split = min(NT, max(1, 256 // grid_b))

        def bwd_2d_kernel(yp_ref, fac_ref, seg_ref, val_ref, gp_ref, _, gy_ref):
            pid_t = pl.program_id(0)
            pid_b = pl.program_id(1)
            split_id = pid_t % n_split
            b_offs = pid_b * BB + jnp.arange(BB)
            b_mask = b_offs < B
            ms = pl.dslice(pid_t * BM, BM)
            valid = plgpu.load(val_ref.at[ms])
            m2d = b_mask[:, None] & valid[None, :]
            seg = plgpu.load(seg_ref.at[ms])
            gp = plgpu.load(
                gp_ref.at[b_offs[:, None], seg[None, :]], mask=m2d, other=0.0
            )

            fs = [plgpu.load(fac_ref.at[c, ms]) for c in range(K)]
            vs = [
                plgpu.load(
                    yp_ref.at[b_offs[:, None], fs[c][None, :]], mask=m2d, other=1.0
                )
                for c in range(K)
            ]

            prefs = [None] * K
            prefs[0] = gp
            for c in range(1, K):
                prefs[c] = prefs[c - 1] * vs[c - 1]

            suff = jnp.ones_like(gp)
            for c in range(K - 1, -1, -1):
                contrib = prefs[c] * suff
                mc = m2d & (fs[c][None, :] > 0)
                d_idx = jnp.maximum(fs[c] - 1, 0)
                plgpu.atomic_add(
                    gy_ref, (split_id, b_offs[:, None], d_idx[None, :]), contrib, mask=mc
                )
                suff = suff * vs[c]

        gy_part = jnp.zeros((n_split, B, D), dtype=dt)
        gy_part = pl.pallas_call(
            bwd_2d_kernel,
            out_shape=jax.ShapeDtypeStruct((n_split, B, D), dt),
            grid=(NT, grid_b),
            input_output_aliases={5: 0},
            backend="triton",
        )(
            y_pad,
            self.bwd_factors_j,
            self.bwd_seg_j,
            self.bwd_valid_j,
            gp_2d,
            gy_part,
        )
        return jnp.sum(gy_part, axis=0)

    def _build_callable(self):
        @custom_batching.custom_vmap
        def fwd_vmap(y_1d: jax.Array) -> jax.Array:
            return self.eval_2d_fwd(y_1d[None, :])[0]

        @fwd_vmap.def_vmap
        def _fwd_vmap_rule(axis_size, in_batched, y_b):
            (y_is_b,) = in_batched
            if not y_is_b:
                return fwd_vmap(y_b), False
            return self.eval_2d_fwd(y_b), True

        @custom_batching.custom_vmap
        def bwd_vmap(y_1d: jax.Array, gp_1d: jax.Array) -> jax.Array:
            return self.eval_2d_bwd(y_1d[None, :], gp_1d[None, :])[0]

        @bwd_vmap.def_vmap
        def _bwd_vmap_rule(axis_size, in_batched, y_b, gp_b):
            yb_flag, gpb_flag = in_batched
            if not yb_flag:
                y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
            if not gpb_flag:
                gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
            return self.eval_2d_bwd(y_b, gp_b), True

        @jax.custom_vjp
        def op(y_1d: jax.Array) -> jax.Array:
            return fwd_vmap(y_1d)

        op.defvjp(lambda y: (fwd_vmap(y), y), lambda y, gp: (bwd_vmap(y, gp),))
        return op

    def __call__(self, y: jax.Array) -> jax.Array:
        if y.ndim == 1:
            return self._call_1d(y)
        orig_batch = y.shape[:-1]
        B = math.prod(orig_batch)
        return jax.vmap(self._call_1d)(y.reshape(B, self.num_dist)).reshape(
            orig_batch + (self.num_orbits,)
        )


def build_xla_scatter_free_irred(
    exps_u8: np.ndarray,
    orb_lens: np.ndarray,
    max_deg: int,
    dtype: Any,
) -> Callable[[jax.Array], jax.Array]:
    """Gather-multiply forward (zero exp) + Euler BLAS matmul custom_jvp (zero scatter_add).

    Supports arbitrary batch dimensions, symbolic ONNX export shapes, jvp/jacfwd,
    vjp/grad, and higher-order Hessian differentiation.
    """
    factors = _extract_factors_fast(exps_u8, max_deg)
    factor_rows = tuple(
        jnp.asarray(factors[c], dtype=jnp.int32) for c in range(factors.shape[0])
    )
    E_irr = jnp.asarray(exps_u8, dtype=dtype)
    m_total = int(exps_u8.shape[0])
    n_orb = int(orb_lens.size)
    W_irr_mono = np.zeros((m_total, n_orb), dtype=np.float64)
    c0 = 0
    for slot, length in enumerate(orb_lens):
        W_irr_mono[c0 : c0 + int(length), slot] = 1.0
        c0 += int(length)
    W_irr_j = jnp.asarray(W_irr_mono, dtype=dtype)

    @jax.custom_jvp
    def eval_monos(y: jax.Array) -> jax.Array:
        batch_shape = y.shape[:-1]
        y_pad = jnp.concatenate(
            [jnp.ones(batch_shape + (1,), dtype=y.dtype), y], axis=-1
        )
        m = y_pad[..., factor_rows[0]]
        for f_row in factor_rows[1:]:
            m = m * y_pad[..., f_row]
        return m

    @eval_monos.defjvp
    def _eval_monos_jvp(primals, tangents):
        (y,) = primals
        (dy,) = tangents
        m = eval_monos(y)
        safe_y = jnp.where(y != 0.0, y, jnp.ones_like(y))
        rel_dy = jnp.where(y != 0.0, dy / safe_y, jnp.zeros_like(dy))
        E_cast = E_irr.astype(y.dtype) if E_irr.dtype != y.dtype else E_irr
        dm = m * _mm_hi(rel_dy, E_cast.T)
        return m, dm

    def eval_orbits(y: jax.Array) -> jax.Array:
        W_cast = W_irr_j.astype(y.dtype) if W_irr_j.dtype != y.dtype else W_irr_j
        return _mm_hi(eval_monos(y), W_cast)

    return eval_orbits


_PURE_LAX_FLAT_MAX_MONOS: int = 32_768


def build_pure_lax_chunked_irred(
    exps_u8: np.ndarray,
    orb_lens: np.ndarray,
    max_deg: int,
    dtype: Any,
    chunk_m: int = 4096,
) -> Callable[[jax.Array], jax.Array]:
    """Pure-LAX chunked scan fallback for higher-order AD (Hessian/jacfwd) and ONNX export
    on massive bases (> 8192 irreducible monomials) without allocating (B, M_irr).

    Bases with at most ``_PURE_LAX_FLAT_MAX_MONOS`` monomials skip the ``lax.scan`` chunk
    loop, the chunk padding and the unsorted ``segment_sum``: one flat gather-product and a
    sorted ``segment_sum`` (``flat_seg`` is non-decreasing by construction)."""
    m_total = int(exps_u8.shape[0])
    num_dist = int(exps_u8.shape[1])
    n_orb = int(orb_lens.size)
    max_deg = max(1, int(max_deg))

    if 0 < m_total <= _PURE_LAX_FLAT_MAX_MONOS:
        flat_fac = jnp.asarray(_extract_factors_fast(exps_u8, max_deg), dtype=jnp.int32)
        flat_seg = jnp.asarray(
            np.repeat(np.arange(n_orb, dtype=np.int32), orb_lens), dtype=jnp.int32
        )

        def eval_flat(y: jax.Array) -> jax.Array:
            dt = y.dtype
            batch_shape = y.shape[:-1]
            y_pad = jnp.concatenate([jnp.ones(batch_shape + (1,), dtype=dt), y], axis=-1)
            m = y_pad[..., flat_fac[0]]
            for c in range(1, max_deg):
                m = m * y_pad[..., flat_fac[c]]
            out_front = jax.ops.segment_sum(
                jnp.moveaxis(m, -1, 0),
                flat_seg,
                num_segments=n_orb,
                indices_are_sorted=True,
            )
            return jnp.moveaxis(out_front, 0, -1)

        return eval_flat

    n_chunks = max(1, (m_total + chunk_m - 1) // chunk_m)
    pad_m = n_chunks * chunk_m

    factors = _extract_factors_fast(exps_u8, max_deg)
    fac_pad = np.zeros((max_deg, pad_m), dtype=np.int32)
    seg_pad = np.full(pad_m, n_orb, dtype=np.int32)
    valid_pad = np.zeros(pad_m, dtype=np.bool_)
    if m_total > 0:
        fac_pad[:, :m_total] = factors
        seg_pad[:m_total] = np.repeat(np.arange(n_orb, dtype=np.int32), orb_lens)
        valid_pad[:m_total] = True

    fac_chunks = jnp.asarray(
        fac_pad.T.reshape(n_chunks, chunk_m, max_deg), dtype=jnp.int32
    )
    seg_chunks = jnp.asarray(seg_pad.reshape(n_chunks, chunk_m), dtype=jnp.int32)
    val_chunks = jnp.asarray(valid_pad.reshape(n_chunks, chunk_m), dtype=dtype)

    def _eval_scan_fwd_only(y: jax.Array) -> jax.Array:
        dt = y.dtype
        batch_shape = y.shape[:-1]
        y_pad = jnp.concatenate([jnp.ones(batch_shape + (1,), dtype=dt), y], axis=-1)

        def body(acc, item):
            f_blk, seg_blk, v_blk = item
            v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
            m = y_pad[..., f_blk[:, 0]] * v_cast
            for c in range(1, max_deg):
                m = m * y_pad[..., f_blk[:, c]]
            return acc.at[..., seg_blk].add(m), None

        acc0 = jnp.zeros(batch_shape + (n_orb + 1,), dtype=dt)
        out, _ = jax.lax.scan(body, acc0, (fac_chunks, seg_chunks, val_chunks))
        return out[..., :n_orb]

    @jax.custom_vjp
    def _eval_scan_export(y: jax.Array) -> jax.Array:
        return _eval_scan_fwd_only(y)

    def _eval_scan_export_fwd(y: jax.Array):
        return _eval_scan_fwd_only(y), y

    def _eval_scan_export_bwd(y: jax.Array, gp: jax.Array):
        # Forward-order scan over independent chunks so jax2onnx (which does not
        # support reverse=True scans in VJP) can export E+F on massive bases.
        dt = y.dtype
        batch_shape = y.shape[:-1]
        y_pad = jnp.concatenate([jnp.ones(batch_shape + (1,), dtype=dt), y], axis=-1)
        gp_pad = jnp.concatenate(
            [gp, jnp.zeros(batch_shape + (1,), dtype=dt)], axis=-1
        )

        def body_bwd(gy_pad_acc, item):
            f_blk, seg_blk, v_blk = item
            v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
            vs = [y_pad[..., f_blk[:, c]] for c in range(max_deg)]
            prefs = [None] * max_deg
            prefs[0] = gp_pad[..., seg_blk] * v_cast
            for c in range(1, max_deg):
                prefs[c] = prefs[c - 1] * vs[c - 1]
            suff = jnp.ones(batch_shape + (chunk_m,), dtype=dt)
            gy_acc = gy_pad_acc
            for c in range(max_deg - 1, -1, -1):
                contrib = prefs[c] * suff
                gy_acc = gy_acc.at[..., f_blk[:, c]].add(contrib)
                suff = suff * vs[c]
            return gy_acc, None

        gy0_pad = jnp.zeros(batch_shape + (num_dist + 1,), dtype=dt)
        gy_pad, _ = jax.lax.scan(
            body_bwd, gy0_pad, (fac_chunks, seg_chunks, val_chunks)
        )
        return (gy_pad[..., 1:],)

    _eval_scan_export.defvjp(_eval_scan_export_fwd, _eval_scan_export_bwd)

    def eval_fn(y: jax.Array) -> jax.Array:
        if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
            return _eval_scan_export(y)
        return _eval_scan_fwd_only(y)

    return eval_fn


def build_cpu_chunked_scan_irred(
    exps_u8: np.ndarray,
    orb_lens: np.ndarray,
    max_deg: int,
    dtype: Any,
    chunk_m: int = 4096,
    sparse_bwd: Optional[bool] = None,
) -> Callable[[jax.Array], jax.Array]:
    """Memory-bounded CPU evaluator for medium-to-massive irreducible bases.

    - B == 1: flat 1D gather-product + sorted segment_sum (zero scan/cast overhead).
    - B > 1: batch-last (CHUNK_M, B) SIMD segment_sum forward; backward uses
      BLAS GEMM for compact D (<= 128) and sparse SIMD prefix-suffix segment_sum
      for large D (> 128) to avoid >95% zero-multiply waste (< 50 MB RAM).
    """
    m_total = int(exps_u8.shape[0])
    n_orb = int(orb_lens.size)
    num_dist = int(exps_u8.shape[1])
    max_deg = max(1, int(max_deg))
    if chunk_m == 4096 and 0 < m_total <= 6144:
        chunk_m = m_total
    n_chunks = max(1, (m_total + chunk_m - 1) // chunk_m)
    pad_m = n_chunks * chunk_m
    use_sparse_bwd = (
        (num_dist > 36 * max_deg) if sparse_bwd is None else bool(sparse_bwd)
    )

    factors = _extract_factors_fast(exps_u8, max_deg)
    fac_pad = np.zeros((max_deg, pad_m), dtype=np.int32)
    seg_pad = np.full(pad_m, n_orb, dtype=np.int32)
    valid_pad = np.zeros(pad_m, dtype=np.bool_)
    if m_total > 0:
        fac_pad[:, :m_total] = factors
        seg_pad[:m_total] = np.repeat(np.arange(n_orb, dtype=np.int32), orb_lens)
        valid_pad[:m_total] = True

    fac_chunks = jnp.asarray(
        fac_pad.T.reshape(n_chunks, chunk_m, max_deg), dtype=jnp.int32
    )
    seg_chunks = jnp.asarray(seg_pad.reshape(n_chunks, chunk_m), dtype=jnp.int32)
    val_chunks = jnp.asarray(valid_pad.reshape(n_chunks, chunk_m), dtype=dtype)

    if not use_sparse_bwd:
        exp_pad = np.zeros((pad_m, num_dist), dtype=np.uint8)
        if m_total > 0:
            exp_pad[:m_total] = exps_u8
        exp_chunks = jnp.asarray(
            exp_pad.reshape(n_chunks, chunk_m, num_dist), dtype=np.uint8
        )
    else:
        exp_chunks = None

    flat_fac_rows = tuple(jnp.asarray(factors[c], dtype=jnp.int32) for c in range(max_deg))
    flat_seg_j = (
        jnp.asarray(np.repeat(np.arange(n_orb, dtype=np.int32), orb_lens), dtype=jnp.int32)
        if m_total > 0
        else jnp.zeros(0, dtype=jnp.int32)
    )

    def fwd_2d(y_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        if B == 1 and m_total <= 2_097_152:
            yp1 = jnp.concatenate([jnp.ones((1,), dtype=dt), y_2d[0]], axis=0)
            m1 = yp1[flat_fac_rows[0]]
            for f_r in flat_fac_rows[1:]:
                m1 = m1 * yp1[f_r]
            return jax.ops.segment_sum(
                m1, flat_seg_j, num_segments=n_orb, indices_are_sorted=True
            )[None, :]

        y_pad_T = jnp.concatenate([jnp.ones((1, B), dtype=dt), y_2d.T], axis=0)

        def body(acc_T, item):
            f_blk, seg_blk, v_blk = item
            v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
            m_T = y_pad_T[f_blk[:, 0]] * v_cast[:, None]
            for c in range(1, max_deg):
                m_T = m_T * y_pad_T[f_blk[:, c]]
            part_T = jax.ops.segment_sum(m_T, seg_blk, num_segments=n_orb + 1)
            return acc_T + part_T[:n_orb], None

        acc0 = jnp.zeros((n_orb, B), dtype=dt)
        out_T, _ = jax.lax.scan(body, acc0, (fac_chunks, seg_chunks, val_chunks))
        return out_T.T

    def bwd_2d(y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        if B == 1 and m_total <= 2_097_152:
            yp1 = jnp.concatenate([jnp.ones((1,), dtype=dt), y_2d[0]], axis=0)
            gp1 = gp_2d[0, flat_seg_j]
            vs = [yp1[f_r] for f_r in flat_fac_rows]
            prefs = [None] * max_deg
            prefs[0] = gp1
            for c in range(1, max_deg):
                prefs[c] = prefs[c - 1] * vs[c - 1]
            suff = jnp.ones_like(gp1)
            gy_pad = jnp.zeros(num_dist + 1, dtype=dt)
            for c in range(max_deg - 1, -1, -1):
                contrib = prefs[c] * suff
                gy_pad = gy_pad + jax.ops.segment_sum(
                    contrib, flat_fac_rows[c], num_segments=num_dist + 1
                )
                suff = suff * vs[c]
            return gy_pad[1:][None, :]

        y_pad_T = jnp.concatenate([jnp.ones((1, B), dtype=dt), y_2d.T], axis=0)
        gp_pad_T = jnp.concatenate([gp_2d.T, jnp.zeros((1, B), dtype=dt)], axis=0)

        if use_sparse_bwd:
            def body_sparse(gy_pad_acc, item):
                f_blk, seg_blk, v_blk = item
                v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
                vs = [y_pad_T[f_blk[:, c]] for c in range(max_deg)]
                prefs = [None] * max_deg
                prefs[0] = gp_pad_T[seg_blk] * v_cast[:, None]
                for c in range(1, max_deg):
                    prefs[c] = prefs[c - 1] * vs[c - 1]
                suff = jnp.ones((chunk_m, B), dtype=dt)
                gy_acc = gy_pad_acc
                for c in range(max_deg - 1, -1, -1):
                    contrib = prefs[c] * suff
                    gy_acc = gy_acc + jax.ops.segment_sum(
                        contrib, f_blk[:, c], num_segments=num_dist + 1
                    )
                    suff = suff * vs[c]
                return gy_acc, None

            gy0_pad = jnp.zeros((num_dist + 1, B), dtype=dt)
            gy_pad, _ = jax.lax.scan(
                body_sparse, gy0_pad, (fac_chunks, seg_chunks, val_chunks)
            )
            return gy_pad[1:].T

        def body(gy_T_acc, item):
            f_blk, seg_blk, v_blk, e_blk = item
            v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
            m_T = y_pad_T[f_blk[:, 0]] * v_cast[:, None]
            for c in range(1, max_deg):
                m_T = m_T * y_pad_T[f_blk[:, c]]
            gm_T = gp_pad_T[seg_blk] * m_T
            return gy_T_acc + _mm_hi(e_blk.astype(dt).T, gm_T), None

        gy0_T = jnp.zeros((num_dist, B), dtype=dt)
        gy_y_T, _ = jax.lax.scan(
            body, gy0_T, (fac_chunks, seg_chunks, val_chunks, exp_chunks)
        )
        safe_y = jnp.where(y_2d != 0.0, y_2d, jnp.ones_like(y_2d))
        return jnp.where(y_2d != 0.0, gy_y_T.T / safe_y, jnp.zeros_like(y_2d))

    @custom_batching.custom_vmap
    def fwd_1d(y_1d: jax.Array) -> jax.Array:
        return fwd_2d(y_1d[None, :])[0]

    @fwd_1d.def_vmap
    def _fwd_vmap(axis_size, in_b, y_b):
        if not in_b[0]:
            return fwd_1d(y_b), False
        return fwd_2d(y_b), True

    @custom_batching.custom_vmap
    def bwd_1d(y_1d: jax.Array, gp_1d: jax.Array) -> jax.Array:
        return bwd_2d(y_1d[None, :], gp_1d[None, :])[0]

    @bwd_1d.def_vmap
    def _bwd_vmap(axis_size, in_b, y_b, gp_b):
        if not in_b[0]:
            y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
        if not in_b[1]:
            gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
        return bwd_2d(y_b, gp_b), True

    @jax.custom_vjp
    def op(y_1d: jax.Array) -> jax.Array:
        return fwd_1d(y_1d)

    op.defvjp(lambda y: (fwd_1d(y), y), lambda y, gp: (bwd_1d(y, gp),))

    def call_any(y: jax.Array) -> jax.Array:
        if y.ndim == 1:
            return op(y)
        orig_batch = y.shape[:-1]
        B = math.prod(orig_batch)
        return jax.vmap(op)(y.reshape(B, num_dist)).reshape(orig_batch + (n_orb,))

    return call_any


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


def _build_gpu_adaptive_star_chord(
    sc_fn: Callable[[jax.Array], jax.Array],
    small_eval: Any,
    min_sc_batch: int = 64,
) -> Callable[[jax.Array], jax.Array]:
    """Use fused single-launch Pallas kernels for small batches (< min_sc_batch)
    and O(N^3) Star-Chord contractions for medium/large batches on GPU."""

    @custom_batching.custom_vmap
    def fwd_vmap(y_1d: jax.Array) -> jax.Array:
        return small_eval.eval_2d_fwd(y_1d[None, :])[0]

    @fwd_vmap.def_vmap
    def _fwd_vmap_rule(axis_size, in_batched, y_b):
        (y_is_b,) = in_batched
        if not y_is_b:
            return fwd_vmap(y_b), False
        if isinstance(axis_size, int) and axis_size < min_sc_batch:
            return small_eval.eval_2d_fwd(y_b), True
        return sc_fn(y_b), True

    @custom_batching.custom_vmap
    def bwd_vmap(y_1d: jax.Array, gp_1d: jax.Array) -> jax.Array:
        return small_eval.eval_2d_bwd(y_1d[None, :], gp_1d[None, :])[0]

    @bwd_vmap.def_vmap
    def _bwd_vmap_rule(axis_size, in_batched, y_b, gp_b):
        yb_flag, gpb_flag = in_batched
        if not yb_flag:
            y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
        if not gpb_flag:
            gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
        if isinstance(axis_size, int) and axis_size < min_sc_batch:
            return small_eval.eval_2d_bwd(y_b, gp_b), True
        _, vjp_fn = jax.vjp(sc_fn, y_b)
        return vjp_fn(gp_b)[0], True

    @jax.custom_vjp
    def op_1d(y_1d: jax.Array) -> jax.Array:
        return fwd_vmap(y_1d)

    op_1d.defvjp(lambda y: (fwd_vmap(y), y), lambda y, gp: (bwd_vmap(y, gp),))

    def _call(y: jax.Array) -> jax.Array:
        if y.ndim == 1:
            return op_1d(y)
        orig_batch = y.shape[:-1]
        if all(isinstance(d, int) for d in orig_batch):
            B = math.prod(orig_batch)
            if B < min_sc_batch:
                return small_eval(y)
        return sc_fn(y)

    return _call


class CompiledBasisPlan:
    """Algebraic Invariant-Ring + Adaptive Star-Chord/Pallas/XLA/SIMD-Scan Execution Engine."""

    _STAR_CHORD_MIN_MONOS: int = 20_000
    _PURE_LAX_STAR_CHORD_MIN_MONOS: int = 1_024
    _GPU_STAR_CHORD_MIN_BATCH: int = 64

    def __init__(
        self,
        basis_set: InvariantBasis,
        alpha: float = 1.0,
        decay_kernel: str = "morse",
        dtype: Any = jnp.float64,
        min_saved_monos: int = 256,
    ) -> None:
        raw_flat_u8, raw_orbit_len = _validate_nested_basis(basis_set)
        self._init_from_flat(
            raw_flat_u8, raw_orbit_len, alpha, decay_kernel, dtype, min_saved_monos
        )

    @classmethod
    def from_flat(
        cls,
        basis_matrix: Any,
        poly_seg_ids: Any,
        alpha: float = 1.0,
        decay_kernel: str = "morse",
        dtype: Any = jnp.float64,
        min_saved_monos: int = 256,
        *,
        _prevalidated: bool = False,
    ) -> "CompiledBasisPlan":
        """Build a plan from a flat ``(B, s)`` basis, skipping the nested-list flattening.

        Arguments:
            basis_matrix: ``(M, D)`` integer exponent matrix ``B`` with values in
                ``[0, 255]`` and ``D = N * (N - 1) / 2``.
            poly_seg_ids: ``(M,)`` non-decreasing integer segment ids ``s`` covering
                ``0 .. P - 1`` contiguously (rows of polynomial ``p`` are contiguous).
            alpha, decay_kernel, dtype, min_saved_monos: same as ``__init__``.
        """
        if _prevalidated:
            B, seg = basis_matrix, poly_seg_ids
        else:
            B, seg = _validate_flat_basis(basis_matrix, poly_seg_ids)
        # s is validated non-decreasing and contiguous over 0 .. P - 1, so the
        # segment counts ARE the orbit lengths (rows of polynomial p are contiguous).
        orbit_len = (
            np.bincount(seg, minlength=int(seg.max()) + 1).astype(np.int32)
            if seg.size
            else np.zeros(0, dtype=np.int32)
        )
        plan = cls.__new__(cls)
        plan._init_from_flat(B, orbit_len, alpha, decay_kernel, dtype, min_saved_monos)
        return plan

    def _init_from_flat(
        self,
        raw_flat_u8: np.ndarray,
        raw_orbit_len: np.ndarray,
        alpha: float,
        decay_kernel: str,
        dtype: Any,
        min_saved_monos: int,
    ) -> None:
        """Shared initialisation from ``(raw_flat_u8, raw_orbit_len)``.

        ``raw_flat_u8`` is ``(M, D)`` uint8 and ``raw_orbit_len`` ``(P,)`` int32
        with ``raw_orbit_len.sum() == M``; both must already be validated.
        """
        alpha_val = _validate_alpha(alpha)
        self.alpha = alpha_val
        self.inv_neg_alpha = -1.0 / alpha_val
        self.ln_alpha = math.log(alpha_val)
        self.decay_kernel = decay_kernel
        self.dtype = dtype

        raw_num_poly = int(raw_orbit_len.shape[0])
        num_dist = int(raw_flat_u8.shape[1])
        num_atoms = (1 + math.isqrt(1 + 8 * num_dist)) // 2
        self.raw_num_poly = raw_num_poly
        self.num_dist = num_dist
        self.num_atoms = num_atoms

        num_flat_mono = int(raw_flat_u8.shape[0])
        raw_mono_degs = raw_flat_u8.sum(axis=1, dtype=np.int32)
        max_deg = int(raw_mono_degs.max()) if raw_mono_degs.size else 0

        self.raw_orbit_len = raw_orbit_len
        self.raw_flat_u8 = raw_flat_u8
        # Lazily computed SHA-256 of the raw basis; None until save()/from_file() asks.
        self._basis_fingerprint: Optional[str] = None
        self.basis_info = BasisInfo(
            num_atoms=num_atoms,
            num_flat_mono=num_flat_mono,
            num_poly=raw_num_poly,
            max_degree=max_deg,
        )

        idx_i_np, idx_j_np = np.triu_indices(num_atoms, k=1)
        self.idx_i = jnp.asarray(idx_i_np, dtype=jnp.int32)
        self.idx_j = jnp.asarray(idx_j_np, dtype=jnp.int32)

        s_inc = np.zeros((num_atoms, num_dist), dtype=np.float64)
        if num_dist > 0:
            s_inc[idx_i_np, np.arange(num_dist)] = 1.0
            s_inc[idx_j_np, np.arange(num_dist)] = -1.0
        self.S_inc = jnp.asarray(s_inc, dtype=dtype)

        self.platform = jax.devices()[0].platform

        # Pre-store compact row-major (M, D) uint8 arrays on GPU for single-wave
        # 1-pass evaluation (coalesced aligned cuBLAS SGEMM E @ u.T without odd-M
        # stride misalignment, <= 100 MB even at M = 350k).
        if self.platform == "gpu" and 0 < num_flat_mono <= 400_000:
            self._gpu_1wave_E_u8 = jnp.asarray(raw_flat_u8, dtype=jnp.uint8)
            self._gpu_1wave_seg = jnp.asarray(
                np.repeat(np.arange(raw_num_poly, dtype=np.int32), raw_orbit_len),
                dtype=jnp.int32,
            )
        else:
            self._gpu_1wave_E_u8 = None
            self._gpu_1wave_seg = None

        # Tiny FP64 bases (M <= 20_000, <= 10 MB in float64): keep the exponent
        # matrix already cast to float64 so B = 1 evaluation skips the runtime
        # uint8 -> float64 conversion kernel.  (In FP32 we intentionally keep
        # uint8 on-the-fly cast so default matmul precision on Tensor Core GPUs
        # does not silently downgrade integer exponents to 10-bit TF32.)
        self._gpu_1wave_E_dtype = (
            jnp.asarray(raw_flat_u8, dtype=dtype)
            if (
                self._gpu_1wave_E_u8 is not None
                and 0 < num_flat_mono <= 20_000
                and jnp.dtype(dtype) == jnp.float64
            )
            else None
        )

        raw_offsets = np.zeros(raw_num_poly + 1, dtype=np.int32)
        np.cumsum(raw_orbit_len, out=raw_offsets[1:])

        # Deduplicate identical orbits cleanly (e.g. FI_A4B.json.gz has 32 -> 19 unique orbits)
        rng_h = np.random.default_rng(0x504950)
        h_vec = rng_h.integers(
            1,
            max(2, (1 << 61) // max(1, (max_deg + 1) * max(1, num_dist))),
            size=num_dist,
            dtype=np.int64,
        )
        raw_hashes = (
            _hash_u8_matvec(raw_flat_u8, h_vec)
            if num_dist > 0
            else np.zeros(num_flat_mono, dtype=np.int64)
        )
        orb_sig_map: dict[tuple[int, int], int] = {}
        uniq_indices: list[int] = []
        raw_to_uniq = np.empty(raw_num_poly, dtype=np.int32)
        has_dup_orbits = False
        for k in range(raw_num_poly):
            s0, s1 = int(raw_offsets[k]), int(raw_offsets[k + 1])
            oh = raw_hashes[s0:s1]
            sig = (s1 - s0, int(oh.sum()))
            cand = orb_sig_map.get(sig)
            if cand is not None:
                c0, c1 = int(raw_offsets[cand]), int(raw_offsets[cand + 1])
                oc = raw_hashes[c0:c1]
                ord_c, ord_k = np.argsort(oc), np.argsort(oh)
                if np.array_equal(oc[ord_c], oh[ord_k]) and np.array_equal(
                    raw_flat_u8[c0:c1][ord_c], raw_flat_u8[s0:s1][ord_k]
                ):
                    raw_to_uniq[k] = raw_to_uniq[cand]
                    has_dup_orbits = True
                    continue
            uid = len(uniq_indices)
            uniq_indices.append(k)
            orb_sig_map[sig] = k
            raw_to_uniq[k] = uid

        self.has_dup_orbits = has_dup_orbits
        if has_dup_orbits:
            num_poly = len(uniq_indices)
            orbit_len = raw_orbit_len[uniq_indices]
            slices = [
                raw_flat_u8[raw_offsets[k] : raw_offsets[k + 1]] for k in uniq_indices
            ]
            flat_u8 = (
                np.vstack(slices) if slices else np.zeros((0, num_dist), dtype=np.uint8)
            )
            orb_offsets = np.zeros(num_poly + 1, dtype=np.int32)
            np.cumsum(orbit_len, out=orb_offsets[1:])
            mono_degs = flat_u8.sum(axis=1, dtype=np.int32)
        else:
            num_poly = raw_num_poly
            orbit_len = raw_orbit_len
            flat_u8 = raw_flat_u8
            orb_offsets = raw_offsets
            mono_degs = raw_mono_degs

        self.num_poly = num_poly
        # Deduplicated basis kept for the lazy Star-Chord compile in eval_irred_pure_fn.
        self._dedup_flat_u8 = flat_u8
        self._dedup_orbit_len = orbit_len
        orbit_deg = (
            mono_degs[orb_offsets[:-1]].astype(np.int32)
            if num_poly
            else np.zeros(0, dtype=np.int32)
        )
        is_homogeneous = bool(
            np.array_equal(mono_degs, np.repeat(orbit_deg, orbit_len))
        )

        by_deg: dict[int, list[int]] = collections.defaultdict(list)
        for k in range(num_poly):
            by_deg[int(orbit_deg[k])].append(k)

        irred_by_deg: dict[int, list[int]] = {}
        deg_plans = []

        if (
            is_homogeneous
            and max_deg >= 2
            and num_dist > 0
            and flat_u8.shape[0] >= min_saved_monos * 2
        ):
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

            if unique_ok:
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
                    if total_deg_monos <= n_t or n_t > _MAX_RING_TARGETS:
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
                        > _MAX_RING_MATRIX_BYTES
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

                    sel_r, sol_c, irr_c = _select_pivots_sparse(M, t_lens)
                    saved_monos = int(t_lens[sol_c].sum()) if sol_c.size else 0
                    if (
                        sol_c.size == 0
                        or saved_monos < min_saved_monos
                        # Solving with n right-hand sides costs about 2*n**3/3.
                        or 2 * int(sol_c.size) ** 3 > 3 * _MAX_RING_SOLVE_FLOPS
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
                    if not _ring_step_is_profitable(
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
            else:
                irred_by_deg = dict(by_deg)
        else:
            irred_by_deg = dict(by_deg)

        deg0_orbits = irred_by_deg.get(0, []) if is_homogeneous else []
        deg1_orbits = irred_by_deg.get(1, []) if is_homogeneous else []
        handled_01 = set(deg0_orbits) | set(deg1_orbits)
        irred_higher = [
            k
            for d in sorted(irred_by_deg.keys())
            for k in irred_by_deg[d]
            if k not in handled_01
        ]

        self.has_irred_higher = len(irred_higher) > 0
        self.m_irr_total = 0
        self.n_irr_orbits = len(irred_higher)
        self.star_chord_plan: Optional[StarChordPlan] = None
        self.m_sc_saved = 0
        self._sc_slots_j: Optional[jax.Array] = None
        self._rem_slots_j: Optional[jax.Array] = None
        self._sc_rem_fn: Optional[Callable[[jax.Array], jax.Array]] = None
        self._sc_rem_pure_fn: Optional[Callable[[jax.Array], jax.Array]] = None
        self._sc_gpu_pallas_small: Optional[Callable[[jax.Array], jax.Array]] = None
        self._eval_irred_pure_fn_cache: Optional[Callable[[jax.Array], jax.Array]] = None
        self._irr_pure_build_args: Optional[Tuple[Any, ...]] = None
        if self.has_irred_higher:
            irr_orb_lens = np.array(
                [orbit_len[k] for k in irred_higher], dtype=np.int32
            )
            self.m_irr_total = int(irr_orb_lens.sum())
            irr_slices = [
                flat_u8[orb_offsets[k] : orb_offsets[k + 1]] for k in irred_higher
            ]
            irr_exps_u8 = np.vstack(irr_slices)
            max_irr_deg = max(1, int(irr_exps_u8.sum(axis=1).max()))

            def _build_irred_fallback(
                exps_u8: np.ndarray, orb_lens: np.ndarray, max_d: int
            ):
                m_tot = int(orb_lens.sum())
                n_orb = int(orb_lens.size)
                if self.platform == "gpu" and _pallas_triton_supported(self.platform) and m_tot > 4096:
                    fn = PallasOrbitEvaluator(
                        exps_u8, orb_lens, max_d, num_dist, dtype
                    )
                    return "pallas", fn, None, (exps_u8, orb_lens, max_d, m_tot)
                if m_tot > 8192 or (m_tot * n_orb > 200_000):
                    fn = build_cpu_chunked_scan_irred(
                        exps_u8, orb_lens, max_d, dtype
                    )
                    return "cpu_scan", fn, None, (exps_u8, orb_lens, max_d, m_tot)
                fn = build_xla_scatter_free_irred(exps_u8, orb_lens, max_d, dtype)
                return "xla", fn, fn, None

            min_sc_monos = int(self._STAR_CHORD_MIN_MONOS)
            sc_plan = (
                compile_star_chord_irred(
                    flat_u8, orbit_len, irr_exps_u8, irr_orb_lens, dtype=dtype
                )
                if (
                    self.m_irr_total >= min_sc_monos
                    # Contractions exploit permutation compression.  A
                    # singleton-only or low-compression remainder cannot
                    # amortize contraction setup or a dense readout matrix.
                    and bool(np.any(irr_orb_lens > 1))
                    and _star_chord_compression_is_profitable(
                        self.m_irr_total, self.n_irr_orbits
                    )
                )
                else None
            )

            if sc_plan is not None and sc_plan.n_rem == 0:
                self.star_chord_plan = sc_plan
                self.m_sc_saved = sc_plan.saved_monos
                self._sc_slots_j = jnp.asarray(sc_plan.sc_slots, dtype=jnp.int32)
                self.chosen_irred_backend = "star_chord"
                self._eval_irred_pure_fn_cache = sc_plan.eval_fn
                if (
                    self.platform == "gpu"
                    and _pallas_triton_supported(self.platform)
                    and self.m_irr_total > 4096
                ):
                    pallas_small = PallasOrbitEvaluator(
                        irr_exps_u8, irr_orb_lens, max_irr_deg, num_dist, dtype
                    )
                    self._sc_gpu_pallas_small = pallas_small
                    self.eval_irred_fn = _build_gpu_adaptive_star_chord(
                        sc_plan.eval_fn,
                        pallas_small,
                        min_sc_batch=int(self._GPU_STAR_CHORD_MIN_BATCH),
                    )
                else:
                    self.eval_irred_fn = sc_plan.eval_fn
            elif (
                sc_plan is not None
                and sc_plan.n_rem > 0
                and sc_plan.saved_monos >= min_sc_monos
            ):
                self.star_chord_plan = sc_plan
                self.m_sc_saved = sc_plan.saved_monos
                self._sc_slots_j = jnp.asarray(sc_plan.sc_slots, dtype=jnp.int32)
                self._rem_slots_j = jnp.asarray(sc_plan.rem_slots, dtype=jnp.int32)
                rem_exps_u8 = irr_exps_u8[sc_plan.rem_rows]
                rem_orb_lens = irr_orb_lens[sc_plan.rem_slots]
                rem_max_deg = max(1, int(rem_exps_u8.sum(axis=1).max()))
                rem_backend, rem_fn, rem_pure_fn, rem_pure_args = _build_irred_fallback(
                    rem_exps_u8, rem_orb_lens, rem_max_deg
                )
                self._sc_rem_fn = rem_fn
                self._sc_rem_pure_fn = rem_pure_fn
                stitch_j = jnp.asarray(sc_plan.stitch_perm, dtype=jnp.int32)
                sc_fn = sc_plan.eval_fn

                def _stitch(fn_rem: Callable[[jax.Array], jax.Array]):
                    def _eval(y: jax.Array) -> jax.Array:
                        return jnp.concatenate([sc_fn(y), fn_rem(y)], axis=-1)[..., stitch_j]

                    return _eval

                self.chosen_irred_backend = f"star_chord+{rem_backend}"
                self.eval_irred_fn = _stitch(rem_fn)
                if rem_pure_fn is not None:
                    self._eval_irred_pure_fn_cache = self.eval_irred_fn
                else:
                    # Defer pure-LAX remainder construction until Hessian/jacfwd/ONNX requests it
                    self._irr_pure_build_args = (
                        rem_backend,
                        rem_pure_args,
                        sc_fn,
                        stitch_j,
                    )
            else:
                backend, fn, pure_fn, pure_args = _build_irred_fallback(
                    irr_exps_u8, irr_orb_lens, max_irr_deg
                )
                self.chosen_irred_backend = backend
                self.eval_irred_fn = fn
                if pure_fn is not None:
                    self._eval_irred_pure_fn_cache = pure_fn
                else:
                    # Defer pure-LAX fallback construction until Hessian/jacfwd/ONNX actually requests it
                    self._irr_pure_build_args = (backend, pure_args, None, None)
        else:
            self.chosen_irred_backend = "none"
            self.eval_irred_fn = None

        k_to_irr_slot = {k: slot for slot, k in enumerate(irred_higher)}

        running_order: list[int] = []
        self.n_deg0 = len(deg0_orbits)
        if deg0_orbits:
            self.deg0_vec = jnp.asarray(
                [float(orbit_len[k]) for k in deg0_orbits], dtype=dtype
            )
            running_order.extend(deg0_orbits)
        else:
            self.deg0_vec = None

        self.n_deg1 = len(deg1_orbits)
        if deg1_orbits:
            W_deg1 = np.zeros((num_dist, len(deg1_orbits)), dtype=np.float64)
            for col, k in enumerate(deg1_orbits):
                orb_e = flat_u8[orb_offsets[k] : orb_offsets[k + 1]]
                np.add.at(W_deg1[:, col], np.argmax(orb_e, axis=1), 1.0)
            self.W_deg1 = jnp.asarray(W_deg1, dtype=dtype)
            running_order.extend(deg1_orbits)
        else:
            self.W_deg1 = None

        if irred_higher:
            running_order.extend(irred_higher)

        g_to_run = {k: idx for idx, k in enumerate(running_order)}
        compiled_steps = []
        for _, i_arr, j_arr, W_prod, W_irr, irr_g, sol_g in deg_plans:
            ri = jnp.asarray([g_to_run[int(i)] for i in i_arr], dtype=jnp.int32)
            rj = jnp.asarray([g_to_run[int(j)] for j in j_arr], dtype=jnp.int32)
            Wp_j = jnp.asarray(W_prod, dtype=dtype)
            if irr_g and np.any(W_irr != 0.0):
                irr_slots = jnp.asarray(
                    [k_to_irr_slot[k] for k in irr_g], dtype=jnp.int32
                )
                irr_run_idx = jnp.asarray(
                    [g_to_run[k] for k in irr_g], dtype=jnp.int32
                )
                Wi_j = jnp.asarray(W_irr, dtype=dtype)
            else:
                irr_slots = None
                irr_run_idx = None
                Wi_j = None
            compiled_steps.append((ri, rj, irr_slots, irr_run_idx, Wp_j, Wi_j))
            for k in sol_g:
                g_to_run[k] = len(running_order)
                running_order.append(k)

        self.compiled_steps = compiled_steps
        self.is_pure_irred_identity = (
            len(compiled_steps) == 0
            and self.n_deg0 == 0
            and self.n_deg1 == 0
            and not has_dup_orbits
            and running_order == list(range(num_poly))
        )
        uniq_to_run = np.asarray(
            [g_to_run[k] for k in range(num_poly)], dtype=np.int32
        )
        if has_dup_orbits:
            self.final_perm = jnp.asarray(uniq_to_run[raw_to_uniq], dtype=jnp.int32)
            self.raw_to_uniq_j = jnp.asarray(raw_to_uniq, dtype=jnp.int32)
        else:
            self.final_perm = jnp.asarray(uniq_to_run, dtype=jnp.int32)
            self.raw_to_uniq_j = None
        self.run_to_uniq = jnp.asarray(running_order, dtype=jnp.int32)

    def basis_fingerprint(self) -> str:
        """Hex SHA-256 digest of the raw flat basis, computed once and cached.

        Covers the ``(M, D)`` shape, the polynomial count, the uint8 exponent
        matrix and the int32 orbit lengths, so any change to the basis content
        or ordering produces a different digest.  ``Init`` pays nothing until
        ``save()`` / ``from_file()`` requests it.
        """
        if self._basis_fingerprint is None:
            h = hashlib.sha256()
            h.update(
                f"{self.raw_flat_u8.shape[0]}:{self.raw_flat_u8.shape[1]}:"
                f"{self.raw_orbit_len.shape[0]}|".encode("ascii")
            )
            h.update(np.ascontiguousarray(self.raw_flat_u8, dtype=np.uint8).tobytes())
            h.update(np.ascontiguousarray(self.raw_orbit_len, dtype=np.int32).tobytes())
            self._basis_fingerprint = h.hexdigest()
        return self._basis_fingerprint

    # ------------------------------------------------------------------
    # Coordinate -> y / u transformations
    # ------------------------------------------------------------------
    def coords_to_y(self, xyz: jax.Array) -> jax.Array:
        diff = xyz[..., self.idx_i, :] - xyz[..., self.idx_j, :]
        r = jnp.linalg.norm(diff, axis=-1)
        if self.decay_kernel == "morse":
            return jnp.exp(r * jnp.asarray(self.inv_neg_alpha, dtype=r.dtype))
        return jnp.asarray(self.alpha, dtype=r.dtype) / r

    def _r_to_u(self, r: jax.Array) -> jax.Array:
        if self.decay_kernel == "morse":
            return r * jnp.asarray(self.inv_neg_alpha, dtype=r.dtype)
        return jnp.asarray(self.ln_alpha, dtype=r.dtype) - jnp.log(r)

    @property
    def eval_irred_pure_fn(self) -> Optional[Callable[[jax.Array], jax.Array]]:
        """Lazily built pure-LAX irreducible evaluator for Hessian / jacfwd / ONNX export."""
        if self._eval_irred_pure_fn_cache is None and self._irr_pure_build_args is not None:
            with jax.ensure_compile_time_eval():
                rem_backend, (exps_u8, orb_lens, max_deg, m_tot), sc_fn, stitch_j = (
                    self._irr_pure_build_args
                )

                def _build_rem_pure(
                    rem_b: str, rem_exps: np.ndarray, rem_lens: np.ndarray, rem_max_d: int
                ) -> Callable[[jax.Array], jax.Array]:
                    rem_m = int(rem_lens.sum())
                    if rem_b == "pallas" and rem_m <= 8192:
                        return build_xla_scatter_free_irred(
                            rem_exps, rem_lens, rem_max_d, self.dtype
                        )
                    return build_pure_lax_chunked_irred(
                        rem_exps, rem_lens, rem_max_d, self.dtype
                    )

                # None until a remainder evaluator is built; an eager hybrid arrives with sc_fn set.
                rem_pure = None
                if (
                    sc_fn is None
                    and m_tot >= int(self._PURE_LAX_STAR_CHORD_MIN_MONOS)
                    and bool(np.any(orb_lens > 1))
                    and _star_chord_compression_is_profitable(m_tot, int(orb_lens.size))
                ):
                    # Small CPU / non-Star-Chord bases skip the eager compile at __init__ but
                    # still gain pure 2D BLAS contractions for Hessian / jacfwd / ONNX.
                    lazy_sc = compile_star_chord_irred(
                        self._dedup_flat_u8,
                        self._dedup_orbit_len,
                        exps_u8,
                        orb_lens,
                        dtype=self.dtype,
                    )
                    if lazy_sc is not None and lazy_sc.n_rem == 0:
                        self._eval_irred_pure_fn_cache = lazy_sc.eval_fn
                        return self._eval_irred_pure_fn_cache
                    if (
                        lazy_sc is not None
                        and lazy_sc.n_rem > 0
                        and lazy_sc.saved_monos
                        >= max(int(self._PURE_LAX_STAR_CHORD_MIN_MONOS), m_tot // 2)
                    ):
                        rem_exps = exps_u8[lazy_sc.rem_rows]
                        rem_lens = orb_lens[lazy_sc.rem_slots]
                        rem_max_d = max(1, int(rem_exps.sum(axis=1).max()))
                        rem_pure = _build_rem_pure(rem_backend, rem_exps, rem_lens, rem_max_d)
                        sc_fn = lazy_sc.eval_fn
                        stitch_j = jnp.asarray(lazy_sc.stitch_perm, dtype=jnp.int32)

                if rem_pure is None:
                    rem_pure = _build_rem_pure(rem_backend, exps_u8, orb_lens, max_deg)
                if sc_fn is not None:
                    if self.star_chord_plan is not None:
                        self._sc_rem_pure_fn = rem_pure

                    def _stitched_pure(y: jax.Array) -> jax.Array:
                        return jnp.concatenate([sc_fn(y), rem_pure(y)], axis=-1)[..., stitch_j]

                    self._eval_irred_pure_fn_cache = _stitched_pure
                else:
                    self._eval_irred_pure_fn_cache = rem_pure
        return self._eval_irred_pure_fn_cache

    @eval_irred_pure_fn.setter
    def eval_irred_pure_fn(self, fn: Optional[Callable[[jax.Array], jax.Array]]) -> None:
        self._eval_irred_pure_fn_cache = fn
        if fn is not None:
            self._irr_pure_build_args = None

    @property
    def _gpu_1wave_E_T(self) -> Optional[jax.Array]:
        """Backward-compatible transposed view (or None when 1-wave is disabled)."""
        if self._gpu_1wave_E_u8 is None:
            return None
        return self._gpu_1wave_E_u8.T

    def _get_gpu_1wave_E(self, dt: Any) -> jax.Array:
        """Exponent matrix of the GPU 1-wave path in floating dtype ``dt``.

        Tiny bases keep a pre-cast copy in the plan's own dtype, which is
        returned as is (no runtime ``uint8 -> float`` conversion).  Every
        other case -- larger bases, or a ``dt`` different from the plan dtype
        -- casts the uint8 matrix on demand.  The result is identical either way.
        """
        cached = self._gpu_1wave_E_dtype
        if cached is not None and cached.dtype == jnp.dtype(dt):
            return cached
        return self._gpu_1wave_E_u8.astype(dt)

    def _should_use_gpu_1wave(self, batch_size: int, dt: Any) -> bool:
        """Return True when single-wave 1-pass evaluation beats multi-kernel/Pallas launch on GPU."""
        if self._gpu_1wave_E_u8 is None or self.chosen_irred_backend == "star_chord":
            return False
        m = self.basis_info.num_flat_mono
        low_compression = self.m_irr_total >= (m // 2)
        if jnp.dtype(dt) == jnp.float32:
            if low_compression:
                if batch_size < 32:
                    return m <= 25_000
                return batch_size <= 512 and batch_size * m <= 100_000_000
            return len(self.compiled_steps) > 0 and batch_size * m < 6_000_000
        if low_compression:
            return m <= 25_000 and batch_size * m < 1_000_000
        return len(self.compiled_steps) > 0 and batch_size * m < 1_000_000

    def _should_use_gpu_1wave_hessian(self, dt: Any) -> bool:
        """Return True when the B = 1 analytical Hessian is fastest on the 1-wave path.

        Routing only; ``Init`` / ``Desc`` / ``E`` / ``E+F`` keep using
        ``_should_use_gpu_1wave`` / ``_should_use_gpu_1wave_desc``.
        """
        if self._gpu_1wave_E_u8 is None:
            return False
        m = self.basis_info.num_flat_mono
        n_cols = min(3 * self.num_atoms, self.num_dist)
        is_f32 = jnp.dtype(dt) == jnp.float32
        if self.chosen_irred_backend == "star_chord":
            # A single small FP32 GEMM beats ~30 Star-Chord launches; FP64 and
            # large bases keep the Star-Chord win.
            return is_f32 and n_cols * m * self.num_dist <= 500_000_000
        if self.chosen_irred_backend == "xla":
            return self._should_use_gpu_1wave(1, dt)
        # Pallas / hybrid backends would otherwise run lax.scan under jax.hessian.
        return n_cols * m * (4 if is_f32 else 8) <= 512_000_000

    def _should_use_gpu_1wave_desc(self, batch_size: int) -> bool:
        """Return True when small-batch GPU descriptor evaluation beats Pallas launch latency."""
        if self._gpu_1wave_E_u8 is None or self.chosen_irred_backend == "star_chord":
            return False
        m = self.basis_info.num_flat_mono
        return (
            m <= 25_000
            and self.m_irr_total >= (m // 2)
            and batch_size * m <= 800_000
        )

    # ------------------------------------------------------------------
    # Core Invariant-Ring evaluation & top-degree readout folding
    # ------------------------------------------------------------------
    def _eval_core(self, y: jax.Array, pure_lax: bool = False):
        use_pure = pure_lax or is_export_or_symbolic_tracing(y)
        # Also fall back to pure-LAX JVP-capable evaluator if a forward-mode
        # JVPTracer is present (including inside BatchTracer for jacfwd(vmap)).
        if (
            not use_pure
            and self.chosen_irred_backend not in ("xla", "star_chord+xla")
            and has_jvp_tracer(y)
        ):
            use_pure = True

        irred_fn = self.eval_irred_pure_fn if use_pure else self.eval_irred_fn
        p_irr_all = irred_fn(y) if self.has_irred_higher else None
        if self.is_pure_irred_identity:
            return p_irr_all, None, p_irr_all

        dt = y.dtype
        batch_shape = y.shape[:-1]
        init_parts = []
        if self.deg0_vec is not None:
            d0 = (
                self.deg0_vec.astype(dt)
                if self.deg0_vec.dtype != dt
                else self.deg0_vec
            )
            init_parts.append(jnp.broadcast_to(d0, batch_shape + (self.n_deg0,)))
        if self.W_deg1 is not None:
            w1 = self.W_deg1.astype(dt) if self.W_deg1.dtype != dt else self.W_deg1
            init_parts.append(_mm_hi(y, w1))
        if p_irr_all is not None:
            init_parts.append(p_irr_all)
        p_run = (
            jnp.concatenate(init_parts, axis=-1)
            if len(init_parts) > 1
            else (
                init_parts[0]
                if len(init_parts) == 1
                else jnp.empty(batch_shape + (0,), dtype=dt)
            )
        )

        n_steps = len(self.compiled_steps)
        for step_idx in range(max(0, n_steps - 1)):
            ri, rj, irr_slots, _, Wp_j, Wi_j = self.compiled_steps[step_idx]
            p_prod = p_run[..., ri] * p_run[..., rj]
            wp = Wp_j.astype(dt) if Wp_j.dtype != dt else Wp_j
            p_sol_d = _mm_hi(p_prod, wp)
            if Wi_j is not None:
                wi = Wi_j.astype(dt) if Wi_j.dtype != dt else Wi_j
                p_sol_d = p_sol_d + _mm_hi(p_irr_all[..., irr_slots], wi)
            p_run = jnp.concatenate([p_run, p_sol_d], axis=-1)

        top_info = None
        if n_steps > 0:
            ri, rj, irr_slots, irr_run_idx, Wp_j, Wi_j = self.compiled_steps[-1]
            p_prod = p_run[..., ri] * p_run[..., rj]
            top_info = (p_prod, irr_slots, irr_run_idx, Wp_j, Wi_j)

        return p_run, top_info, p_irr_all

    def eval_y(self, y: jax.Array, pure_lax: bool = False) -> jax.Array:
        p_run, top_info, p_irr_all = self._eval_core(y, pure_lax=pure_lax)
        if self.is_pure_irred_identity:
            return p_run
        dt = y.dtype
        if top_info is not None:
            p_prod, irr_slots, _, Wp_j, Wi_j = top_info
            wp = Wp_j.astype(dt) if Wp_j.dtype != dt else Wp_j
            p_sol_top = _mm_hi(p_prod, wp)
            if Wi_j is not None:
                wi = Wi_j.astype(dt) if Wi_j.dtype != dt else Wi_j
                p_sol_top = p_sol_top + _mm_hi(p_irr_all[..., irr_slots], wi)
            p_run = jnp.concatenate([p_run, p_sol_top], axis=-1)
        return p_run[..., self.final_perm]

    def _coords_to_u(self, xyz: jax.Array) -> jax.Array:
        diff = xyz[..., self.idx_i, :] - xyz[..., self.idx_j, :]
        r = jnp.linalg.norm(diff, axis=-1)
        return self._r_to_u(r)

    def __call__(self, xyz: jax.Array) -> jax.Array:
        if (
            self._gpu_1wave_E_u8 is None
            or self.basis_info.num_flat_mono > 25_000
            or self.m_irr_total < (self.basis_info.num_flat_mono // 2)
            or is_export_or_symbolic_tracing(xyz)
            or has_ad_tracer(xyz)
        ):
            return self.eval_y(self.coords_to_y(xyz))

        @custom_batching.custom_vmap
        def _desc_1d(x1: jax.Array) -> jax.Array:
            if not has_ad_tracer(x1) and self._should_use_gpu_1wave_desc(1):
                return self._eval_p_from_u_1wave(self._coords_to_u(x1))
            return self.eval_y(self.coords_to_y(x1))

        @_desc_1d.def_vmap
        def _desc_vmap(axis_size, in_b, xb):
            if not in_b[0]:
                return _desc_1d(xb), False
            if (
                isinstance(axis_size, int)
                and not has_ad_tracer(xb)
                and self._should_use_gpu_1wave_desc(axis_size)
            ):
                return self._eval_p_from_u_1wave(self._coords_to_u(xb)), True
            return self.eval_y(self.coords_to_y(xb)), True

        return _desc_1d(xyz)

    def prepare_readout_weights(self, A_raw: jax.Array):
        dt = A_raw.dtype
        if self.has_dup_orbits:
            A_uniq = jax.ops.segment_sum(
                A_raw, self.raw_to_uniq_j, num_segments=self.num_poly
            )
        else:
            A_uniq = A_raw

        if not self.compiled_steps:
            sc = self.star_chord_plan
            if sc is not None:
                out_cols = 1 if A_uniq.ndim == 1 else A_uniq.shape[1]
                fp32_safe = not (jnp.dtype(dt) == jnp.float32 and sc.max_abs_w > 32.0)
                if out_cols < sc.n_sc and fp32_safe:
                    A_run = A_uniq if self.is_pure_irred_identity else A_uniq[self.run_to_uniq]
                    c0 = None
                    if self.n_deg0:
                        d0 = (
                            self.deg0_vec.astype(dt)
                            if self.deg0_vec.dtype != dt
                            else self.deg0_vec
                        )
                        c0 = _mm_hi(d0, A_run[: self.n_deg0])
                    A_y1 = None
                    if self.n_deg1:
                        w1 = (
                            self.W_deg1.astype(dt)
                            if self.W_deg1.dtype != dt
                            else self.W_deg1
                        )
                        A_y1 = _mm_hi(
                            w1, A_run[self.n_deg0 : self.n_deg0 + self.n_deg1]
                        )
                    A_irr = A_run[self.n_deg0 + self.n_deg1 :]
                    A_sc = A_irr if sc.n_rem == 0 else A_irr[self._sc_slots_j]
                    w_sc = (
                        sc.readout_w.astype(dt)
                        if sc.readout_w.dtype != dt
                        else sc.readout_w
                    )
                    W_sc_eff = _mm_hi(w_sc, A_sc)
                    A_rem = None if sc.n_rem == 0 else A_irr[self._rem_slots_j]
                    return ("sc_folded", c0, A_y1, W_sc_eff, A_rem, A_raw)
            return ("direct", A_raw)

        if self.is_pure_irred_identity:
            return ("direct", A_raw)

        _, _, _, irr_run_idx, Wp_j, Wi_j = self.compiled_steps[-1]
        n_sol_top = Wp_j.shape[1]
        out_cols = 1 if A_uniq.ndim == 1 else A_uniq.shape[1]
        if out_cols >= n_sol_top:
            return ("direct", A_raw)

        A_run = A_uniq[self.run_to_uniq]
        n_pre = self.num_poly - n_sol_top
        A_pre = A_run[:n_pre]
        A_sol = A_run[n_pre:]
        wp = Wp_j.astype(dt) if Wp_j.dtype != dt else Wp_j
        A_prod_top = _mm_hi(wp, A_sol)
        if Wi_j is not None:
            wi = Wi_j.astype(dt) if Wi_j.dtype != dt else Wi_j
            A_pre = A_pre.at[irr_run_idx].add(_mm_hi(wi, A_sol))
        return ("folded", A_pre, A_prod_top)

    def readout_from_y_prepared(
        self, y: jax.Array, prepared, pure_lax: bool = False
    ) -> jax.Array:
        dt = y.dtype
        tag = prepared[0]
        if tag == "direct":
            a_raw = prepared[1]
            a_cast = a_raw.astype(dt) if a_raw.dtype != dt else a_raw
            return _mm_hi(self.eval_y(y, pure_lax=pure_lax), a_cast)
        if tag == "sc_folded":
            _, c0, A_y1, W_sc_eff, A_rem, A_raw = prepared
            if (
                not pure_lax
                and self._sc_gpu_pallas_small is not None
                and not is_export_or_symbolic_tracing(y)
                and (
                    y.ndim == 1
                    or (
                        isinstance(y.shape[0], int)
                        and y.shape[0] < int(self._GPU_STAR_CHORD_MIN_BATCH)
                    )
                )
            ):
                a_cast = A_raw.astype(dt) if A_raw.dtype != dt else A_raw
                return _mm_hi(self.eval_y(y, pure_lax=False), a_cast)
            sc = self.star_chord_plan
            feat = sc.eval_features_fn(y)
            w_eff = W_sc_eff.astype(dt) if W_sc_eff.dtype != dt else W_sc_eff
            out = _mm_hi(feat, w_eff)
            if A_rem is not None:
                if pure_lax:
                    if self._sc_rem_pure_fn is None or (
                        self._eval_irred_pure_fn_cache is None
                        and self._irr_pure_build_args is not None
                    ):
                        _ = self.eval_irred_pure_fn
                    rem_out = self._sc_rem_pure_fn(y)
                else:
                    rem_out = self._sc_rem_fn(y)
                a_rem = A_rem.astype(dt) if A_rem.dtype != dt else A_rem
                out = out + _mm_hi(rem_out, a_rem)
            if A_y1 is not None:
                a_y1 = A_y1.astype(dt) if A_y1.dtype != dt else A_y1
                out = out + _mm_hi(y, a_y1)
            if c0 is not None:
                out = out + (c0.astype(dt) if c0.dtype != dt else c0)
            return out
        _, A_pre, A_prod_top = prepared
        a_pre = A_pre.astype(dt) if A_pre.dtype != dt else A_pre
        a_top = A_prod_top.astype(dt) if A_prod_top.dtype != dt else A_prod_top
        p_run, top_info, _ = self._eval_core(y, pure_lax=pure_lax)
        return _mm_hi(p_run, a_pre) + _mm_hi(top_info[0], a_top)

    # ------------------------------------------------------------------
    # GPU Single-Wave 1-Pass + Adaptive Batching for Linear & PIP-NN
    # ------------------------------------------------------------------
    def _eval_p_from_u_1wave(self, u: jax.Array) -> jax.Array:
        E = self._get_gpu_1wave_E(u.dtype)
        if u.ndim == 1:
            flat_m = jnp.exp(_mm_hi(E, u))
            return jax.ops.segment_sum(
                flat_m,
                self._gpu_1wave_seg,
                num_segments=self.raw_num_poly,
                indices_are_sorted=True,
            )
        # Batched u: (B, D) -> E @ u.T: (M, B) keeps B contiguous for aligned cuBLAS & axis-0 segment_sum
        flat_m_T = jnp.exp(_mm_hi(E, u.T))
        return jax.ops.segment_sum(
            flat_m_T,
            self._gpu_1wave_seg,
            num_segments=self.raw_num_poly,
            indices_are_sorted=True,
        ).T

    def linear_energy(self, xyz: jax.Array, coeffs: jax.Array) -> jax.Array:
        prep = self.prepare_readout_weights(coeffs)
        return self.readout_from_y_prepared(self.coords_to_y(xyz), prep)

    def linear_energy_and_forces(
        self, xyz: jax.Array, coeffs: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        if (
            is_export_or_symbolic_tracing(xyz)
            or self._gpu_1wave_E_u8 is None
            or has_ad_tracer(xyz, coeffs)
        ):
            prep = self.prepare_readout_weights(coeffs)
            return self.energy_and_forces(
                xyz, lambda yv: self.readout_from_y_prepared(yv, prep)
            )

        @custom_batching.custom_vmap
        def _lin_ef_1d(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
            if self._should_use_gpu_1wave(1, x1.dtype):
                E = self._get_gpu_1wave_E(x1.dtype)
                c_flat = coeffs.astype(x1.dtype)[self._gpu_1wave_seg]
                return self._energy_and_forces_from_u(
                    x1,
                    lambda uv: jnp.dot(
                        jnp.exp(_mm_hi(E, uv)),
                        c_flat,
                        precision=jax.lax.Precision.HIGHEST,
                    ),
                )
            prep = self.prepare_readout_weights(coeffs)
            return self.energy_and_forces(
                x1, lambda yv: self.readout_from_y_prepared(yv, prep)
            )

        @_lin_ef_1d.def_vmap
        def _lin_ef_vmap(axis_size, in_b, xb):
            if not in_b[0]:
                v, f = _lin_ef_1d(xb)
                return (v, f), (False, False)
            if isinstance(axis_size, int) and self._should_use_gpu_1wave(
                axis_size, xb.dtype
            ):
                E = self._get_gpu_1wave_E(xb.dtype)
                c_flat = coeffs.astype(xb.dtype)[self._gpu_1wave_seg]
                fn1 = lambda x1: self._energy_and_forces_from_u(
                    x1,
                    lambda uv: jnp.dot(
                        jnp.exp(_mm_hi(E, uv)),
                        c_flat,
                        precision=jax.lax.Precision.HIGHEST,
                    ),
                )
                v_b, f_b = jax.vmap(fn1)(xb)
                return (v_b, f_b), (True, True)
            use_sc_pure = (
                isinstance(axis_size, int)
                and self.chosen_irred_backend == "star_chord"
                and axis_size >= int(self._GPU_STAR_CHORD_MIN_BATCH)
            )
            prep = self.prepare_readout_weights(coeffs)
            fn_ring = lambda x1: self.energy_and_forces(
                x1, lambda yv: self.readout_from_y_prepared(yv, prep, pure_lax=use_sc_pure)
            )
            v_b, f_b = jax.vmap(fn_ring)(xb)
            return (v_b, f_b), (True, True)

        return _lin_ef_1d(xyz)

    # ------------------------------------------------------------------
    # Analytic Distance-Space (y-space and u-space) Forces & Hessian
    # ------------------------------------------------------------------
    def _pair_geom_y(self, xyz: jax.Array):
        diff = xyz[self.idx_i] - xyz[self.idx_j]
        r2 = jnp.sum(diff * diff, axis=-1)
        safe_r = jnp.sqrt(jnp.where(r2 > 0.0, r2, jnp.ones_like(r2)))
        r = jnp.where(r2 > 0.0, safe_r, jnp.zeros_like(r2))
        if self.decay_kernel == "morse":
            inv_neg_a = jnp.asarray(self.inv_neg_alpha, dtype=xyz.dtype)
            y = jnp.exp(r * inv_neg_a)
            dy_dr_over_r = jnp.where(
                r2 > 0.0, (y * inv_neg_a) / safe_r, jnp.zeros_like(r)
            )
        else:
            alpha_t = jnp.asarray(self.alpha, dtype=xyz.dtype)
            y = alpha_t / r
            dy_dr_over_r = -y / r2
        return diff, r2, safe_r, r, y, dy_dr_over_r

    def energy_and_forces(
        self, xyz: jax.Array, energy_from_y_fn: Callable[[jax.Array], jax.Array]
    ) -> Tuple[jax.Array, jax.Array]:
        diff, _, _, _, y, dy_dr_over_r = self._pair_geom_y(xyz)
        V, g_y = jax.value_and_grad(energy_from_y_fn)(y)
        pair_w = g_y * dy_dr_over_r
        s_inc = (
            self.S_inc.astype(xyz.dtype)
            if self.S_inc.dtype != xyz.dtype
            else self.S_inc
        )
        g_xyz = _mm_hi(s_inc, pair_w[:, None] * diff)
        return V, -g_xyz

    def _energy_and_forces_from_u(
        self, xyz: jax.Array, energy_from_u_fn: Callable[[jax.Array], jax.Array]
    ) -> Tuple[jax.Array, jax.Array]:
        diff = xyz[self.idx_i] - xyz[self.idx_j]
        r2 = jnp.sum(diff * diff, axis=-1)
        safe_r = jnp.sqrt(jnp.where(r2 > 0.0, r2, jnp.ones_like(r2)))
        r = jnp.where(r2 > 0.0, safe_r, jnp.zeros_like(r2))
        if self.decay_kernel == "morse":
            inv_neg_a = jnp.asarray(self.inv_neg_alpha, dtype=xyz.dtype)
            u = r * inv_neg_a
            du_dr_over_r = jnp.where(r2 > 0.0, inv_neg_a / safe_r, jnp.zeros_like(r))
        else:
            u = jnp.asarray(self.ln_alpha, dtype=xyz.dtype) - jnp.log(r)
            du_dr_over_r = -jnp.ones_like(r) / r2
        V, g_u = jax.value_and_grad(energy_from_u_fn)(u)
        s_inc = (
            self.S_inc.astype(xyz.dtype)
            if self.S_inc.dtype != xyz.dtype
            else self.S_inc
        )
        g_xyz = _mm_hi(s_inc, (g_u * du_dr_over_r)[:, None] * diff)
        return V, -g_xyz

    def energy_forces_and_hessian_from_y(
        self, xyz: jax.Array, energy_from_y_pure_fn: Callable[[jax.Array], jax.Array]
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Compute (energy, forces, hessian) in ONE single forward-over-reverse pass in R^D."""
        if self.num_dist == 0 or self.num_dist > 3 * self.num_atoms:
            e_fn = lambda x: energy_from_y_pure_fn(self.coords_to_y(x))
            V, g = jax.value_and_grad(e_fn)(xyz)
            f = -(g - jnp.mean(g, axis=0))
            H = jax.hessian(e_fn)(xyz).reshape((3 * self.num_atoms,) * 2)
            return V, f, H

        diff = xyz[self.idx_i] - xyz[self.idx_j]
        r2 = jnp.sum(diff * diff, axis=-1)
        safe_r = jnp.sqrt(jnp.where(r2 > 0.0, r2, jnp.ones_like(r2)))
        r = jnp.where(r2 > 0.0, safe_r, jnp.zeros_like(r2))
        u_vec = jnp.where((r2 > 0.0)[:, None], diff / safe_r[:, None], jnp.zeros_like(diff))

        if self.decay_kernel == "morse":
            inv_neg_a = jnp.asarray(self.inv_neg_alpha, dtype=xyz.dtype)
            y = jnp.exp(r * inv_neg_a)
            dy_dr = y * inv_neg_a
            d2y_dr2 = dy_dr * inv_neg_a
            dy_dr_over_r = jnp.where(r2 > 0.0, dy_dr / safe_r, jnp.zeros_like(r))
        else:
            alpha_t = jnp.asarray(self.alpha, dtype=xyz.dtype)
            y = alpha_t / r
            dy_dr = -y / r
            d2y_dr2 = jnp.asarray(2.0, dtype=xyz.dtype) * y / r2
            dy_dr_over_r = -y / r2

        def vg_fn(yv):
            val, grad_v = jax.value_and_grad(energy_from_y_pure_fn)(yv)
            return grad_v, (val, grad_v)

        H_y, (V, g_y) = jax.jacfwd(vg_fn, has_aux=True)(y)
        s_inc = (
            self.S_inc.astype(xyz.dtype)
            if self.S_inc.dtype != xyz.dtype
            else self.S_inc
        )
        forces = -_mm_hi(s_inc, (g_y * dy_dr_over_r)[:, None] * diff)

        du = dy_dr[:, None] * u_vec
        J_yx = (s_inc.T[:, :, None] * du[:, None, :]).reshape(
            self.num_dist, 3 * self.num_atoms
        )
        H_cart = _mm_hi(J_yx.T, _mm_hi(H_y, J_yx))

        c_iso = g_y * dy_dr_over_r
        c_aniso = g_y * (d2y_dr2 - dy_dr_over_r)
        eye3 = jnp.eye(3, dtype=xyz.dtype)[None, :, :]
        B_pair = c_iso[:, None, None] * eye3 + c_aniso[:, None, None] * (
            u_vec[:, :, None] * u_vec[:, None, :]
        )
        geom_blocks = jnp.einsum(
            "ad,bd,dpq->apbq",
            s_inc,
            s_inc,
            B_pair,
            precision=jax.lax.Precision.HIGHEST,
        ).reshape(3 * self.num_atoms, 3 * self.num_atoms)
        return V, forces, H_cart + geom_blocks

    def energy_forces_and_hessian_from_u_1wave(
        self, xyz: jax.Array, energy_from_u_fn: Callable[[jax.Array], jax.Array]
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Single-wave 1-pass GPU (energy, forces, hessian) in R^D."""
        if self.num_dist == 0 or self.num_dist > 3 * self.num_atoms:
            e_fn = lambda x: energy_from_u_fn(
                self._r_to_u(jnp.linalg.norm(x[self.idx_i] - x[self.idx_j], axis=-1))
            )
            V, g = jax.value_and_grad(e_fn)(xyz)
            f = -(g - jnp.mean(g, axis=0))
            H = jax.hessian(e_fn)(xyz).reshape((3 * self.num_atoms,) * 2)
            return V, f, H

        diff = xyz[self.idx_i] - xyz[self.idx_j]
        r2 = jnp.sum(diff * diff, axis=-1)
        safe_r = jnp.sqrt(jnp.where(r2 > 0.0, r2, jnp.ones_like(r2)))
        r = jnp.where(r2 > 0.0, safe_r, jnp.zeros_like(r2))
        u_vec = jnp.where((r2 > 0.0)[:, None], diff / safe_r[:, None], jnp.zeros_like(diff))

        if self.decay_kernel == "morse":
            inv_neg_a = jnp.asarray(self.inv_neg_alpha, dtype=xyz.dtype)
            u = r * inv_neg_a
            du_dr = jnp.full_like(r, inv_neg_a)
            d2u_dr2 = jnp.zeros_like(r)
            du_dr_over_r = jnp.where(r2 > 0.0, inv_neg_a / safe_r, jnp.zeros_like(r))
        else:
            u = jnp.asarray(self.ln_alpha, dtype=xyz.dtype) - jnp.log(r)
            du_dr = -jnp.ones_like(r) / r
            d2u_dr2 = jnp.ones_like(r) / r2
            du_dr_over_r = -jnp.ones_like(r) / r2

        def vg_fn(uv):
            val, grad_v = jax.value_and_grad(energy_from_u_fn)(uv)
            return grad_v, (val, grad_v)

        H_u, (V, g_u) = jax.jacfwd(vg_fn, has_aux=True)(u)
        s_inc = (
            self.S_inc.astype(xyz.dtype)
            if self.S_inc.dtype != xyz.dtype
            else self.S_inc
        )
        forces = -_mm_hi(s_inc, (g_u * du_dr_over_r)[:, None] * diff)

        du = du_dr[:, None] * u_vec
        J_ux = (s_inc.T[:, :, None] * du[:, None, :]).reshape(
            self.num_dist, 3 * self.num_atoms
        )
        H_cart = _mm_hi(J_ux.T, _mm_hi(H_u, J_ux))

        c_iso = g_u * du_dr_over_r
        c_aniso = g_u * (d2u_dr2 - du_dr_over_r)
        eye3 = jnp.eye(3, dtype=xyz.dtype)[None, :, :]
        B_pair = c_iso[:, None, None] * eye3 + c_aniso[:, None, None] * (
            u_vec[:, :, None] * u_vec[:, None, :]
        )
        geom_blocks = jnp.einsum(
            "ad,bd,dpq->apbq",
            s_inc,
            s_inc,
            B_pair,
            precision=jax.lax.Precision.HIGHEST,
        ).reshape(3 * self.num_atoms, 3 * self.num_atoms)
        return V, forces, H_cart + geom_blocks
