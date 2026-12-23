"""Tracing, HIGHEST-precision matmul, and pure-JAX irreducible evaluators."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import equinox as eqx
import jax
from jax import custom_batching
from jax import numpy as jnp
import numpy as np

# Snapshot before jax2onnx monkeypatches these entry points.
_ORIG_EQX_LINEAR_CALL = eqx.nn.Linear.__call__
_ORIG_JNP_MATMUL = jnp.matmul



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
    """Return True if any array (or nested Batch/Linearize tracer) carries a JVPTracer."""
    for a in arrays:
        cur = a
        for _ in range(10):
            tname = type(cur).__name__
            if tname == "JVPTracer":
                return True
            if tname == "BatchTracer" and hasattr(cur, "val"):
                cur = cur.val
            elif hasattr(cur, "primal"):
                cur = cur.primal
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
    flat_max_monos: Optional[int] = None,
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
    flat_limit = _PURE_LAX_FLAT_MAX_MONOS if flat_max_monos is None else int(flat_max_monos)

    if 0 < m_total <= flat_limit:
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


def build_gpu_u_chunked_irred(
    exps_u8: np.ndarray,
    orb_lens: np.ndarray,
    max_deg: int,
    dtype: Any,
    *,
    flat_max_monos: int = 524_288,
    chunk_m: int = 262_144,
) -> Callable[[jax.Array], jax.Array]:
    """GPU pure-LAX log-exp GEMM remainder evaluator for analytical Hessian / jacfwd.

    Replaces the small-chunk y-space gather-product scan on GPU when ``rem_m > 8192``:
    for ``rem_m <= flat_max_monos`` (512k) it executes a single flat cuBLAS DGEMM
    ``exp(u @ E^T)`` + sorted ``segment_sum``; for larger remainders it scans in
    L2-friendly ``chunk_m`` (256k) blocks, eliminating OOM while beating v1 flat
    Hessians by 1.3x-3.0x. Falls back to the y-space chunked scan during ONNX export.
    """
    m_total = int(exps_u8.shape[0])
    num_dist = int(exps_u8.shape[1])
    n_orb = int(orb_lens.size)
    if m_total <= _PURE_LAX_FLAT_MAX_MONOS:
        return build_pure_lax_chunked_irred(exps_u8, orb_lens, max_deg, dtype)

    export_fallback: list = [None]

    def _get_export_fn():
        if export_fallback[0] is None:
            export_fallback[0] = build_pure_lax_chunked_irred(
                exps_u8, orb_lens, max_deg, dtype
            )
        return export_fallback[0]

    if m_total <= flat_max_monos:
        e_u8 = jnp.asarray(exps_u8, dtype=jnp.uint8)
        seg = jnp.asarray(
            np.repeat(np.arange(n_orb, dtype=np.int32), orb_lens), dtype=jnp.int32
        )

        def eval_flat_u(y: jax.Array) -> jax.Array:
            if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
                return _get_export_fn()(y)
            dt = y.dtype
            tiny = jnp.asarray(np.finfo(np.dtype(dt)).tiny, dtype=dt)
            u = jnp.log(jnp.maximum(y, tiny))
            m = jnp.exp(_mm_hi(u, e_u8.astype(dt).T))
            if m.ndim == 1:
                return jax.ops.segment_sum(
                    m, seg, num_segments=n_orb, indices_are_sorted=True
                )
            return jnp.moveaxis(
                jax.ops.segment_sum(
                    jnp.moveaxis(m, -1, 0),
                    seg,
                    num_segments=n_orb,
                    indices_are_sorted=True,
                ),
                0,
                -1,
            )

        return eval_flat_u

    n_chunks = max(1, (m_total + chunk_m - 1) // chunk_m)
    pad_m = n_chunks * chunk_m
    e_pad = np.zeros((pad_m, num_dist), dtype=np.uint8)
    seg_pad = np.full(pad_m, n_orb, dtype=np.int32)
    val_pad = np.zeros(pad_m, dtype=np.bool_)
    e_pad[:m_total] = exps_u8
    seg_pad[:m_total] = np.repeat(np.arange(n_orb, dtype=np.int32), orb_lens)
    val_pad[:m_total] = True

    e_chunks = jnp.asarray(e_pad.reshape(n_chunks, chunk_m, num_dist), dtype=jnp.uint8)
    seg_chunks = jnp.asarray(seg_pad.reshape(n_chunks, chunk_m), dtype=jnp.int32)
    val_chunks = jnp.asarray(val_pad.reshape(n_chunks, chunk_m), dtype=dtype)

    def eval_scan_u(y: jax.Array) -> jax.Array:
        if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
            return _get_export_fn()(y)
        dt = y.dtype
        batch_shape = y.shape[:-1]
        tiny = jnp.asarray(np.finfo(np.dtype(dt)).tiny, dtype=dt)
        u = jnp.log(jnp.maximum(y, tiny))

        def body(acc, item):
            e_blk, seg_blk, v_blk = item
            v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
            m = jnp.exp(_mm_hi(u, e_blk.astype(dt).T)) * v_cast
            if m.ndim == 1:
                delta = jax.ops.segment_sum(
                    m, seg_blk, num_segments=n_orb + 1, indices_are_sorted=True
                )
            else:
                delta = jnp.moveaxis(
                    jax.ops.segment_sum(
                        jnp.moveaxis(m, -1, 0),
                        seg_blk,
                        num_segments=n_orb + 1,
                        indices_are_sorted=True,
                    ),
                    0,
                    -1,
                )
            return acc + delta, None

        acc0 = jnp.zeros(batch_shape + (n_orb + 1,), dtype=dt)
        out, _ = jax.lax.scan(body, acc0, (e_chunks, seg_chunks, val_chunks))
        return out[..., :n_orb]

    return eval_scan_u


def _tile_batch_scan(
    fn_batch: Callable[[jax.Array], Any],
    xb: jax.Array,
    tile_size: int,
) -> Any:
    """Evaluate ``fn_batch(xb)`` in ``tile_size`` chunks via ``lax.scan``.

    Keeps per-tile intermediates bounded (CPU L3 cache residency or GPU VRAM
    budget) while handling arbitrary non-multiple batch sizes with zero padding.
    """
    B = int(xb.shape[0])
    n_full = B // tile_size
    rem = B - n_full * tile_size
    if n_full == 0:
        return fn_batch(xb)
    x_full = xb[: n_full * tile_size].reshape((n_full, tile_size) + xb.shape[1:])

    def _body(_, x_tile):
        return None, fn_batch(x_tile)

    _, out_full = jax.lax.scan(_body, None, x_full)
    out_full = jax.tree_util.tree_map(
        lambda a: a.reshape((n_full * tile_size,) + a.shape[2:]), out_full
    )
    if rem == 0:
        return out_full
    out_rem = fn_batch(xb[n_full * tile_size :])
    return jax.tree_util.tree_map(
        lambda a, b: jnp.concatenate([a, b], axis=0), out_full, out_rem
    )


def _tile_batch_scan_2(
    fn_batch: Callable[[jax.Array, jax.Array], jax.Array],
    xb: jax.Array,
    gb: jax.Array,
    tile_size: int,
) -> jax.Array:
    """Two-input variant of ``_tile_batch_scan`` for batched backward passes."""
    B = int(xb.shape[0])
    n_full = B // tile_size
    rem = B - n_full * tile_size
    if n_full == 0:
        return fn_batch(xb, gb)
    x_full = xb[: n_full * tile_size].reshape((n_full, tile_size) + xb.shape[1:])
    g_full = gb[: n_full * tile_size].reshape((n_full, tile_size) + gb.shape[1:])

    def _body(_, pair):
        return None, fn_batch(pair[0], pair[1])

    _, out_full = jax.lax.scan(_body, None, (x_full, g_full))
    out_full = out_full.reshape((n_full * tile_size,) + out_full.shape[2:])
    if rem == 0:
        return out_full
    out_rem = fn_batch(xb[n_full * tile_size :], gb[n_full * tile_size :])
    return jnp.concatenate([out_full, out_rem], axis=0)


def build_cpu_chunked_scan_irred(
    exps_u8: np.ndarray,
    orb_lens: np.ndarray,
    max_deg: int,
    dtype: Any,
    chunk_m: int = 4096,
    sparse_bwd: Optional[bool] = None,
    cpu_tile_b: int = 0,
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
    # Compact low-symmetry bases (average orbit length <= 2) evaluate faster as a
    # single BLAS log-exp than as a multi-step gather + segment_sum.
    use_logexp = (
        not use_sparse_bwd
        and 0 < m_total <= 200_000
        and num_dist <= 32
        and n_orb > 0
        and m_total <= 2 * n_orb
    )
    save_b1_monos = (
        not use_logexp
        and not use_sparse_bwd
        and 16_384 < m_total <= 4_194_304
    )
    B_T_j = jnp.asarray(exps_u8.T, dtype=dtype) if use_logexp else None

    def _eval_b1_monos(y_1d: jax.Array) -> Tuple[jax.Array, jax.Array]:
        dt = y_1d.dtype
        yp1 = jnp.concatenate([jnp.ones((1,), dtype=dt), y_1d], axis=0)
        m1 = yp1[flat_fac_rows[0]]
        for f_r in flat_fac_rows[1:]:
            m1 = m1 * yp1[f_r]
        p1 = jax.ops.segment_sum(
            m1, flat_seg_j, num_segments=n_orb, indices_are_sorted=True
        )
        return p1, m1

    def _fwd_scan(y_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        if B == 1 and m_total <= 4_194_304:
            p1, _ = _eval_b1_monos(y_2d[0])
            return p1[None, :]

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

    def _fwd_logexp_singleton(y_2d: jax.Array) -> jax.Array:
        dt = y_2d.dtype
        bt = B_T_j.astype(dt) if B_T_j.dtype != dt else B_T_j

        def _pos_chunk(y_in: jax.Array) -> jax.Array:
            safe_y = jnp.where(y_in > 0.0, y_in, jnp.ones_like(y_in))
            return jnp.exp(_mm_hi(jnp.log(safe_y), bt))

        def _pos(y_in: jax.Array) -> jax.Array:
            B = y_in.shape[0]
            if isinstance(B, int) and B > 512 and B * m_total * jnp.dtype(dt).itemsize > 256_000_000:
                return _tile_batch_scan(_pos_chunk, y_in, 512)
            return _pos_chunk(y_in)

        return jax.lax.cond(jnp.all(y_2d > 0.0), _pos, _fwd_scan, y_2d)

    def _fwd_logexp_with_monos(y_2d: jax.Array) -> Tuple[jax.Array, jax.Array]:
        dt = y_2d.dtype
        bt = B_T_j.astype(dt) if B_T_j.dtype != dt else B_T_j

        def _pos(y_in: jax.Array) -> Tuple[jax.Array, jax.Array]:
            safe_y = jnp.where(y_in > 0.0, y_in, jnp.ones_like(y_in))
            monos = jnp.exp(_mm_hi(jnp.log(safe_y), bt))
            p = jax.vmap(
                lambda row: jax.ops.segment_sum(
                    row, flat_seg_j, num_segments=n_orb, indices_are_sorted=True
                )
            )(monos)
            return p, monos

        def _nonpos(y_in: jax.Array) -> Tuple[jax.Array, jax.Array]:
            return _fwd_scan(y_in), jnp.zeros((y_in.shape[0], m_total), dtype=dt)

        return jax.lax.cond(jnp.all(y_2d > 0.0), _pos, _nonpos, y_2d)

    def _bwd_flat_sparse(y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        dt = y_2d.dtype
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

    def _bwd_chunked_gemm(y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        y_pad_T = jnp.concatenate([jnp.ones((1, B), dtype=dt), y_2d.T], axis=0)
        gp_pad_T = jnp.concatenate([gp_2d.T, jnp.zeros((1, B), dtype=dt)], axis=0)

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

    def _bwd_b1_saved_monos(
        y_1d: jax.Array, m_1d: jax.Array, gp_1d: jax.Array
    ) -> jax.Array:
        dt = y_1d.dtype

        def _nonzero(args):
            y_in, m_in, gp_in = args
            gm = gp_in[flat_seg_j] * m_in
            if m_total * num_dist <= 6_000_000:
                gy_y = _mm_hi(
                    gm, exp_chunks.reshape(-1, num_dist)[:m_total].astype(dt)
                )
            else:
                if pad_m > m_total:
                    gm = jnp.concatenate(
                        [gm, jnp.zeros((pad_m - m_total,), dtype=dt)], axis=0
                    )
                gm_chunks = gm.reshape(n_chunks, chunk_m)

                def body(gy_y_acc, item):
                    gm_blk, e_blk = item
                    return gy_y_acc + _mm_hi(gm_blk, e_blk.astype(dt)), None

                gy_y, _ = jax.lax.scan(
                    body, jnp.zeros((num_dist,), dtype=dt), (gm_chunks, exp_chunks)
                )
            safe_y = jnp.where(y_in != 0.0, y_in, jnp.ones_like(y_in))
            return gy_y / safe_y

        return jax.lax.cond(
            jnp.all(y_1d != 0.0),
            _nonzero,
            lambda args: _bwd_flat_sparse(args[0][None, :], args[2][None, :])[0],
            (y_1d, m_1d, gp_1d),
        )

    def _bwd_scan(y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        if B == 1 and m_total <= 4_194_304:
            if not use_sparse_bwd and m_total > 16_384:
                # L1-resident chunked GEMV avoids allocating 2*max_deg full-length arrays.
                return jax.lax.cond(
                    jnp.all(y_2d != 0.0),
                    lambda args: _bwd_chunked_gemm(args[0], args[1]),
                    lambda args: _bwd_flat_sparse(args[0], args[1]),
                    (y_2d, gp_2d),
                )
            return _bwd_flat_sparse(y_2d, gp_2d)

        if use_sparse_bwd:
            def _bwd_sparse_core(y_sub: jax.Array, gp_sub: jax.Array) -> jax.Array:
                Bs = y_sub.shape[0]
                y_pad_T = jnp.concatenate([jnp.ones((1, Bs), dtype=dt), y_sub.T], axis=0)
                gp_pad_T = jnp.concatenate([gp_sub.T, jnp.zeros((1, Bs), dtype=dt)], axis=0)

                def body_sparse(gy_pad_acc, item):
                    f_blk, seg_blk, v_blk = item
                    v_cast = v_blk.astype(dt) if v_blk.dtype != dt else v_blk
                    vs = [y_pad_T[f_blk[:, c]] for c in range(max_deg)]
                    prefs = [None] * max_deg
                    prefs[0] = gp_pad_T[seg_blk] * v_cast[:, None]
                    for c in range(1, max_deg):
                        prefs[c] = prefs[c - 1] * vs[c - 1]
                    suff = jnp.ones((chunk_m, Bs), dtype=dt)
                    gy_acc = gy_pad_acc
                    for c in range(max_deg - 1, -1, -1):
                        contrib = prefs[c] * suff
                        gy_acc = gy_acc + jax.ops.segment_sum(
                            contrib, f_blk[:, c], num_segments=num_dist + 1
                        )
                        suff = suff * vs[c]
                    return gy_acc, None

                gy0_pad = jnp.zeros((num_dist + 1, Bs), dtype=dt)
                gy_pad, _ = jax.lax.scan(
                    body_sparse, gy0_pad, (fac_chunks, seg_chunks, val_chunks)
                )
                return gy_pad[1:].T

            if cpu_tile_b > 0 and isinstance(B, int) and B > cpu_tile_b:
                return _tile_batch_scan_2(_bwd_sparse_core, y_2d, gp_2d, cpu_tile_b)
            return _bwd_sparse_core(y_2d, gp_2d)

        return _bwd_chunked_gemm(y_2d, gp_2d)

    def _bwd_logexp_with_monos(
        y_2d: jax.Array, monos: jax.Array, gp_2d: jax.Array
    ) -> jax.Array:
        dt = y_2d.dtype
        bt = B_T_j.astype(dt) if B_T_j.dtype != dt else B_T_j

        def _pos_chunk(y_in: jax.Array, m_in: jax.Array, gp_in: jax.Array) -> jax.Array:
            safe_y = jnp.where(y_in > 0.0, y_in, jnp.ones_like(y_in))
            gp_m = gp_in if n_orb == m_total else gp_in[:, flat_seg_j]
            gm = gp_m * m_in
            return _mm_hi(gm, bt.T) / safe_y

        def _pos(args):
            y_in, m_in, gp_in = args
            B = y_in.shape[0]
            if isinstance(B, int) and B > 512 and B * m_total * jnp.dtype(dt).itemsize > 256_000_000:
                tile = 512
                n_full = B // tile
                rem = B - n_full * tile
                yf = y_in[: n_full * tile].reshape((n_full, tile) + y_in.shape[1:])
                mf = m_in[: n_full * tile].reshape((n_full, tile) + m_in.shape[1:])
                gf = gp_in[: n_full * tile].reshape((n_full, tile) + gp_in.shape[1:])

                def _body(_, tup):
                    return None, _pos_chunk(tup[0], tup[1], tup[2])

                _, out_f = jax.lax.scan(_body, None, (yf, mf, gf))
                out_f = out_f.reshape((n_full * tile,) + out_f.shape[2:])
                if rem == 0:
                    return out_f
                out_r = _pos_chunk(
                    y_in[n_full * tile :], m_in[n_full * tile :], gp_in[n_full * tile :]
                )
                return jnp.concatenate([out_f, out_r], axis=0)
            return _pos_chunk(y_in, m_in, gp_in)

        return jax.lax.cond(
            jnp.all(y_2d > 0.0),
            _pos,
            lambda args: _bwd_scan(args[0], args[2]),
            (y_2d, monos, gp_2d),
        )

    if use_logexp:
        @custom_batching.custom_vmap
        def bwd_res_1d(
            y_1d: jax.Array, m_1d: jax.Array, gp_1d: jax.Array
        ) -> jax.Array:
            return _bwd_logexp_with_monos(
                y_1d[None, :], m_1d[None, :], gp_1d[None, :]
            )[0]

        @bwd_res_1d.def_vmap
        def _bwd_res_vmap(axis_size, in_b, y_b, m_b, gp_b):
            if not in_b[0]:
                y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
            if not in_b[1]:
                m_b = jnp.broadcast_to(m_b, (axis_size,) + m_b.shape)
            if not in_b[2]:
                gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
            return _bwd_logexp_with_monos(y_b, m_b, gp_b), True

        if n_orb == m_total:
            @custom_batching.custom_vmap
            def fwd_sing_1d(y_1d: jax.Array) -> jax.Array:
                return _fwd_logexp_singleton(y_1d[None, :])[0]

            @fwd_sing_1d.def_vmap
            def _fwd_sing_vmap(axis_size, in_b, y_b):
                if not in_b[0]:
                    return fwd_sing_1d(y_b), False
                return _fwd_logexp_singleton(y_b), True

            @jax.custom_vjp
            def op(y_1d: jax.Array) -> jax.Array:
                return fwd_sing_1d(y_1d)

            def _op_fwd(y_1d: jax.Array):
                p = fwd_sing_1d(y_1d)
                return p, (y_1d, p)
        else:
            @custom_batching.custom_vmap
            def fwd_res_1d(y_1d: jax.Array) -> Tuple[jax.Array, jax.Array]:
                p2, m2 = _fwd_logexp_with_monos(y_1d[None, :])
                return p2[0], m2[0]

            @fwd_res_1d.def_vmap
            def _fwd_res_vmap(axis_size, in_b, y_b):
                if not in_b[0]:
                    return fwd_res_1d(y_b), (False, False)
                return _fwd_logexp_with_monos(y_b), (True, True)

            @jax.custom_vjp
            def op(y_1d: jax.Array) -> jax.Array:
                p, _ = fwd_res_1d(y_1d)
                return p

            def _op_fwd(y_1d: jax.Array):
                p, m = fwd_res_1d(y_1d)
                return p, (y_1d, m)

        def _op_bwd(res, gp_1d: jax.Array):
            y_1d, m = res
            return (bwd_res_1d(y_1d, m, gp_1d),)

        op.defvjp(_op_fwd, _op_bwd)
    elif save_b1_monos:
        @custom_batching.custom_vmap
        def fwd_res_1d(y_1d: jax.Array) -> Tuple[jax.Array, jax.Array]:
            return _eval_b1_monos(y_1d)

        @fwd_res_1d.def_vmap
        def _fwd_res_vmap(axis_size, in_b, y_b):
            if not in_b[0]:
                return fwd_res_1d(y_b), (False, False)
            # Keep batched forward memory O(1) by leaving the b=1 monomial cache unbatched.
            return (
                _fwd_scan(y_b),
                jnp.zeros((m_total,), dtype=y_b.dtype),
            ), (True, False)

        @custom_batching.custom_vmap
        def bwd_res_1d(
            y_1d: jax.Array, m_1d: jax.Array, gp_1d: jax.Array
        ) -> jax.Array:
            return _bwd_b1_saved_monos(y_1d, m_1d, gp_1d)

        @bwd_res_1d.def_vmap
        def _bwd_res_vmap(axis_size, in_b, y_b, m_b, gp_b):
            if not in_b[0]:
                y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
            if not in_b[2]:
                gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
            return _bwd_scan(y_b, gp_b), True

        @jax.custom_vjp
        def op(y_1d: jax.Array) -> jax.Array:
            p, _ = fwd_res_1d(y_1d)
            return p

        def _op_fwd(y_1d: jax.Array):
            p, m = fwd_res_1d(y_1d)
            return p, (y_1d, m)

        def _op_bwd(res, gp_1d: jax.Array):
            y_1d, m = res
            return (bwd_res_1d(y_1d, m, gp_1d),)

        op.defvjp(_op_fwd, _op_bwd)
    else:
        @custom_batching.custom_vmap
        def fwd_1d(y_1d: jax.Array) -> jax.Array:
            return _fwd_scan(y_1d[None, :])[0]

        @fwd_1d.def_vmap
        def _fwd_vmap(axis_size, in_b, y_b):
            if not in_b[0]:
                return fwd_1d(y_b), False
            return _fwd_scan(y_b), True

        @custom_batching.custom_vmap
        def bwd_1d(y_1d: jax.Array, gp_1d: jax.Array) -> jax.Array:
            return _bwd_scan(y_1d[None, :], gp_1d[None, :])[0]

        @bwd_1d.def_vmap
        def _bwd_vmap(axis_size, in_b, y_b, gp_b):
            if not in_b[0]:
                y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
            if not in_b[1]:
                gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
            return _bwd_scan(y_b, gp_b), True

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


_mm_hi_export_safe.defvjp(_mm_hi_export_safe_fwd, _mm_hi_export_safe_bwd)
