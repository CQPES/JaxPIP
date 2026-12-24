"""Hub-Spoke-Chord O(N^3) + native K_4 algebraic contraction compiler for irreducible orbits.

Irreducible orbits are rewritten from generic ``(B, s)`` or compact CSR orbit
representatives (``scpip_reps_v1``) into exact closed-form batched tensor
contractions over atom equivalence blocks using four composable mechanisms:

1. **Hub-Spoke Stars**: arbitrary-arity 1-hub stars over spoke power sums
   ``S[p, c, h] = sum_{u in B_c} Yp[h, u]`` via exact same-block leaf
   recurrences.
2. **Directed Cavity Bridges, Two-Hop Arms, and Chord Cores**: non-backtracking
   directed cavity stars ``E^(L)_{u -> v}`` (excluding the neighbor ``v`` and
   enforcing distinctness among leaves locally) paired with two-path chord
   matrices ``T[p, q, c][i, l] = sum_{j in B_c} Yp[i, j] * Yq[l, j]`` and
   recursive wing-leaf cycle corrections.
3. **Incremental Ring-Product Closure**: multi-component orbits are expressed
   through sequential exact injective ring products ``p_A * p_B - overlaps``
   anchored on the connected contractions above.
4. **Zero-Cancellation 6-Edge K_4 Clique Contraction (``k4_e6``)**: complete
   4-cliques vanish identically on any vertex coincidence (``Y_uu = 0``), so
   an ``O(N^2)``-memory chunked outer-vertex trace contraction closes all
   ``k_max = 4`` orbits losslessly across arbitrary degree with condition
   number identically ``1.0`` (and a slice-free constant-projection export path
   for dynamic-batch FP64 ONNX).

Every candidate orbit is verified against its exact sum in FP64 (2-point flat
check in :func:`compile_star_chord_irred`; zero-memory 3-point check in
:func:`compile_star_chord_from_reps`) plus a dtype-aware cancellation guard
before acceptance; anything unsupported or rejected falls back seamlessly via
``rem_slots`` and ``stitch_perm`` (or ``remainder_policy``).
"""



from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import numpy as np
import jax.numpy as jnp

from jaxpip.descriptor._backends import (
    _mm_hi,
    _mm_hi_export_safe,
    has_jvp_tracer,
    is_export_or_symbolic_tracing,
)
from jaxpip.descriptor._star_chord_symbolic import (
    FAMILY_NAMES,
    VERIFY_RTOL,
    _MAX_EXT_VERTS,
    _MAX_RING_COMPS,
    _MAX_SAMPLE_ROWS,
    _SymbolicOrbitCompiler,
    _aut_count,
    _canon_2hub_key,
    _canon_pattern,
    _classify_extended_orbit,
    _classify_k4_clique,
    _classify_orbit,
    _column_swap,
    _expand_star_terms,
    _infer_atom_blocks,
    _match_1hub_star,
    _match_2hub_cavity,
    _match_2hop_hub,
    _match_c5,
    _pair_layout,
    _split_components,
)

_FP32_MAX_COND = 64.0
_FP64_MAX_COND = 2000.0
# Tiny permutation orbits cannot amortize contraction setup and a dense readout.
_STAR_CHORD_MIN_AVG_ORBIT = 32
_STAR_CHORD_MAX_READOUT_FACTOR = 8



def _star_chord_compression_is_profitable(m_irr: int, n_irr: int) -> bool:
    """Cheap pre-compile rejection based on average permutation compression."""
    return n_irr > 0 and m_irr >= _STAR_CHORD_MIN_AVG_ORBIT * n_irr

def _star_chord_readout_is_profitable(
    n_feat: int, n_out: int, saved_monos: int, max_irr_deg: int
) -> bool:
    """Bound dense readout work against the saved flat monomial-factor work."""
    if n_out <= 0 or saved_monos <= 0 or max_irr_deg <= 0:
        return False
    return n_feat * n_out <= _STAR_CHORD_MAX_READOUT_FACTOR * saved_monos * max_irr_deg

class _Consts:
    """Static arrays of one compiled Hub-Spoke-Chord program (backend agnostic)."""

    __slots__ = (
        "pair_idx", "p_max", "n_blocks", "m_blk", "m_blk_t", "offdiag",
        "blk_slices", "blk_split_pts",
        "has_extended",
        # Cavity layers E1, E2, E3 -> E_pool
        "c1_s", "c1_p", "c1_blk",
        "c2_cross_a", "c2_cross_b", "c2_same_a", "c2_same_b", "c2_same_sub",
        "c3_g0", "c3_g1", "c3_g2",
        "n_cav_pool",
        # 2-hop non-backtracking arm vectors H_arm (appended onto S_ext)
        "arm_w", "arm_e", "arm_cu",
        # Hub products (classic + arbitrary stars + 2-hop arms)
        "n_hub", "hub_cols", "h_used", "h_all_used",
        # Pair / chord matrices T (bare + optional C5 extensions)
        "n_pair", "k_t", "k_t_base", "t_plan", "t_export_plan", "t_c5_plan",
        "fa_a", "fa_t1",
        "fb_a", "fb_t1", "fb_sp",
        "fc_a", "fc_t1", "fc_t2",
        "cav_pair_groups",
        "pmask_t", "n_mask", "p_used", "p_all_used",
        "pmask_flat_idx", "p_used_blk", "p_blk_identity",
        # Two-sided cavity Bilinear GEMM Q_dyn @ R_dyn^T
        "n_bi_L", "n_bi_R", "bi_L_groups", "bi_r_eR", "bi_r_cv",
        "bi_used", "bi_all_used",
        "bi_blk_plan", "bi_blk_gather",
        # Incremental ring product layers: list of (lyr, w_prev, pa, pb)
        "ring_layers", "ring_sparse",
        # Zero-cancellation 6-edge K_4 clique groups: (b0, b1, b2, b3, s2, c12, c23, chunk_i, c31_subs)
        "k4_groups", "k4_blk_idx", "k4_sel_t",
        # Final linear readout
        "w", "w_sparse", "n_out", "n_feat_all",
        "peak_elems_per_frame",
    )


_SPARSE_MAX_ELL_WIDTH = 16
_SPARSE_MAX_ELL2_HI_WIDTH = 128
_SPARSE_DROP_DENSE_ELEMS = 2_000_000


def _pack_ell_subset(mat_sub: np.ndarray, col_counts_sub: np.ndarray) -> tuple:
    """Pack a column subset ``mat_sub`` (n_src, n_sub) into fixed-width ELLPACK."""
    n_sub = int(mat_sub.shape[1])
    max_col = int(col_counts_sub.max()) if n_sub > 0 else 0
    if max_col == 0:
        return (
            "ell",
            np.zeros((1, n_sub), dtype=np.int32),
            np.zeros((1, n_sub), dtype=np.float64),
        )
    cols_nz, rows_nz = np.nonzero(mat_sub.T)
    vals_nz = np.ascontiguousarray(mat_sub[rows_nz, cols_nz], dtype=np.float64)
    ell_idx = np.zeros((max_col, n_sub), dtype=np.int32)
    ell_val = np.zeros((max_col, n_sub), dtype=np.float64)
    starts = np.zeros(n_sub, dtype=np.int32)
    if n_sub > 1:
        np.cumsum(col_counts_sub[:-1], out=starts[1:])
    slots = np.arange(cols_nz.size, dtype=np.int32) - starts[cols_nz]
    ell_idx[slots, cols_nz] = rows_nz.astype(np.int32)
    ell_val[slots, cols_nz] = vals_nz
    return ("ell", np.ascontiguousarray(ell_idx), np.ascontiguousarray(ell_val))


def _pack_sparse_dir(mat: np.ndarray) -> tuple:
    """Pack a 2D sparse weight matrix ``mat`` (n_src, n_dst) for ``x @ mat``.

    Returns one of:
      - ``("ell", idx_2d, val_2d)`` (single zero-atomic gather-dot)
      - ``("ell2", lo_ell, hi_ell, inv_perm)`` (2-bucket zero-atomic gather-dot for skewed columns)
      - ``("coo", src_idx, dst_idx, val)`` sorted by ``dst_idx`` (fallback for >64 nnz/col)
    """
    n_dst = int(mat.shape[1])
    col_counts = np.count_nonzero(mat, axis=0)
    nnz = int(col_counts.sum())
    max_col = int(col_counts.max()) if n_dst > 0 else 0
    if (
        max_col > 0
        and max_col <= _SPARSE_MAX_ELL_WIDTH
        and (max_col <= 4 or max_col * n_dst <= 5 * nnz)
    ):
        return _pack_ell_subset(mat, col_counts)
    if max_col > 0 and max_col <= _SPARSE_MAX_ELL2_HI_WIDTH and n_dst > 0:
        best_cost = max_col * n_dst
        best_split = None
        for cutoff in (4, 8, 16, 32):
            if cutoff >= max_col:
                break
            lo_mask = col_counts <= cutoff
            n_lo = int(lo_mask.sum())
            n_hi = n_dst - n_lo
            if n_lo > 0 and n_hi > 0:
                max_lo = int(col_counts[lo_mask].max())
                cost = n_lo * max_lo + n_hi * max_col
                if cost < best_cost:
                    best_cost = cost
                    best_split = lo_mask
        if best_split is not None:
            lo_cols = np.flatnonzero(best_split)
            hi_cols = np.flatnonzero(~best_split)
            lo_ell = _pack_ell_subset(mat[:, lo_cols], col_counts[lo_cols])
            hi_ell = _pack_ell_subset(mat[:, hi_cols], col_counts[hi_cols])
            order = np.concatenate([lo_cols, hi_cols])
            inv_perm = np.empty(n_dst, dtype=np.int32)
            inv_perm[order] = np.arange(n_dst, dtype=np.int32)
            return ("ell2", lo_ell, hi_ell, np.ascontiguousarray(inv_perm))
        return _pack_ell_subset(mat, col_counts)
    cols_nz, rows_nz = np.nonzero(mat.T)
    vals_nz = np.ascontiguousarray(mat[rows_nz, cols_nz], dtype=np.float64)
    return (
        "coo",
        np.ascontiguousarray(rows_nz, dtype=np.int32),
        np.ascontiguousarray(cols_nz, dtype=np.int32),
        vals_nz,
    )


def _compile_sparse_linear(mat: np.ndarray) -> Optional[tuple]:
    """Compile sparse dual-direction ``(fwd_spec, bwd_spec, n_in, n_out)`` for ``x @ mat``.

    Returns ``None`` when ``mat`` is small or dense enough that BLAS GEMM wins.
    """
    n_in, n_out = int(mat.shape[0]), int(mat.shape[1])
    if mat.size <= 256:
        return None
    nnz = int(np.count_nonzero(mat))
    if nnz == 0 or nnz * 6 >= mat.size:
        return None
    fwd_spec = _pack_sparse_dir(mat)
    bwd_spec = _pack_sparse_dir(mat.T)
    return (fwd_spec, bwd_spec, n_in, n_out)


def _eval_sparse_dir(xp, x, spec: tuple, n_out: int, dt, *, use_abs: bool = False):
    """Evaluate ``x @ M`` (or ``x @ |M|``) using a packed ELLPACK, 2-bucket ELLPACK, or COO spec."""
    kind = spec[0]
    if kind == "ell":
        _, idx, val = spec
        v = val.astype(dt) if val.dtype != dt else val
        if use_abs:
            v = xp.abs(v)
        k_width = int(idx.shape[0])
        if k_width <= 8:
            out = x[..., idx[0]] * v[0]
            for k in range(1, k_width):
                out = out + x[..., idx[k]] * v[k]
            return out
        out = xp.sum(x[..., idx[:8]] * v[:8], axis=-2)
        for k0 in range(8, k_width, 8):
            k1 = min(k_width, k0 + 8)
            out = out + xp.sum(x[..., idx[k0:k1]] * v[k0:k1], axis=-2)
        return out
    if kind == "ell2":
        _, lo_ell, hi_ell, inv_perm = spec
        out_lo = _eval_sparse_dir(xp, x, lo_ell, int(lo_ell[1].shape[1]), dt, use_abs=use_abs)
        out_hi = _eval_sparse_dir(xp, x, hi_ell, int(hi_ell[1].shape[1]), dt, use_abs=use_abs)
        return xp.concatenate([out_lo, out_hi], axis=-1)[..., inv_perm]
    _, src, dst, val = spec
    v = val.astype(dt) if val.dtype != dt else val
    if use_abs:
        v = xp.abs(v)
    if xp is np:
        if x.ndim == 1:
            return np.bincount(dst, weights=x[src] * v, minlength=n_out).astype(dt)
        shp = x.shape[:-1]
        x2 = x.reshape((-1, x.shape[-1]))
        out = np.empty((x2.shape[0], n_out), dtype=dt)
        for b in range(x2.shape[0]):
            out[b] = np.bincount(dst, weights=x2[b, src] * v, minlength=n_out)
        return out.reshape(shp + (n_out,))
    shp = x.shape[:-1]
    if len(shp) == 0:
        return jax.ops.segment_sum(
            x[src] * v, dst, num_segments=n_out, indices_are_sorted=True
        )
    x_T = x.reshape((-1, x.shape[-1])).T
    out_T = jax.ops.segment_sum(
        x_T[src] * v[:, None], dst, num_segments=n_out, indices_are_sorted=True
    )
    return out_T.T.reshape(shp + (n_out,))


def _apply_sparse_linear_jax(x: jax.Array, sp: tuple) -> jax.Array:
    """Apply compiled sparse linear map ``x @ W`` with zero-atomic custom_vjp transpose."""
    fwd_spec, bwd_spec, n_in, n_out = sp

    if has_jvp_tracer(x) or is_export_or_symbolic_tracing(x):
        return _eval_sparse_dir(jnp, x, fwd_spec, n_out, x.dtype)

    @jax.custom_vjp
    def _op(arr: jax.Array) -> jax.Array:
        return _eval_sparse_dir(jnp, arr, fwd_spec, n_out, arr.dtype)

    def _op_fwd(arr: jax.Array):
        return _eval_sparse_dir(jnp, arr, fwd_spec, n_out, arr.dtype), ()

    def _op_bwd(_, g: jax.Array):
        return (_eval_sparse_dir(jnp, g, bwd_spec, n_in, g.dtype),)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(x)


def _apply_sparse_right_spec_jax(a_mat: jax.Array, bwd_spec: tuple, n_in: int) -> jax.Array:
    """Evaluate ``W @ a_mat`` from a single packed transpose spec."""
    dt = a_mat.dtype
    kind = bwd_spec[0]
    if kind == "ell":
        _, idx, val = bwd_spec
        v = val.astype(dt) if val.dtype != dt else val
        k_width = int(idx.shape[0])
        if a_mat.ndim == 1:
            if k_width <= 8:
                out = a_mat[idx[0]] * v[0]
                for k in range(1, k_width):
                    out = out + a_mat[idx[k]] * v[k]
                return out
            out = jnp.sum(a_mat[idx[:8]] * v[:8], axis=0)
            for k0 in range(8, k_width, 8):
                k1 = min(k_width, k0 + 8)
                out = out + jnp.sum(a_mat[idx[k0:k1]] * v[k0:k1], axis=0)
            return out
        if k_width <= 8:
            out = a_mat[idx[0]] * v[0][:, None]
            for k in range(1, k_width):
                out = out + a_mat[idx[k]] * v[k][:, None]
            return out
        out = jnp.sum(a_mat[idx[:8]] * v[:8, :, None], axis=0)
        for k0 in range(8, k_width, 8):
            k1 = min(k_width, k0 + 8)
            out = out + jnp.sum(a_mat[idx[k0:k1]] * v[k0:k1, :, None], axis=0)
        return out
    if kind == "ell2":
        _, lo_ell, hi_ell, inv_perm = bwd_spec
        out_lo = _apply_sparse_right_spec_jax(a_mat, lo_ell, int(lo_ell[1].shape[1]))
        out_hi = _apply_sparse_right_spec_jax(a_mat, hi_ell, int(hi_ell[1].shape[1]))
        return jnp.concatenate([out_lo, out_hi], axis=0)[inv_perm]
    _, src, dst, val = bwd_spec
    v = val.astype(dt) if val.dtype != dt else val
    contrib = a_mat[src] * v if a_mat.ndim == 1 else a_mat[src] * v[:, None]
    return jax.ops.segment_sum(
        contrib, dst, num_segments=n_in, indices_are_sorted=True
    )


def _apply_sparse_right_jax(a_mat: jax.Array, sp: tuple) -> jax.Array:
    """Compute ``W @ a_mat`` directly from sparse ``sp`` for 1D ``(n_out,)`` or 2D ``(n_out, H)``."""
    _, bwd_spec, n_in, _ = sp
    return _apply_sparse_right_spec_jax(a_mat, bwd_spec, n_in)


def _reconstruct_dense_from_sparse(sp_np: tuple, dtype: Any) -> jax.Array:
    """Reconstruct dense ``(n_in, n_out)`` JAX array on demand from NumPy sparse spec."""
    fwd_spec, _, n_in, n_out = sp_np
    w = np.zeros((n_in, n_out), dtype=np.float64)

    def _fill_ell(ell_spec: tuple, col_map: np.ndarray) -> None:
        _, idx, val = ell_spec
        cols = np.broadcast_to(col_map[None, :], idx.shape)
        nz = val != 0.0
        w[idx[nz], cols[nz]] = val[nz]

    kind = fwd_spec[0]
    if kind == "ell":
        _fill_ell(fwd_spec, np.arange(n_out, dtype=np.int32))
    elif kind == "ell2":
        _, lo_ell, hi_ell, inv_perm = fwd_spec
        n_lo = int(lo_ell[1].shape[1])
        order = np.argsort(inv_perm)
        _fill_ell(lo_ell, order[:n_lo])
        _fill_ell(hi_ell, order[n_lo:])
    else:
        _, src, dst, val = fwd_spec
        np.add.at(w, (src, dst), val)
    return jnp.asarray(w, dtype=dtype) if dtype is not None else jnp.asarray(w)

def _compact_selector(indices: List[int], full_len: int) -> Any:
    """Return ``None`` (full range), ``slice`` (contiguous), or ``int32`` array."""
    if len(indices) == full_len and indices == list(range(full_len)):
        return None
    if indices == list(range(indices[0], indices[-1] + 1)):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return np.asarray(indices, dtype=np.int32)

def _build_consts(
    classic_cands: Dict[int, Tuple[str, Any, Any, float, int]],
    ext_cands: Dict[int, Tuple[str, Dict[tuple, float], float]],
    compiler: _SymbolicOrbitCompiler,
    block_of: np.ndarray,
    pair_idx: np.ndarray,
    saved_monos: int = 0,
    max_irr_deg: int = 0,
    k4_cands: Optional[Dict[int, Tuple[str, Tuple[int, ...], Tuple[int, int, int], float, int]]] = None,
) -> Optional[_Consts]:
    n_blocks = int(block_of.max()) + 1
    n_atoms = int(pair_idx.shape[0])
    c = _Consts()
    c.pair_idx = pair_idx
    c.n_blocks = n_blocks
    m_blk = np.zeros((n_blocks, n_atoms), dtype=np.float64)
    m_blk[block_of, np.arange(n_atoms)] = 1.0
    c.m_blk = np.ascontiguousarray(m_blk)
    c.m_blk_t = np.ascontiguousarray(m_blk.T)
    blk_slices_list: List[Tuple[int, int]] = []
    contiguous_sorted = True
    cursor = 0
    for b in range(n_blocks):
        atoms_b = np.flatnonzero(block_of == b)
        if (
            atoms_b.size == 0
            or int(atoms_b[0]) != cursor
            or not np.array_equal(atoms_b, np.arange(cursor, cursor + atoms_b.size))
        ):
            contiguous_sorted = False
            break
        blk_slices_list.append((cursor, cursor + int(atoms_b.size)))
        cursor += int(atoms_b.size)
    if contiguous_sorted and cursor == n_atoms:
        c.blk_slices = tuple(blk_slices_list)
        c.blk_split_pts = tuple(e for _, e in blk_slices_list[:-1])
    else:
        c.blk_slices = None
        c.blk_split_pts = None
    c.has_extended = bool(ext_cands)
    if k4_cands is None:
        k4_cands = {}

    slots = sorted(set(classic_cands) | set(ext_cands) | set(k4_cands))
    col_of = {s: i for i, s in enumerate(slots)}
    c.n_out = len(slots)

    # 1. Discover all reachable symbols (including intermediate ring factor orbits!)
    #    For every ring product ("R", layer, ck1, ck2) referenced by any accepted orbit,
    #    we must also materialize the exact injective scalar for ck1 (layer 1) and ck2 (layer-1).
    used_ring_prods: Dict[tuple, Tuple[int, tuple, tuple]] = {}
    needed_factor_ckeys: Dict[int, set] = defaultdict(set)  # layer -> set of ckeys

    def _visit_syms(sym_dict: Dict[tuple, float]) -> None:
        for sym in sym_dict:
            if sym[0] == "R" and sym not in used_ring_prods:
                layer, ck1, ck2 = compiler.ring_prods[sym]
                used_ring_prods[sym] = (layer, ck1, ck2)
                needed_factor_ckeys[1].add(ck1)
                l2, d2 = compiler.memo_inj[ck2]
                needed_factor_ckeys[l2].add(ck2)
                _, d1 = compiler.memo_inj[ck1]
                _visit_syms(d1)
                _visit_syms(d2)

    for slot in sorted(ext_cands):
        _visit_syms(ext_cands[slot][1])

    # Collect all connected symbols ("H", ...) and ("P", ...) referenced by ext_cands
    # OR by needed ring factors!
    all_ext_sym_dicts: List[Dict[tuple, float]] = [ext_cands[s][1] for s in sorted(ext_cands)]
    for lyr in sorted(needed_factor_ckeys):
        for ck in sorted(needed_factor_ckeys[lyr]):
            all_ext_sym_dicts.append(compiler.memo_inj[ck][1])

    # 2. Register all required cavity matrices E1, E2, E3, 2-hop arms, T, T_c5, hubs, pairs.
    p_max = 1
    c1_set: set[Tuple[int, int]] = set()
    c2_set: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    c3_set: set[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = set()
    arm_set: set[Tuple[int, int, tuple]] = set()
    t_base_set: set[Tuple[int, int, int]] = set()
    t_c5_set: set[Tuple[Tuple[int, int, int], int, int]] = set()
    need_offdiag = False

    def _reg_cav(leaves: tuple) -> None:
        nonlocal p_max
        if not leaves:
            return
        k = len(leaves)
        if k == 1:
            (p, blk) = leaves[0]
            c1_set.add((p, blk))
            p_max = max(p_max, p)
        elif k == 2:
            a, b = leaves
            c2_set.add((a, b))
            _reg_cav((a,))
            _reg_cav((b,))
            if a[1] == b[1]:
                _reg_cav(((a[0] + b[0], a[1]),))
        elif k == 3:
            a, b, d = leaves
            c3_set.add((a, b, d))
            _reg_cav((a, b))
            _reg_cav((d,))
            if a[1] == d[1]:
                _reg_cav(tuple(sorted(((a[0] + d[0], a[1]), b))))
            if b[1] == d[1]:
                _reg_cav(tuple(sorted((a, (b[0] + d[0], b[1])))))
        else:
            raise AssertionError(f"Unsupported cavity arity {k}")

    # Scan classic candidates
    for slot in sorted(classic_cands):
        _, hub_spec, pair_spec, _, mp = classic_cands[slot]
        p_max = max(p_max, mp)
        if pair_spec is not None:
            for _, factors in pair_spec[2]:
                for wg in (factors[1], factors[3]):
                    if wg is not None:
                        t_base_set.add(wg)

    # Scan extended symbols
    for sd in all_ext_sym_dicts:
        for sym in sd:
            tag = sym[0]
            if tag == "H":
                _, _, facs = sym
                for f in facs:
                    if f[0] == "S":
                        p_max = max(p_max, f[1])
                    else:  # ("A", w, c_u, cav_L)
                        arm_set.add((f[1], f[2], f[3]))
                        p_max = max(p_max, f[1])
                        _reg_cav(f[3])
            elif tag == "P":
                _, _, _, w_uv, wings, L, R = sym
                if w_uv == 0:
                    need_offdiag = True
                else:
                    p_max = max(p_max, w_uv)
                for wg in wings:
                    if wg[0] == "T":
                        t_base_set.add((wg[1], wg[2], wg[3]))
                        p_max = max(p_max, wg[1], wg[2])
                    else:  # ("C5", (w40, w34, c4), c3, w23)
                        t_base_set.add(wg[1])
                        t_c5_set.add((wg[1], wg[2], wg[3]))
                        p_max = max(p_max, wg[1][0], wg[1][1], wg[3])
                _reg_cav(L)
                _reg_cav(R)

    for _, _, _, _, max_p in k4_cands.values():
        p_max = max(p_max, max_p)

    c.p_max = p_max
    c.offdiag = (
        np.ascontiguousarray(1.0 - np.eye(n_atoms, dtype=np.float64))
        if need_offdiag
        else None
    )

    # Build cavity index tables: E_pool = [E1..., E2_cross..., E2_same..., E3_g0..., E3_g1..., E3_g2...]
    c1_list = sorted(c1_set)
    c1_map = {(k,): i for i, k in enumerate(c1_list)}
    if c1_list:
        c.c1_s = np.array([(p - 1) * n_blocks + blk for p, blk in c1_list], dtype=np.int32)
        c.c1_p = np.array([p - 1 for p, _ in c1_list], dtype=np.int32)
        c.c1_blk = np.array([blk for _, blk in c1_list], dtype=np.int32)
    else:
        c.c1_s = c.c1_p = c.c1_blk = None

    cav_map: Dict[tuple, int] = dict(c1_map)
    cur_cav = len(c1_list)

    c2_cross = sorted(k for k in c2_set if k[0][1] != k[1][1])
    c2_same = sorted(k for k in c2_set if k[0][1] == k[1][1])
    if c2_cross:
        c.c2_cross_a = np.array([cav_map[(k[0],)] for k in c2_cross], dtype=np.int32)
        c.c2_cross_b = np.array([cav_map[(k[1],)] for k in c2_cross], dtype=np.int32)
        for k in c2_cross:
            cav_map[k] = cur_cav
            cur_cav += 1
    else:
        c.c2_cross_a = c.c2_cross_b = None

    if c2_same:
        c.c2_same_a = np.array([cav_map[(k[0],)] for k in c2_same], dtype=np.int32)
        c.c2_same_b = np.array([cav_map[(k[1],)] for k in c2_same], dtype=np.int32)
        c.c2_same_sub = np.array(
            [cav_map[((k[0][0] + k[1][0], k[0][1]),)] for k in c2_same], dtype=np.int32
        )
        for k in c2_same:
            cav_map[k] = cur_cav
            cur_cav += 1
    else:
        c.c2_same_a = c.c2_same_b = c.c2_same_sub = None

    # E3 grouped by how many collisions d has with (a, b): 0, 1, or 2
    c3_0, c3_1, c3_2 = [], [], []
    for k in sorted(c3_set):
        a, b, d = k
        subs = []
        if a[1] == d[1]:
            subs.append(cav_map[tuple(sorted(((a[0] + d[0], a[1]), b)))])
        if b[1] == d[1]:
            subs.append(cav_map[tuple(sorted((a, (b[0] + d[0], b[1]))))])
        entry = (k, cav_map[(a, b)], cav_map[(d,)], subs)
        if len(subs) == 0:
            c3_0.append(entry)
        elif len(subs) == 1:
            c3_1.append(entry)
        else:
            c3_2.append(entry)

    if c3_0:
        c.c3_g0 = (
            np.array([e[1] for e in c3_0], dtype=np.int32),
            np.array([e[2] for e in c3_0], dtype=np.int32),
        )
        for e in c3_0:
            cav_map[e[0]] = cur_cav
            cur_cav += 1
    else:
        c.c3_g0 = None

    if c3_1:
        c.c3_g1 = (
            np.array([e[1] for e in c3_1], dtype=np.int32),
            np.array([e[2] for e in c3_1], dtype=np.int32),
            np.array([e[3][0] for e in c3_1], dtype=np.int32),
        )
        for e in c3_1:
            cav_map[e[0]] = cur_cav
            cur_cav += 1
    else:
        c.c3_g1 = None

    if c3_2:
        c.c3_g2 = (
            np.array([e[1] for e in c3_2], dtype=np.int32),
            np.array([e[2] for e in c3_2], dtype=np.int32),
            np.array([e[3][0] for e in c3_2], dtype=np.int32),
            np.array([e[3][1] for e in c3_2], dtype=np.int32),
        )
        for e in c3_2:
            cav_map[e[0]] = cur_cav
            cur_cav += 1
    else:
        c.c3_g2 = None

    c.n_cav_pool = cur_cav

    # Build 2-hop non-backtracking arms (appended onto S_ext after S_flat!)
    arm_list = sorted(arm_set)
    arm_map: Dict[tuple, int] = {}
    s_ext_arm_offset = 1 + p_max * n_blocks
    if arm_list:
        c.arm_w = np.array([w - 1 for w, _, _ in arm_list], dtype=np.int32)
        c.arm_cu = np.array([cu for _, cu, _ in arm_list], dtype=np.int32)
        c.arm_e = np.array([cav_map[L] for _, _, L in arm_list], dtype=np.int32)
        for idx, ak in enumerate(arm_list):
            arm_map[ak] = s_ext_arm_offset + idx
    else:
        c.arm_w = c.arm_cu = c.arm_e = None

    def _s_ext_id(fac: tuple) -> int:
        if fac[0] == "S":
            return 1 + (fac[1] - 1) * n_blocks + fac[2]
        return arm_map[(fac[1], fac[2], fac[3])]

    # Build T_base and T_c5 maps
    t_keys = sorted(t_base_set, key=lambda k: (k[2], k[1], k[0]))
    t_map: Dict[tuple, int] = {("T", k[0], k[1], k[2]): i for i, k in enumerate(t_keys)}
    c.k_t_base = len(t_keys)

    # Order T_c5 grouped by w23 so each w23 executes in ONE batched GEMM
    c5_by_w: Dict[int, List[Tuple[Tuple[int, int, int], int, int]]] = defaultdict(list)
    for wg_t2, c3, w23 in sorted(t_c5_set):
        c5_by_w[w23].append((wg_t2, c3, w23))
    t_c5_plan = []
    cur_t = c.k_t_base
    for w23 in sorted(c5_by_w):
        grp = c5_by_w[w23]
        t_src = np.array([t_map[("T", g[0][0], g[0][1], g[0][2])] for g in grp], dtype=np.int32)
        c3_src = np.array([g[1] for g in grp], dtype=np.int32)
        t_c5_plan.append((w23 - 1, t_src, c3_src))
        for g in grp:
            t_map[("C5", g[0], g[1], g[2])] = cur_t
            cur_t += 1
    c.t_c5_plan = tuple(t_c5_plan)
    c.k_t = cur_t

    # 3. Collect all connected hub and pair features across classic + extended + ring factors.
    hub_map: Dict[tuple, int] = {}
    mask_map: Dict[tuple, int] = {}
    classic_pair_set: set[tuple] = set()
    cav_pair_set: set[tuple] = set()
    bi_pair_set: set[tuple] = set()  # (lkey, rkey) for two-sided cavity pairs

    # Track per-column contributions into unified feature rows:
    # We map each ("H", ...) and ("P", ...) symbol to a connected feature key first.
    hub_sym_to_row: Dict[tuple, int] = {}
    pair_sym_to_key: Dict[tuple, Tuple[bool, tuple, int]] = {}  # sym -> (is_classic, pkey, mid)

    # Classic candidates -> hub_entries & classic_pair_notes
    classic_hub_notes: List[Tuple[int, int, float]] = []
    classic_pair_notes: List[Tuple[tuple, int, int, float]] = []
    for slot in sorted(classic_cands):
        _, hub_spec, pair_spec, inv_aut, _ = classic_cands[slot]
        col = col_of[slot]
        if hub_spec is not None:
            c_hub, terms = hub_spec
            for coef, factors in terms:
                s_ids = tuple(sorted(1 + (f[0] - 1) * n_blocks + f[1] for f in factors))
                tid = hub_map.setdefault(s_ids, len(hub_map))
                classic_hub_notes.append((tid * n_blocks + c_hub, col, coef * inv_aut))
        else:
            c0, c1, terms = pair_spec
            mid = mask_map.setdefault((c0, c1), len(mask_map))
            for coef, factors in terms:
                a_e, wg, sp, wg2 = factors
                t1 = t_map[("T", wg[0], wg[1], wg[2])]
                t2 = t_map[("T", wg2[0], wg2[1], wg2[2])] if wg2 is not None else -1
                sid = 1 + (sp[0] - 1) * n_blocks + sp[1] if sp is not None else -1
                pkey = (a_e, t1, t2, sid)
                classic_pair_set.add(pkey)
                classic_pair_notes.append((pkey, mid, col, coef * inv_aut))

    # Extended symbols -> register into hub_map & cav_pair_set
    for sd in all_ext_sym_dicts:
        for sym in sd:
            tag = sym[0]
            if tag == "H":
                if sym not in hub_sym_to_row:
                    _, c_hub, facs = sym
                    s_ids = tuple(sorted(_s_ext_id(f) for f in facs))
                    tid = hub_map.setdefault(s_ids, len(hub_map))
                    hub_sym_to_row[sym] = tid * n_blocks + c_hub
            elif tag == "P":
                if sym not in pair_sym_to_key:
                    _, c_u, c_v, w_uv, wings, L, R = sym
                    t_ids = tuple(sorted(t_map[wg] for wg in wings))
                    eL = cav_map[L] if L else -1
                    eR = cav_map[R] if R else -1
                    # Reuse classic Form A / Form C when w_uv > 0, no cavity, 1-2 wings!
                    if w_uv > 0 and eL < 0 and eR < 0 and 1 <= len(t_ids) <= 2:
                        mid = mask_map.setdefault((c_u, c_v), len(mask_map))
                        pkey = (w_uv, t_ids[0], t_ids[1] if len(t_ids) == 2 else -1, -1)
                        classic_pair_set.add(pkey)
                        pair_sym_to_key[sym] = ("cls", pkey, mid)
                    elif eL >= 0 and eR >= 0:
                        # Two-sided cavity pair -> Bilinear GEMM Q_dyn @ R_dyn^T.
                        lkey = (c_u, w_uv, t_ids, eL)
                        rkey = (c_v, eR)
                        bi_pair_set.add((lkey, rkey))
                        pair_sym_to_key[sym] = ("bi", lkey, rkey)
                    else:
                        mid = mask_map.setdefault((c_u, c_v), len(mask_map))
                        cpkey = (w_uv, t_ids, eL, eR)
                        cav_pair_set.add(cpkey)
                        pair_sym_to_key[sym] = ("cav", cpkey, mid)

    # Order classic pair keys [Form A, Form B, Form C], followed by cav_pair_groups!
    keys_a = sorted(k for k in classic_pair_set if k[2] < 0 and k[3] < 0)
    keys_b = sorted(k for k in classic_pair_set if k[2] < 0 and k[3] >= 0)
    keys_c = sorted(k for k in classic_pair_set if k[2] >= 0 and k[3] < 0)
    classic_keys = keys_a + keys_b + keys_c
    classic_pair_map = {k: i for i, k in enumerate(classic_keys)}

    # Classic/1-sided cavity pairs stay on the single-mask path (eR < 0 always
    # after canonical 2-hub orientation), so has_eR is never set here.
    cav_by_sig: Dict[Tuple[bool, int, bool], List[tuple]] = defaultdict(list)
    for k in sorted(cav_pair_set):
        w_uv, t_ids, eL, eR = k
        assert eR < 0
        cav_by_sig[(w_uv > 0, len(t_ids), eL >= 0)].append(k)

    cav_pair_map: Dict[tuple, int] = {}
    cav_pair_groups = []
    cur_pair_idx = len(classic_keys)
    for sig in sorted(cav_by_sig):
        has_edge, n_wings, has_eL = sig
        grp = cav_by_sig[sig]
        g_a = np.array([k[0] - 1 for k in grp], dtype=np.int32) if has_edge else None
        g_ts = tuple(
            np.array([k[1][r] for k in grp], dtype=np.int32) for r in range(n_wings)
        )
        g_eL = np.array([k[2] for k in grp], dtype=np.int32) if has_eL else None
        cav_pair_groups.append((has_edge, n_wings, has_eL, g_a, g_ts, g_eL))
        for k in grp:
            cav_pair_map[k] = cur_pair_idx
            cur_pair_idx += 1

    # Two-sided cavity pairs: left rows Q_dyn grouped by (has_edge, n_wings),
    # right rows R_dyn keyed by (c_v, eR); contracted by one dense GEMM.
    bi_L_by_sig: Dict[Tuple[bool, int], set] = defaultdict(set)
    for lk, _ in bi_pair_set:
        bi_L_by_sig[(lk[1] > 0, len(lk[2]))].add(lk)
    bi_L_list: List[tuple] = []
    bi_L_groups = []
    for sig in sorted(bi_L_by_sig):
        has_edge, n_wings = sig
        grp = sorted(bi_L_by_sig[sig])
        g_a = np.array([k[1] - 1 for k in grp], dtype=np.int32) if has_edge else None
        g_ts = tuple(
            np.array([k[2][r] for k in grp], dtype=np.int32) for r in range(n_wings)
        )
        g_eL = np.array([k[3] for k in grp], dtype=np.int32)
        g_cu = np.array([k[0] for k in grp], dtype=np.int32)
        bi_L_groups.append((has_edge, n_wings, g_a, g_ts, g_eL, g_cu))
        bi_L_list.extend(grp)
    bi_L_map = {k: i for i, k in enumerate(bi_L_list)}
    bi_R_list = sorted({rk for _, rk in bi_pair_set})
    bi_R_map = {k: i for i, k in enumerate(bi_R_list)}
    n_bi_L = len(bi_L_list)
    n_bi_R = len(bi_R_list)
    bi_flat = sorted(bi_L_map[lk] * n_bi_R + bi_R_map[rk] for lk, rk in bi_pair_set)
    bi_used = np.asarray(bi_flat, dtype=np.int32)
    bi_compact = np.full(n_bi_L * n_bi_R, -1, dtype=np.int32)
    bi_compact[bi_used] = np.arange(bi_used.size, dtype=np.int32)
    n_bi_feat = int(bi_used.size)

    c.n_hub = len(hub_map)
    c.n_pair = cur_pair_idx
    c.n_mask = len(mask_map)
    n_hub_rows = c.n_hub * n_blocks
    n_pair_rows = c.n_pair * c.n_mask if c.n_pair else 0

    def _pair_row(sym: tuple) -> int:
        kind, pk, mid = pair_sym_to_key[sym]
        pidx = classic_pair_map[pk] if kind == "cls" else cav_pair_map[pk]
        return pidx * c.n_mask + mid

    # Determine which connected hub/pair rows are actually referenced anywhere
    # (either by outputs OR by incremental ring factor projections).
    used_h_mask = np.zeros(n_hub_rows, dtype=bool)
    used_p_mask = np.zeros(n_pair_rows, dtype=bool)
    for r, _, wt in classic_hub_notes:
        if wt != 0.0:
            used_h_mask[r] = True
    for pk, mid, _, wt in classic_pair_notes:
        if wt != 0.0:
            used_p_mask[classic_pair_map[pk] * c.n_mask + mid] = True
    for sd in all_ext_sym_dicts:
        for sym, wt in sd.items():
            if wt == 0.0:
                continue
            if sym[0] == "H":
                used_h_mask[hub_sym_to_row[sym]] = True
            elif sym[0] == "P":
                if pair_sym_to_key[sym][0] != "bi":
                    used_p_mask[_pair_row(sym)] = True

    # Compact hub_cols and pair arrays
    if c.n_hub:
        arity = max(len(k) for k in hub_map)
        hub_idx = np.zeros((c.n_hub, arity), dtype=np.int32)
        for s_ids, tid in hub_map.items():
            for r, sid in enumerate(s_ids):
                hub_idx[tid, r] = sid
        c.hub_cols = tuple(np.ascontiguousarray(hub_idx[:, r]) for r in range(arity))
        h_used = np.flatnonzero(used_h_mask).astype(np.int32)
        c.h_used = h_used
        c.h_all_used = bool(h_used.size == n_hub_rows)
        h_compact = np.full(n_hub_rows, -1, dtype=np.int32)
        h_compact[h_used] = np.arange(h_used.size, dtype=np.int32)
        n_h_feat = int(h_used.size)
    else:
        c.hub_cols = ()
        c.h_used = None
        c.h_all_used = True
        h_compact = np.zeros(0, dtype=np.int32)
        n_h_feat = 0

    if c.k_t_base > 0:
        # Build bare T plan (reused identically from classic Star-Chord).
        # Independent of c.n_pair: bilinear two-sided cavity pairs may need T
        # wings even when no classic/1-sided pair rows exist.
        by_blk: Dict[int, Dict[int, List[int]]] = {}
        for p_val, q_val, blk_c in t_keys:
            by_blk.setdefault(blk_c, {}).setdefault(q_val - 1, []).append(p_val - 1)
        t_plan = []
        t_export_plan = []
        for blk_c, q_dict in by_blk.items():
            atoms_c = np.flatnonzero(block_of == blk_c).tolist()
            sel_c = _compact_selector(atoms_c, n_atoms)
            col_idx = (
                None
                if len(atoms_c) == n_atoms and atoms_c == list(range(n_atoms))
                else np.asarray(atoms_c, dtype=np.int32)
            )
            n_c = len(atoms_c)
            blk_groups = []
            export_groups = []
            for q_idx, p_list in q_dict.items():
                g_len = len(p_list)
                p_sel = int(p_list[0]) if g_len == 1 else _compact_selector(p_list, p_max)
                blk_groups.append((int(q_idx), p_sel, g_len))
                export_groups.append((int(q_idx), tuple(int(p) for p in p_list)))
            t_plan.append((sel_c, n_c, tuple(blk_groups)))
            t_export_plan.append((col_idx, tuple(export_groups)))
        c.t_plan = tuple(t_plan)
        c.t_export_plan = tuple(t_export_plan)
    else:
        c.t_plan = ()
        c.t_export_plan = ()

    if c.n_pair:
        if keys_a:
            c.fa_a = np.array([k[0] - 1 for k in keys_a], dtype=np.int32)
            c.fa_t1 = np.array([k[1] for k in keys_a], dtype=np.int32)
        else:
            c.fa_a = c.fa_t1 = None
        if keys_b:
            c.fb_a = np.array([k[0] - 1 for k in keys_b], dtype=np.int32)
            c.fb_t1 = np.array([k[1] for k in keys_b], dtype=np.int32)
            c.fb_sp = np.array([k[3] for k in keys_b], dtype=np.int32)
        else:
            c.fb_a = c.fb_t1 = c.fb_sp = None
        if keys_c:
            c.fc_a = np.array([k[0] - 1 for k in keys_c], dtype=np.int32)
            c.fc_t1 = np.array([k[1] for k in keys_c], dtype=np.int32)
            c.fc_t2 = np.array([k[2] for k in keys_c], dtype=np.int32)
        else:
            c.fc_a = c.fc_t1 = c.fc_t2 = None
        c.cav_pair_groups = tuple(cav_pair_groups)

        masks = np.zeros((c.n_mask, n_atoms * n_atoms), dtype=np.float64)
        pmask_flat = np.empty(c.n_mask, dtype=np.int32)
        for (c0, c1), mid in mask_map.items():
            masks[mid] = (m_blk[c0][:, None] * m_blk[c1][None, :]).reshape(-1)
            pmask_flat[mid] = c0 * n_blocks + c1
        c.pmask_t = np.ascontiguousarray(masks.T)
        p_used = np.flatnonzero(used_p_mask).astype(np.int32)
        c.p_used = p_used
        c.p_all_used = bool(p_used.size == n_pair_rows)
        c.pmask_flat_idx = pmask_flat
        p_used_blk = (p_used // c.n_mask) * (n_blocks * n_blocks) + pmask_flat[
            p_used % c.n_mask
        ]
        c.p_used_blk = np.ascontiguousarray(p_used_blk, dtype=np.int32)
        c.p_blk_identity = bool(
            c.p_all_used
            and c.n_mask == n_blocks * n_blocks
            and np.array_equal(pmask_flat, np.arange(n_blocks * n_blocks, dtype=np.int32))
        )
        p_compact = np.full(n_pair_rows, -1, dtype=np.int32)
        p_compact[p_used] = np.arange(p_used.size, dtype=np.int32)
        n_p_feat = int(p_used.size)
    else:
        c.fa_a = c.fa_t1 = None
        c.fb_a = c.fb_t1 = c.fb_sp = None
        c.fc_a = c.fc_t1 = c.fc_t2 = None
        c.cav_pair_groups = ()
        c.pmask_t = None
        c.p_used = None
        c.p_all_used = True
        c.pmask_flat_idx = None
        c.p_used_blk = None
        c.p_blk_identity = False
        p_compact = np.zeros(0, dtype=np.int32)
        n_p_feat = 0

    c.n_bi_L = n_bi_L
    c.n_bi_R = n_bi_R
    c.bi_L_groups = tuple(bi_L_groups)
    c.bi_r_eR = (
        np.array([k[1] for k in bi_R_list], dtype=np.int32) if bi_R_list else None
    )
    c.bi_r_cv = (
        np.array([k[0] for k in bi_R_list], dtype=np.int32) if bi_R_list else None
    )
    c.bi_used = bi_used if bi_used.size else None
    c.bi_all_used = bool(bi_used.size == n_bi_L * n_bi_R)

    if n_bi_L > 0 and c.blk_slices is not None and n_blocks > 1:
        # Group Q_dyn rows strictly by c_u and R_dyn rows by c_v so each (c_u, c_v)
        # sub-GEMM contracts ONLY the nonzero (M_{c_u} * M_{c_v}) block (up to 9x fewer FLOPs).
        bi_L_by_cu_sig: Dict[int, Dict[Tuple[bool, int], List[tuple]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for lk in bi_L_list:
            bi_L_by_cu_sig[lk[0]][(lk[1] > 0, len(lk[2]))].append(lk)
        bi_R_by_cv: Dict[int, List[tuple]] = defaultdict(list)
        for rk in bi_R_list:
            bi_R_by_cv[rk[0]].append(rk)
        active_cu_cv = {(lk[0], rk[0]) for lk, rk in bi_pair_set}

        cu_entries = []
        r_entries: Dict[int, Tuple[np.ndarray, List[int]]] = {}
        for c_v, rks in sorted(bi_R_by_cv.items()):
            r_entries[c_v] = (
                np.array([rk[1] for rk in rks], dtype=np.int32),
                [bi_R_map[rk] for rk in rks],
            )
        flat_pos: Dict[int, int] = {}
        out_cursor = 0
        for c_u in sorted(bi_L_by_cu_sig):
            sig_dict = bi_L_by_cu_sig[c_u]
            sub_groups = []
            l_orig_ids: List[int] = []
            for sig in sorted(sig_dict):
                has_edge, n_wings = sig
                grp = sig_dict[sig]
                g_a = np.array([k[1] - 1 for k in grp], dtype=np.int32) if has_edge else None
                g_ts = tuple(
                    np.array([k[2][r] for k in grp], dtype=np.int32) for r in range(n_wings)
                )
                g_eL = np.array([k[3] for k in grp], dtype=np.int32)
                sub_groups.append((has_edge, n_wings, g_a, g_ts, g_eL))
                l_orig_ids.extend(bi_L_map[k] for k in grp)
            cv_targets = []
            for c_v in sorted(r_entries):
                if (c_u, c_v) not in active_cu_cv:
                    continue
                r_eR_cv, r_orig_ids = r_entries[c_v]
                cv_targets.append((c_v, r_eR_cv, len(r_orig_ids)))
                for li in l_orig_ids:
                    for ri in r_orig_ids:
                        flat_pos[li * n_bi_R + ri] = out_cursor
                        out_cursor += 1
            cu_entries.append((c_u, len(l_orig_ids), tuple(sub_groups), tuple(cv_targets)))
        c.bi_blk_plan = tuple(cu_entries)
        c.bi_blk_gather = np.array([flat_pos[fid] for fid in bi_flat], dtype=np.int32)
    else:
        c.bi_blk_plan = None
        c.bi_blk_gather = None

    n_conn_feat = n_h_feat + n_p_feat + n_bi_feat

    # 4. Build incremental ring layers (layer = 2, 3, ..., max_layer).
    #    Running feature vector grows as:
    #      feat_1 = [h_feat, p_feat]  (len n_conn_feat)
    #      feat_2 = [feat_1, prod_2]  (len n_conn_feat + n_prod_2)
    #      feat_3 = [feat_2, prod_3]  ...
    sym_to_feat_idx: Dict[tuple, int] = {}
    for sym, r in hub_sym_to_row.items():
        if used_h_mask[r]:
            sym_to_feat_idx[sym] = int(h_compact[r])
    for sym in pair_sym_to_key:
        kind, k1, k2 = pair_sym_to_key[sym]
        if kind == "bi":
            flat = bi_L_map[k1] * n_bi_R + bi_R_map[k2]
            if bi_compact[flat] >= 0:
                sym_to_feat_idx[sym] = n_h_feat + n_p_feat + int(bi_compact[flat])
        else:
            r = _pair_row(sym)
            if used_p_mask[r]:
                sym_to_feat_idx[sym] = n_h_feat + int(p_compact[r])

    prods_by_layer: Dict[int, List[tuple]] = defaultdict(list)
    for rsym, (lyr, _, _) in used_ring_prods.items():
        prods_by_layer[lyr].append(rsym)

    ring_layers = []
    cur_feat_len = n_conn_feat
    fac_idx_by_layer: Dict[int, Dict[tuple, int]] = {}
    if prods_by_layer:
        # Build factor projection for layer 1 (connected factors needed by layers >= 2)
        fac1_list = sorted(needed_factor_ckeys[1])
        fac1_map = {ck: i for i, ck in enumerate(fac1_list)}
        fac_idx_by_layer[1] = fac1_map
        w_fac1 = np.zeros((n_conn_feat, len(fac1_list)), dtype=np.float64)
        for fac_idx, ck in enumerate(fac1_list):
            _, sd = compiler.memo_inj[ck]
            for sym, wt in sd.items():
                w_fac1[sym_to_feat_idx[sym], fac_idx] += wt
        w_fac1 = np.ascontiguousarray(w_fac1)

        max_lyr = max(prods_by_layer)
        for lyr in range(2, max_lyr + 1):
            plist = sorted(prods_by_layer[lyr])
            if lyr == 2:
                w_prev = w_fac1
                pa = np.array([fac1_map[compiler.ring_prods[s][1]] for s in plist], dtype=np.int32)
                pb = np.array([fac1_map[compiler.ring_prods[s][2]] for s in plist], dtype=np.int32)
                ring_layers.append((lyr, w_prev, pa, pb))
            else:
                # Project layer (lyr - 1) factors from current accumulated feat_(lyr-1)
                fac_prev_list = sorted(needed_factor_ckeys[lyr - 1])
                fac_prev_map = {ck: i for i, ck in enumerate(fac_prev_list)}
                fac_idx_by_layer[lyr - 1] = fac_prev_map
                w_prev = np.zeros((cur_feat_len, len(fac_prev_list)), dtype=np.float64)
                for fac_idx, ck in enumerate(fac_prev_list):
                    _, sd = compiler.memo_inj[ck]
                    for sym, wt in sd.items():
                        w_prev[sym_to_feat_idx[sym], fac_idx] += wt
                w_prev = np.ascontiguousarray(w_prev)
                pa = np.array([fac1_map[compiler.ring_prods[s][1]] for s in plist], dtype=np.int32)
                pb = np.array([fac_prev_map[compiler.ring_prods[s][2]] for s in plist], dtype=np.int32)
                ring_layers.append((lyr, w_prev, pa, pb))
            for rsym in plist:
                sym_to_feat_idx[rsym] = cur_feat_len
                cur_feat_len += 1

    c.ring_layers = tuple(ring_layers)
    c.ring_sparse = tuple(_compile_sparse_linear(wp) for _, wp, _, _ in ring_layers)

    # 4b. Compile zero-cancellation 6-edge K_4 clique feature groups (appended after ring_layers).
    k4_feat_offset = cur_feat_len
    k4_feat_map: Dict[Tuple[Tuple[int, ...], Tuple[int, int, int]], int] = {}
    k4_groups_list = []
    k4_peak_elems = 0
    if k4_cands:
        blk_sizes_arr = np.bincount(block_of, minlength=n_blocks).astype(np.int64)
        by_core: Dict[Tuple[int, ...], set] = defaultdict(set)
        for _, core_key, outer_key, _, _ in k4_cands.values():
            by_core[core_key].add(outer_key)
        for core_key in sorted(by_core):
            b0, b1, b2, b3, s2, c12, c23 = core_key
            m0 = int(blk_sizes_arr[b0])
            m1 = int(blk_sizes_arr[b1])
            m2 = int(blk_sizes_arr[b2])
            m3 = int(blk_sizes_arr[b3])
            chunk_i = max(1, 32_768 // max(1, m1 * m3))
            mc_max = min(m0, chunk_i)
            k4_peak_elems = max(k4_peak_elems, mc_max * (m2 * m3 + 2 * m1 * m3))
            by_c31: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            for s1, s3, c31 in sorted(by_core[core_key]):
                by_c31[c31].append((s1, s3))
            c31_subs = []
            for c31 in sorted(by_c31):
                pairs_0 = []
                for s1, s3 in by_c31[c31]:
                    k4_feat_map[(core_key, (s1, s3, c31))] = cur_feat_len
                    cur_feat_len += 1
                    pairs_0.append((s1 - 1, s3 - 1))
                c31_subs.append((c31 - 1, tuple(pairs_0)))
            k4_groups_list.append(
                (b0, b1, b2, b3, s2 - 1, c12 - 1, c23 - 1, chunk_i, tuple(c31_subs))
            )
        c.k4_groups = tuple(k4_groups_list)
        blk_indices = tuple(
            np.flatnonzero(block_of == b).astype(np.int32) for b in range(n_blocks)
        )
        c.k4_blk_idx = None if c.blk_slices is not None else blk_indices
        # Export-safe 0/1 transpose selector matrices (N, M_b) used only when avoid_slice=True.
        sel_t = []
        for idx_b in blk_indices:
            mat = np.zeros((n_atoms, int(idx_b.size)), dtype=np.float64)
            mat[idx_b, np.arange(idx_b.size)] = 1.0
            sel_t.append(np.ascontiguousarray(mat))
        c.k4_sel_t = tuple(sel_t)
    else:
        c.k4_groups = ()
        c.k4_blk_idx = None
        c.k4_sel_t = None

    c.n_feat_all = cur_feat_len

    # 5. Assemble final unified linear readout W of shape (cur_feat_len, n_out).
    # Reject a blow-up before allocating the dense FP64 matrix or transferring it to JAX.
    if (
        saved_monos > 0
        and max_irr_deg > 0
        and not _star_chord_readout_is_profitable(
            cur_feat_len, c.n_out, saved_monos, max_irr_deg
        )
    ):
        return None
    w = np.zeros((cur_feat_len, c.n_out), dtype=np.float64)
    for r, col, wt in classic_hub_notes:
        w[int(h_compact[r]), col] += wt
    for pk, mid, col, wt in classic_pair_notes:
        w[n_h_feat + int(p_compact[classic_pair_map[pk] * c.n_mask + mid]), col] += wt
    for slot in sorted(ext_cands):
        _, sd, inv_aut = ext_cands[slot]
        col = col_of[slot]
        for sym, wt in sd.items():
            w[sym_to_feat_idx[sym], col] += wt * inv_aut
    for slot in sorted(k4_cands):
        _, core_key, outer_key, inv_aut, _ = k4_cands[slot]
        w[k4_feat_map[(core_key, outer_key)], col_of[slot]] += inv_aut

    c.w = np.ascontiguousarray(w)
    c.w_sparse = _compile_sparse_linear(c.w)
    n2 = n_atoms * n_atoms
    c.peak_elems_per_frame = int(
        (c.p_max + c.k_t + c.n_cav_pool + c.n_pair) * n2
        + (c.n_bi_L * n2) // max(1, n_blocks)
        + c.n_hub * n_atoms
        + k4_peak_elems
        + c.n_feat_all * 2
        + c.n_out
    )
    return c


def _mm(xp, a, b, prec, mm_fn=None):
    if mm_fn is not None:
        return mm_fn(a, b)
    if prec is not None:
        return xp.matmul(a, b, precision=prec)
    return xp.matmul(a, b)

def _forward_features(
    xp,
    y,
    c: _Consts,
    prec=None,
    mm_fn=None,
    active_mm_fn=None,
    avoid_slice: bool = False,
    track_bounds: bool = False,
    is_gpu: bool = False,
):
    """Evaluate all compiled contraction features ``(..., n_feat_all)``.

    When ``track_bounds=True`` (NumPy compile-time verification only), also returns
    a conservative upper bound on intermediate cancellation magnitudes per feature.
    """
    dt = y.dtype
    shp = y.shape[:-1]
    n_atoms = int(c.pair_idx.shape[0])
    y_pad = xp.concatenate([xp.zeros(shp + (1,), dtype=dt), y], axis=-1)
    Y1 = y_pad[..., c.pair_idx]  # (..., N, N), exact 0 on diagonal
    powers = [Y1]
    for _ in range(1, c.p_max):
        powers.append(powers[-1] * Y1)
    Yp = xp.stack(powers, axis=-3)  # (..., P, N, N)

    m_blk_t = c.m_blk_t.astype(dt) if c.m_blk_t.dtype != dt else c.m_blk_t
    m_blk = c.m_blk.astype(dt) if c.m_blk.dtype != dt else c.m_blk
    t_mm = active_mm_fn if active_mm_fn is not None else mm_fn

    # On GPU in FP32 (63+ TFLOP/s SGEMM), 2-block dense m_blk_t/pmask_t SGEMM beats
    # launching separate split+reduce kernels; in FP64, on CPU, and for >=3 blocks,
    # block-split zero-elimination wins across the board. Under GPU forward-over-reverse
    # AD (b=1 analytical Hessian), multi-block plans with internal ring layers suffer
    # XLA HLO blowup and tiny-kernel launch overhead from split+stack/ELLPACK-JVP, so
    # keeping dense GEMM there cuts both Hessian latency and JIT compile time (3x-6x)
    # without altering any E / E+F / descriptor / CPU path.
    in_gpu_jvp = is_gpu and xp is jnp and has_jvp_tracer(y)
    has_rings = bool(c.ring_layers)
    use_blk_split = (
        (not avoid_slice)
        and (c.blk_split_pts is not None)
        and not (is_gpu and xp is jnp and dt == jnp.float32 and c.n_blocks <= 2)
        and not (in_gpu_jvp and has_rings and c.n_blocks >= 3)
    )
    use_bi_blk = (
        use_blk_split
        and (c.bi_blk_plan is not None)
        and not (in_gpu_jvp and has_rings)
    )
    need_S = (
        bool(c.n_hub)
        or (c.fb_a is not None)
        or (c.c1_s is not None)
    )
    if need_S:
        if use_blk_split:
            if c.n_blocks == 1:
                S_flat = xp.sum(Yp, axis=-1)
            else:
                s_chunks = xp.split(Yp, c.blk_split_pts, axis=-1)
                S_flat = xp.stack(
                    [xp.sum(ch, axis=-1) for ch in s_chunks], axis=-2
                ).reshape(shp + (c.p_max * c.n_blocks, n_atoms))
        else:
            S = _mm(xp, Yp.reshape((-1, n_atoms)), m_blk_t, prec, mm_fn).reshape(
                shp + (c.p_max, n_atoms, c.n_blocks)
            )
            S_flat = xp.moveaxis(S, -1, -2).reshape(shp + (c.p_max * c.n_blocks, n_atoms))

    # Build directed cavity star matrices E_pool = [E1, E2_cross, E2_same, E3...]
    E_pool = None
    E_pool_T = None
    if c.c1_s is not None:
        e_parts = []
        E1 = (
            S_flat[..., c.c1_s, :, None]
            - Yp[..., c.c1_p, :, :] * m_blk[c.c1_blk][:, None, :]
        )
        e_parts.append(E1)
        if c.c2_cross_a is not None:
            e_parts.append(E1[..., c.c2_cross_a, :, :] * E1[..., c.c2_cross_b, :, :])
        if c.c2_same_a is not None:
            e_parts.append(
                E1[..., c.c2_same_a, :, :] * E1[..., c.c2_same_b, :, :]
                - E1[..., c.c2_same_sub, :, :]
            )
        E12 = e_parts[0] if len(e_parts) == 1 else xp.concatenate(e_parts, axis=-3)
        e3_parts = []
        if c.c3_g0 is not None:
            a3, b3 = c.c3_g0
            e3_parts.append(E12[..., a3, :, :] * E1[..., b3, :, :])
        if c.c3_g1 is not None:
            a3, b3, s1 = c.c3_g1
            e3_parts.append(
                E12[..., a3, :, :] * E1[..., b3, :, :] - E12[..., s1, :, :]
            )
        if c.c3_g2 is not None:
            a3, b3, s1, s2 = c.c3_g2
            e3_parts.append(
                E12[..., a3, :, :] * E1[..., b3, :, :]
                - E12[..., s1, :, :]
                - E12[..., s2, :, :]
            )
        E_pool = E12 if not e3_parts else xp.concatenate([E12] + e3_parts, axis=-3)
        E_pool_T = xp.swapaxes(E_pool, -1, -2)

    # Build S_ext = [ones, S_flat, H_arm]
    if c.n_hub or c.fb_a is not None:
        s_parts = [xp.ones(shp + (1, n_atoms), dtype=dt), S_flat]
        if c.arm_w is not None:
            # H_arm[r] = sum_u m_blk[c_u, u] * Y^(w)[r, u] * E_pool[e, u, r]
            arm_mat = (
                Yp[..., c.arm_w, :, :]
                * E_pool_T[..., c.arm_e, :, :]
                * m_blk[c.arm_cu][:, None, :]
            )
            s_parts.append(xp.sum(arm_mat, axis=-1))
        S_ext = xp.concatenate(s_parts, axis=-2)

    feats = []
    if c.n_hub:
        H = S_ext[..., c.hub_cols[0], :]
        for col in c.hub_cols[1:]:
            H = H * S_ext[..., col, :]
        if use_blk_split:
            if c.n_blocks == 1:
                h_feat = xp.sum(H, axis=-1)
            else:
                h_chunks = xp.split(H, c.blk_split_pts, axis=-1)
                h_feat = xp.stack(
                    [xp.sum(ch, axis=-1) for ch in h_chunks], axis=-1
                ).reshape(shp + (c.n_hub * c.n_blocks,))
        else:
            h_feat = _mm(xp, H.reshape((-1, n_atoms)), m_blk_t, prec, mm_fn).reshape(
                shp + (c.n_hub * c.n_blocks,)
            )
        feats.append(h_feat if c.h_all_used else h_feat[..., c.h_used])

    T = None
    if c.k_t_base > 0:
        t_parts = []
        if avoid_slice:
            for col_idx, export_groups in c.t_export_plan:
                powers_c = (
                    powers
                    if col_idx is None
                    else [p_mat[..., col_idx] for p_mat in powers]
                )
                for q_idx, p_tuple in export_groups:
                    R = xp.swapaxes(powers_c[q_idx], -1, -2)
                    g_len = len(p_tuple)
                    if g_len == 1:
                        L = powers_c[p_tuple[0]]
                        T_g = _mm(xp, L, R, prec, t_mm)[..., None, :, :]
                    else:
                        L = xp.concatenate([powers_c[p] for p in p_tuple], axis=-2)
                        T_g = _mm(xp, L, R, prec, t_mm).reshape(
                            shp + (g_len, n_atoms, n_atoms)
                        )
                    t_parts.append(T_g)
        else:
            for sel_c, n_c, blk_groups in c.t_plan:
                Yp_c = Yp if sel_c is None else Yp[..., sel_c]
                for q_idx, p_sel, g_len in blk_groups:
                    R = xp.swapaxes(Yp_c[..., q_idx, :, :], -1, -2)
                    if g_len == 1:
                        L = Yp_c[..., p_sel, :, :]
                        T_g = _mm(xp, L, R, prec, t_mm)[..., None, :, :]
                    else:
                        L = Yp_c if p_sel is None else Yp_c[..., p_sel, :, :]
                        L = L.reshape(shp + (g_len * n_atoms, n_c))
                        T_g = _mm(xp, L, R, prec, t_mm).reshape(
                            shp + (g_len, n_atoms, n_atoms)
                        )
                    t_parts.append(T_g)
        T_base = t_parts[0] if len(t_parts) == 1 else xp.concatenate(t_parts, axis=-3)
        if c.t_c5_plan:
            c5_parts = [T_base]
            for p_idx, t_src, c3_src in c.t_c5_plan:
                L_c5 = T_base[..., t_src, :, :] * m_blk[c3_src][:, None, :]
                g_len = int(t_src.shape[0])
                T_ext = _mm(
                    xp,
                    L_c5.reshape(shp + (g_len * n_atoms, n_atoms)),
                    powers[p_idx],
                    prec,
                    t_mm,
                ).reshape(shp + (g_len, n_atoms, n_atoms))
                c5_parts.append(T_ext)
            T = xp.concatenate(c5_parts, axis=-3)
        else:
            T = T_base

    if c.n_pair:
        p_parts = []
        if c.fa_a is not None:
            p_parts.append(Yp[..., c.fa_a, :, :] * T[..., c.fa_t1, :, :])
        if c.fb_a is not None:
            p_parts.append(
                Yp[..., c.fb_a, :, :]
                * T[..., c.fb_t1, :, :]
                * S_ext[..., c.fb_sp, :][..., :, None]
            )
        if c.fc_a is not None:
            p_parts.append(
                Yp[..., c.fc_a, :, :] * T[..., c.fc_t1, :, :] * T[..., c.fc_t2, :, :]
            )
        if c.cav_pair_groups:
            offdiag = (
                c.offdiag.astype(dt)
                if (c.offdiag is not None and c.offdiag.dtype != dt)
                else c.offdiag
            )
            for has_edge, n_wings, has_eL, g_a, g_ts, g_eL in c.cav_pair_groups:
                if has_edge:
                    M = Yp[..., g_a, :, :]
                    for ti in g_ts:
                        M = M * T[..., ti, :, :]
                else:
                    M = T[..., g_ts[0], :, :] * offdiag
                    for ti in g_ts[1:]:
                        M = M * T[..., ti, :, :]
                if has_eL:
                    M = M * E_pool[..., g_eL, :, :]
                p_parts.append(M)

        terms = p_parts[0] if len(p_parts) == 1 else xp.concatenate(p_parts, axis=-3)
        if use_blk_split:
            if c.n_blocks == 1:
                G_blk = xp.sum(terms, axis=(-2, -1))
            else:
                col_chunks = xp.split(terms, c.blk_split_pts, axis=-1)
                row_blk = xp.stack([xp.sum(ch, axis=-1) for ch in col_chunks], axis=-1)
                row_chunks = xp.split(row_blk, c.blk_split_pts, axis=-2)
                G_blk = xp.stack(
                    [xp.sum(ch, axis=-2) for ch in row_chunks], axis=-2
                ).reshape(shp + (c.n_pair * c.n_blocks * c.n_blocks,))
            feats.append(G_blk if c.p_blk_identity else G_blk[..., c.p_used_blk])
        else:
            pmask_t = c.pmask_t.astype(dt) if c.pmask_t.dtype != dt else c.pmask_t
            G = _mm(
                xp, terms.reshape((-1, n_atoms * n_atoms)), pmask_t, prec, mm_fn
            ).reshape(shp + (c.n_pair * c.n_mask,))
            feats.append(G if c.p_all_used else G[..., c.p_used])

    if c.n_bi_L:
        # Two-sided cavity pairs: block-partitioned bilinear GEMMs Q_cu @ R_cv^T
        # skip all (n_blocks^2 - 1)/n_blocks^2 zero-masked atom pairs; export/non-contiguous
        # falls back to a single dense GEMM Q_dyn @ R_dyn^T.
        offdiag = (
            c.offdiag.astype(dt)
            if (c.offdiag is not None and c.offdiag.dtype != dt)
            else c.offdiag
        )
        if use_bi_blk:
            Yp_rows = xp.split(Yp, c.blk_split_pts, axis=-2)
            E_rows = xp.split(E_pool, c.blk_split_pts, axis=-2)
            T_rows = xp.split(T, c.blk_split_pts, axis=-2) if T is not None else None
            off_rows = (
                xp.split(offdiag, c.blk_split_pts, axis=-2) if offdiag is not None else None
            )
            ET_row_blks = xp.split(E_pool_T, c.blk_split_pts, axis=-2)
            ET_grid = [xp.split(rb, c.blk_split_pts, axis=-1) for rb in ET_row_blks]
            b_parts = []
            for c_u, n_l_cu, sub_groups, cv_targets in c.bi_blk_plan:
                q_sub = []
                for has_edge, _, g_a, g_ts, g_eL in sub_groups:
                    if has_edge:
                        M = Yp_rows[c_u][..., g_a, :, :] * E_rows[c_u][..., g_eL, :, :]
                        for ti in g_ts:
                            M = M * T_rows[c_u][..., ti, :, :]
                    else:
                        M = (
                            T_rows[c_u][..., g_ts[0], :, :]
                            * off_rows[c_u]
                            * E_rows[c_u][..., g_eL, :, :]
                        )
                        for ti in g_ts[1:]:
                            M = M * T_rows[c_u][..., ti, :, :]
                    q_sub.append(M)
                Q_cu = q_sub[0] if len(q_sub) == 1 else xp.concatenate(q_sub, axis=-3)
                Q_cu_cols = xp.split(Q_cu, c.blk_split_pts, axis=-1)
                for c_v, r_eR_cv, n_r_cv in cv_targets:
                    q_uv = Q_cu_cols[c_v]
                    m_uv = int(q_uv.shape[-2]) * int(q_uv.shape[-1])
                    r_uv = ET_grid[c_u][c_v][..., r_eR_cv, :, :]
                    b_uv = _mm(
                        xp,
                        q_uv.reshape(shp + (n_l_cu, m_uv)),
                        xp.swapaxes(r_uv.reshape(shp + (n_r_cv, m_uv)), -1, -2),
                        prec,
                        t_mm,
                    ).reshape(shp + (n_l_cu * n_r_cv,))
                    b_parts.append(b_uv)
            B_all = b_parts[0] if len(b_parts) == 1 else xp.concatenate(b_parts, axis=-1)
            feats.append(B_all[..., c.bi_blk_gather])
        else:
            q_parts = []
            for has_edge, n_wings, g_a, g_ts, g_eL, g_cu in c.bi_L_groups:
                if has_edge:
                    M = (
                        Yp[..., g_a, :, :]
                        * E_pool[..., g_eL, :, :]
                        * m_blk[g_cu][:, :, None]
                    )
                    for ti in g_ts:
                        M = M * T[..., ti, :, :]
                else:
                    M = (
                        T[..., g_ts[0], :, :]
                        * offdiag
                        * E_pool[..., g_eL, :, :]
                        * m_blk[g_cu][:, :, None]
                    )
                    for ti in g_ts[1:]:
                        M = M * T[..., ti, :, :]
                q_parts.append(M)
            Q_dyn = q_parts[0] if len(q_parts) == 1 else xp.concatenate(q_parts, axis=-3)
            R_dyn = E_pool_T[..., c.bi_r_eR, :, :] * m_blk[c.bi_r_cv][:, None, :]
            Q_flat = Q_dyn.reshape(shp + (c.n_bi_L, n_atoms * n_atoms))
            R_flat_t = xp.swapaxes(
                R_dyn.reshape(shp + (c.n_bi_R, n_atoms * n_atoms)), -1, -2
            )
            # Both operands are dynamic traced tensors: t_mm resolves to the
            # export-safe HIGHEST-precision matmul during symbolic ONNX tracing.
            B_mat = _mm(xp, Q_flat, R_flat_t, prec, t_mm).reshape(
                shp + (c.n_bi_L * c.n_bi_R,)
            )
            feats.append(B_mat if c.bi_all_used else B_mat[..., c.bi_used])

    feat = (
        None
        if not feats
        else (feats[0] if len(feats) == 1 else xp.concatenate(feats, axis=-1))
    )
    bounds = np.abs(feat) if (track_bounds and feat is not None) else None

    if c.ring_layers:
        f1 = None
        f1_abs = None
        ring_sparse = c.ring_sparse if c.ring_sparse else (None,) * len(c.ring_layers)
        for (lyr, w_prev_raw, pa, pb), sp_prev in zip(c.ring_layers, ring_sparse):
            use_sp_prev = (
                (sp_prev is not None)
                and (not avoid_slice or w_prev_raw is None)
                and not (in_gpu_jvp and c.n_blocks >= 3 and w_prev_raw is not None)
            )
            if use_sp_prev:
                if xp is np:
                    proj = _eval_sparse_dir(np, feat, sp_prev[0], sp_prev[3], dt)
                else:
                    proj = _apply_sparse_linear_jax(feat, sp_prev)
            else:
                w_prev = w_prev_raw.astype(dt) if w_prev_raw.dtype != dt else w_prev_raw
                proj = _mm(
                    xp, feat.reshape((-1, feat.shape[-1])), w_prev, prec, mm_fn
                ).reshape(shp + (w_prev.shape[1],))
            if lyr == 2:
                f1 = proj
                prod = f1[..., pa] * f1[..., pb]
                if track_bounds:
                    if use_sp_prev:
                        f1_abs = _eval_sparse_dir(
                            np, np.abs(bounds), sp_prev[0], sp_prev[3], dt, use_abs=True
                        )
                    else:
                        f1_abs = np.abs(bounds) @ np.abs(w_prev)
                    prod_abs = f1_abs[..., pa] * f1_abs[..., pb]
                    bounds = np.concatenate([bounds, prod_abs], axis=-1)
            else:
                fp = proj
                prod = f1[..., pa] * fp[..., pb]
                if track_bounds:
                    if use_sp_prev:
                        fp_abs = _eval_sparse_dir(
                            np, np.abs(bounds), sp_prev[0], sp_prev[3], dt, use_abs=True
                        )
                    else:
                        fp_abs = np.abs(bounds) @ np.abs(w_prev)
                    prod_abs = f1_abs[..., pa] * fp_abs[..., pb]
                    bounds = np.concatenate([bounds, prod_abs], axis=-1)
            feat = xp.concatenate([feat, prod], axis=-1)

    if c.k4_groups:
        def _k4_blk(arr_p, bi: int, bj: int):
            if avoid_slice:
                # Slice-free 2D constant-RHS projection so reverse-mode AD never emits lax.pad
                # on symbolic dynamic-batch ONNX exports.
                pi_t = c.k4_sel_t[bi]
                pj_t = c.k4_sel_t[bj]
                pi_t = pi_t.astype(dt) if pi_t.dtype != dt else pi_t
                pj_t = pj_t.astype(dt) if pj_t.dtype != dt else pj_t
                mi = int(pi_t.shape[1])
                mj = int(pj_t.shape[1])
                tmp = _mm(
                    xp, arr_p.reshape((-1, n_atoms)), pj_t, prec, mm_fn
                ).reshape(shp + (n_atoms, mj))
                out = _mm(
                    xp,
                    xp.swapaxes(tmp, -1, -2).reshape((-1, n_atoms)),
                    pi_t,
                    prec,
                    mm_fn,
                ).reshape(shp + (mj, mi))
                return xp.swapaxes(out, -1, -2)
            if c.blk_slices is not None:
                si, ei = c.blk_slices[bi]
                sj, ej = c.blk_slices[bj]
                return arr_p[..., si:ei, sj:ej]
            return arr_p[..., c.k4_blk_idx[bi], :][..., :, c.k4_blk_idx[bj]]

        k4_parts = []
        for b0, b1, b2, b3, s2_i, c12_i, c23_i, chunk_i, c31_subs in c.k4_groups:
            C12 = _k4_blk(powers[c12_i], b1, b2)  # (..., M1, M2)
            C23 = _k4_blk(powers[c23_i], b2, b3)  # (..., M2, M3)
            Y02_all = _k4_blk(powers[s2_i], b0, b2)  # (..., M0, M2)
            m0 = int(Y02_all.shape[-2])
            m1 = int(C12.shape[-2])
            m2 = int(C12.shape[-1])
            m3 = int(C23.shape[-1])
            eff_chunk = m0 if avoid_slice else chunk_i

            c31_mats = {
                c31_i: _k4_blk(powers[c31_i], b1, b3)
                for c31_i, _ in c31_subs
            }
            y01_cache = {}
            y03_cache = {}
            for _, pairs in c31_subs:
                for s1_i, s3_i in pairs:
                    if s1_i not in y01_cache:
                        y01_cache[s1_i] = _k4_blk(powers[s1_i], b0, b1)
                    if s3_i not in y03_cache:
                        y03_cache[s3_i] = _k4_blk(powers[s3_i], b0, b3)

            accs = None
            for i0 in range(0, m0, eff_chunk):
                i1 = min(m0, i0 + eff_chunk)
                mc = i1 - i0
                Y02 = Y02_all if (i0 == 0 and i1 == m0) else Y02_all[..., i0:i1, :]
                G = Y02[..., :, :, None] * C23[..., None, :, :]  # (..., mc, M2, M3)
                G_2d = xp.swapaxes(G, -3, -2).reshape(shp + (m2, mc * m3))
                M_2d = _mm(xp, C12, G_2d, prec, t_mm)  # (..., M1, mc * M3)
                M_ch = xp.swapaxes(
                    M_2d.reshape(shp + (m1, mc, m3)), -3, -2
                )  # (..., mc, M1, M3)

                chunk_vals = []
                for c31_i, pairs in c31_subs:
                    MC = M_ch * c31_mats[c31_i][..., None, :, :]
                    u_cache = {}
                    for s1_i, s3_i in pairs:
                        u_l = u_cache.get(s1_i)
                        if u_l is None:
                            Y01_full = y01_cache[s1_i]
                            Y01 = Y01_full if (i0 == 0 and i1 == m0) else Y01_full[..., i0:i1, :]
                            u_l = xp.sum(Y01[..., :, :, None] * MC, axis=-2)
                            u_cache[s1_i] = u_l
                        Y03_full = y03_cache[s3_i]
                        Y03 = Y03_full if (i0 == 0 and i1 == m0) else Y03_full[..., i0:i1, :]
                        chunk_vals.append(xp.sum(u_l * Y03, axis=(-2, -1)))
                stacked = xp.stack(chunk_vals, axis=-1)
                accs = stacked if accs is None else (accs + stacked)
            k4_parts.append(accs)

        k4_feat = k4_parts[0] if len(k4_parts) == 1 else xp.concatenate(k4_parts, axis=-1)
        feat = k4_feat if feat is None else xp.concatenate([feat, k4_feat], axis=-1)
        if track_bounds:
            k4_abs = np.abs(k4_feat)
            bounds = k4_abs if bounds is None else np.concatenate([bounds, k4_abs], axis=-1)

    if track_bounds:
        return feat, bounds
    return feat

def _forward(
    xp,
    y,
    c: _Consts,
    prec=None,
    mm_fn=None,
    active_mm_fn=None,
    avoid_slice: bool = False,
):
    """Evaluate the compiled orbits for ``y`` of shape ``(..., D)`` -> ``(..., n_out)``."""
    feat = _forward_features(
        xp, y, c, prec=prec, mm_fn=mm_fn, active_mm_fn=active_mm_fn, avoid_slice=avoid_slice
    )
    dt = y.dtype
    if c.w_sparse is not None and (not avoid_slice or c.w is None):
        if xp is np:
            return _eval_sparse_dir(np, feat, c.w_sparse[0], c.n_out, dt)
        return _apply_sparse_linear_jax(feat, c.w_sparse)
    shp = y.shape[:-1]
    w = c.w.astype(dt) if c.w.dtype != dt else c.w
    return _mm(xp, feat.reshape((-1, feat.shape[-1])), w, prec, mm_fn).reshape(
        shp + (c.n_out,)
    )

class StarChordPlan:
    """Compiled Hub-Spoke-Chord / Cavity / Incremental-Ring program plus the
    bookkeeping needed to stitch it with a fallback evaluator or fold readout weights."""

    __slots__ = (
        "eval_fn", "eval_features_fn", "_readout_w", "_readout_w_sparse_j",
        "_readout_w_sparse_np", "_dtype", "max_abs_w",
        "sc_slots", "rem_slots", "rem_rows", "saved_monos",
        "stitch_perm", "k_t", "p_max", "n_hub_products", "n_pair_terms",
        "family_counts", "block_sizes", "max_verify_err", "peak_elems_per_frame",
    )

    def __init__(self, **kw: Any) -> None:
        for name in self.__slots__:
            setattr(self, name, kw[name])

    @property
    def readout_w(self) -> jax.Array:
        if self._readout_w is None:
            with jax.ensure_compile_time_eval():
                self._readout_w = _reconstruct_dense_from_sparse(
                    self._readout_w_sparse_np, self._dtype
                )
        return self._readout_w

    def fold_readout(self, a_sc: jax.Array) -> jax.Array:
        """Compute ``W_readout @ a_sc`` using sparse gather/segment-sum when available."""
        if self._readout_w_sparse_j is not None and (
            not is_export_or_symbolic_tracing(a_sc) or self._readout_w is None
        ):
            return _apply_sparse_right_jax(a_sc, self._readout_w_sparse_j)
        dt = a_sc.dtype
        w_sc = self.readout_w
        w_cast = w_sc.astype(dt) if w_sc.dtype != dt else w_sc
        return _mm_hi(w_cast, a_sc)

    @property
    def n_sc(self) -> int:
        return int(self.sc_slots.size)

    @property
    def n_rem(self) -> int:
        return int(self.rem_slots.size)

def _chunked_orbit_ref(rows_u8: np.ndarray, logy: np.ndarray) -> float:
    m = rows_u8.shape[0]
    if m <= 65536:
        return float(np.exp(rows_u8.astype(np.float64) @ logy).sum())
    acc = 0.0
    for a in range(0, m, 65536):
        b = min(a + 65536, m)
        acc += float(np.exp(rows_u8[a:b].astype(np.float64) @ logy).sum())
    return acc

def compile_star_chord_irred(
    flat_u8: np.ndarray,
    orbit_len: np.ndarray,
    irr_exps_u8: np.ndarray,
    irr_orb_lens: np.ndarray,
    dtype: Any = None,
) -> Optional[StarChordPlan]:
    """Compile the irreducible orbits ``(irr_exps_u8, irr_orb_lens)``.

    ``flat_u8`` / ``orbit_len`` describe the complete (deduplicated) basis and
    are only used to infer the atom blocks.  Returns ``None`` when no orbit can
    be compiled; otherwise ``eval_fn`` maps ``(..., D)`` to ``(..., n_sc)`` in
    the order of ``sc_slots`` (indices into the irreducible orbit list).
    """
    if flat_u8.shape[1] == 0 or irr_orb_lens.size == 0 or irr_exps_u8.shape[0] == 0:
        return None

    tri, pair_idx = _pair_layout((1 + math.isqrt(1 + 8 * flat_u8.shape[1])) // 2)
    n_atoms = int(tri.shape[0])
    iu, ju = np.triu_indices(n_atoms, k=1)
    block_of, block_sizes = _infer_atom_blocks(flat_u8, orbit_len, tri)

    n_irr = int(irr_orb_lens.size)
    m_irr = int(irr_orb_lens.sum())
    if not _star_chord_compression_is_profitable(m_irr, n_irr):
        return None
    max_irr_deg = max(1, int(irr_exps_u8.sum(axis=1).max()))
    offsets = np.zeros(n_irr + 1, dtype=np.int64)
    np.cumsum(irr_orb_lens, out=offsets[1:])

    classic_cands: Dict[int, tuple] = {}
    k4_cands: Dict[int, tuple] = {}
    ext_cands: Dict[int, tuple] = {}
    compiler = _SymbolicOrbitCompiler()

    for slot in range(n_irr):
        e0 = irr_exps_u8[offsets[slot]]
        olen = int(irr_orb_lens[slot])
        spec = _classify_orbit(e0, olen, iu, ju, block_of, block_sizes)
        if spec is not None:
            classic_cands[slot] = spec
            continue
        k4_spec = _classify_k4_clique(e0, olen, iu, ju, block_of, block_sizes)
        if k4_spec is not None:
            k4_cands[slot] = k4_spec
            continue
        ext = _classify_extended_orbit(
            e0, olen, iu, ju, block_of, block_sizes, compiler
        )
        if ext is not None:
            ext_cands[slot] = ext

    if not classic_cands and not k4_cands and not ext_cands:
        return None

    # Precompute exact FP64 references on two independent random points ONCE.
    rng = np.random.default_rng(0x57A2C40D)
    tests = [rng.uniform(0.25, 0.95, size=int(irr_exps_u8.shape[1])) for _ in range(2)]
    all_init_slots = sorted(set(classic_cands) | set(k4_cands) | set(ext_cands))
    refs: List[Dict[int, float]] = [{}, {}]
    for ti, y in enumerate(tests):
        logy = np.log(y)
        for slot in all_init_slots:
            rows = irr_exps_u8[offsets[slot] : offsets[slot + 1]]
            refs[ti][slot] = _chunked_orbit_ref(rows, logy)

    is_fp32 = dtype is not None and jnp.dtype(dtype) == jnp.float32
    max_cond_limit = _FP32_MAX_COND if is_fp32 else _FP64_MAX_COND

    max_err = 0.0
    while True:
        cand_slots = set(classic_cands) | set(k4_cands) | set(ext_cands)
        candidate_saved = int(sum(irr_orb_lens[s] for s in cand_slots))
        consts = _build_consts(
            classic_cands,
            ext_cands,
            compiler,
            block_of,
            pair_idx,
            saved_monos=candidate_saved,
            max_irr_deg=max_irr_deg,
            k4_cands=k4_cands,
        )
        if consts is None:
            return None
        slots = sorted(cand_slots)
        bad = []
        iter_max_err = 0.0
        w_abs = None if consts.w_sparse is not None else np.abs(consts.w)
        for ti, y in enumerate(tests):
            feat, feat_abs = _forward_features(np, y, consts, track_bounds=True)
            if consts.w_sparse is not None:
                got = _eval_sparse_dir(np, feat, consts.w_sparse[0], consts.n_out, np.float64)
                abs_got = _eval_sparse_dir(
                    np, feat_abs, consts.w_sparse[0], consts.n_out, np.float64, use_abs=True
                )
            else:
                got = feat @ consts.w
                abs_got = feat_abs @ w_abs
            for col, slot in enumerate(slots):
                ref = refs[ti][slot]
                err = abs(float(got[col]) - ref) / max(1.0, abs(ref))
                cond = float(abs_got[col]) / max(1e-30, abs(ref))
                cond_ok = (slot in classic_cands) or (slot in k4_cands) or (cond <= max_cond_limit)
                if not (err <= VERIFY_RTOL and cond_ok):
                    bad.append(slot)
                else:
                    iter_max_err = max(iter_max_err, err)
        if not bad:
            max_err = iter_max_err
            break
        for slot in sorted(set(bad)):
            classic_cands.pop(slot, None)
            k4_cands.pop(slot, None)
            ext_cands.pop(slot, None)
        if not classic_cands and not k4_cands and not ext_cands:
            return None

    sc_slots = np.asarray(
        sorted(set(classic_cands) | set(k4_cands) | set(ext_cands)), dtype=np.int32
    )
    rem_slots = np.setdiff1d(np.arange(n_irr, dtype=np.int32), sc_slots)
    rem_rows = (
        np.concatenate([np.arange(offsets[s], offsets[s + 1]) for s in rem_slots.tolist()]).astype(
            np.int64
        )
        if rem_slots.size
        else np.zeros(0, dtype=np.int64)
    )
    stitch = np.empty(n_irr, dtype=np.int32)
    stitch[sc_slots] = np.arange(sc_slots.size, dtype=np.int32)
    stitch[rem_slots] = sc_slots.size + np.arange(rem_slots.size, dtype=np.int32)

    family_counts: Dict[str, int] = {}
    for slot in sc_slots.tolist():
        if slot in classic_cands:
            name = classic_cands[slot][0]
        elif slot in k4_cands:
            name = k4_cands[slot][0]
        else:
            name = ext_cands[slot][0]
        family_counts[name] = family_counts.get(name, 0) + 1

    max_abs_w = float(np.max(np.abs(consts.w))) if consts.w.size else 0.0

    def _to_jnp(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.floating):
                return jnp.asarray(obj, dtype=dtype) if dtype is not None else jnp.asarray(obj)
            return jnp.asarray(obj)
        if isinstance(obj, tuple):
            return tuple(_to_jnp(x) for x in obj)
        return obj

    with jax.ensure_compile_time_eval():
        jconsts = _Consts()
        for name in _Consts.__slots__:
            val = getattr(consts, name) if hasattr(consts, name) else None
            if (
                name == "w"
                and consts.w_sparse is not None
                and val is not None
                and val.size > _SPARSE_DROP_DENSE_ELEMS
            ):
                setattr(jconsts, name, None)
            elif name == "ring_layers" and val:
                j_rings = []
                for (lyr, wp, pa, pb), sp_p in zip(val, consts.ring_sparse):
                    wp_j = (
                        None
                        if (sp_p is not None and wp is not None and wp.size > _SPARSE_DROP_DENSE_ELEMS)
                        else _to_jnp(wp)
                    )
                    j_rings.append((lyr, wp_j, _to_jnp(pa), _to_jnp(pb)))
                setattr(jconsts, name, tuple(j_rings))
            else:
                setattr(jconsts, name, _to_jnp(val))
        readout_w = jconsts.w
        readout_w_sparse_j = jconsts.w_sparse

    is_gpu_plat = jax.devices()[0].platform == "gpu"

    def eval_features_fn(y: jax.Array) -> jax.Array:
        if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
            return _forward_features(
                jnp,
                y,
                jconsts,
                mm_fn=_mm_hi,
                active_mm_fn=_mm_hi_export_safe,
                avoid_slice=True,
                is_gpu=is_gpu_plat,
            )
        return _forward_features(jnp, y, jconsts, mm_fn=_mm_hi, is_gpu=is_gpu_plat)

    def eval_fn(y: jax.Array) -> jax.Array:
        exporting = is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y)
        feat = eval_features_fn(y)
        if readout_w_sparse_j is not None and (not exporting or readout_w is None):
            return _apply_sparse_linear_jax(feat, readout_w_sparse_j)
        dt = y.dtype
        shp = y.shape[:-1]
        w = readout_w.astype(dt) if readout_w.dtype != dt else readout_w
        return _mm_hi(feat.reshape((-1, feat.shape[-1])), w).reshape(shp + (jconsts.n_out,))

    return StarChordPlan(
        eval_fn=eval_fn,
        eval_features_fn=eval_features_fn,
        _readout_w=readout_w,
        _readout_w_sparse_j=readout_w_sparse_j,
        _readout_w_sparse_np=consts.w_sparse,
        _dtype=dtype,
        max_abs_w=max_abs_w,
        sc_slots=sc_slots,
        rem_slots=rem_slots,
        rem_rows=rem_rows,
        saved_monos=int(irr_orb_lens[sc_slots].sum()),
        stitch_perm=stitch,
        k_t=int(consts.k_t),
        p_max=int(consts.p_max),
        n_hub_products=int(consts.n_hub),
        n_pair_terms=int(consts.n_pair + consts.n_bi_L),
        family_counts=family_counts,
        block_sizes=block_sizes,
        max_verify_err=max_err,
        peak_elems_per_frame=int(consts.peak_elems_per_frame),
    )


def _local_orbit_bfs(
    edges_loc: Tuple[Tuple[int, int, int], ...],
    local_block_ranges: Tuple[Tuple[int, int], ...],
    k: int,
) -> List[Tuple[Tuple[int, int, int], ...]]:
    """Enumerate the exact local permutation orbit of one k-atom monomial via adjacent swaps."""
    start = tuple(sorted(edges_loc))
    swaps = []
    for lo, hi in local_block_ranges:
        for u in range(lo, hi - 1):
            swaps.append((u, u + 1))
    if not swaps:
        return [start]

    visited = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for a, b in swaps:
            nxt_edges = []
            for u, v, e in cur:
                nu = b if u == a else (a if u == b else u)
                nv = b if v == a else (a if v == b else v)
                if nu > nv:
                    nu, nv = nv, nu
                nxt_edges.append((nu, nv, e))
            nxt = tuple(sorted(nxt_edges))
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return sorted(visited)


def expand_orbit_from_rep(
    rep_edges: np.ndarray,
    rep_exps: np.ndarray,
    counts: Sequence[int],
    iu: np.ndarray,
    ju: np.ndarray,
    tri: np.ndarray,
    *,
    block_atom_pools: Optional[Sequence[np.ndarray]] = None,
    expected_len: Optional[int] = None,
) -> np.ndarray:
    """Expand ONE sparse orbit representative into its exact G-orbit rows (M, N_d) uint8.

    When ``block_atom_pools`` is provided (e.g. a small active subset per block
    for zero-memory verification), restricts combinations strictly to those pools.
    """
    n_atoms = int(tri.shape[0])
    n_d = int(iu.shape[0])
    counts_t = tuple(int(c) for c in counts)
    n_blocks = len(counts_t)

    if rep_edges.size == 0:
        return np.zeros((1, n_d), dtype=np.uint8)

    offsets = [sum(counts_t[:b]) for b in range(n_blocks)]
    block_of = np.repeat(np.arange(n_blocks, dtype=np.int32), counts_t)

    # Identify active atoms grouped by element block
    u_arr = iu[rep_edges]
    v_arr = ju[rep_edges]
    active_by_blk: List[List[int]] = [[] for _ in range(n_blocks)]
    seen_atoms = sorted(set(u_arr.tolist()) | set(v_arr.tolist()))
    for a in seen_atoms:
        active_by_blk[int(block_of[a])].append(int(a))

    # Relabel active atoms to 0 .. k-1 grouped by block
    atom_to_loc: Dict[int, int] = {}
    local_ranges: List[Tuple[int, int]] = []
    active_blocks: List[Tuple[int, int]] = []  # (block_id, c_b)
    cursor = 0
    for b in range(n_blocks):
        atoms_b = active_by_blk[b]
        if not atoms_b:
            continue
        for a in atoms_b:
            atom_to_loc[a] = cursor
            cursor += 1
        local_ranges.append((cursor - len(atoms_b), cursor))
        active_blocks.append((b, len(atoms_b)))
    k = cursor

    edges_loc = []
    for u, v, e in zip(u_arr.tolist(), v_arr.tolist(), rep_exps.tolist()):
        lu, lv = atom_to_loc[u], atom_to_loc[v]
        if lu > lv:
            lu, lv = lv, lu
        edges_loc.append((lu, lv, int(e)))

    local_orbit = _local_orbit_bfs(tuple(edges_loc), tuple(local_ranges), k)
    loc_size = len(local_orbit)

    # Check pools and subset multiplicity
    pools = []
    n_comb = 1
    for b, c_b in active_blocks:
        if block_atom_pools is not None:
            pool_b = np.asarray(block_atom_pools[b], dtype=np.int64)
        else:
            pool_b = np.arange(offsets[b], offsets[b] + counts_t[b], dtype=np.int64)
        if pool_b.size < c_b:
            return np.zeros((0, n_d), dtype=np.uint8)
        n_comb *= math.comb(int(pool_b.size), c_b)
        pools.append((pool_b, c_b))

    total_rows = n_comb * loc_size
    if expected_len is not None and block_atom_pools is None and total_rows != int(expected_len):
        raise ValueError(
            f"Orbit expansion length {total_rows} != expected_len {expected_len}"
        )

    # Build (n_comb, k) atom-assignment table via Cartesian product of ascending subsets
    subset_tab = np.zeros((1, 0), dtype=np.int64)
    for pool_b, c_b in pools:
        combs_b = np.asarray(list(itertools.combinations(pool_b.tolist(), c_b)), dtype=np.int64)
        subset_tab = np.concatenate(
            [
                np.repeat(subset_tab, combs_b.shape[0], axis=0),
                np.tile(combs_b, (subset_tab.shape[0], 1)),
            ],
            axis=1,
        )

    # Local edges as dense arrays (loc_size, n_nz_edges)
    n_e = len(local_orbit[0])
    loc_u = np.array([[t[0] for t in row] for row in local_orbit], dtype=np.int64)
    loc_v = np.array([[t[1] for t in row] for row in local_orbit], dtype=np.int64)
    loc_exp = np.array([[t[2] for t in row] for row in local_orbit], dtype=np.uint8)

    out = np.zeros((total_rows, n_d), dtype=np.uint8)
    # Chunk over subsets so temporary index arrays stay compact
    chunk = max(1, (1 << 18) // max(1, loc_size * n_e))
    row_base = 0
    for a in range(0, n_comb, chunk):
        b = min(a + chunk, n_comb)
        sub = subset_tab[a:b]  # (B, k)
        nb = b - a
        gu = sub[:, loc_u]  # (nb, loc_size, n_e)
        gv = sub[:, loc_v]
        ge = tri[gu, gv]  # (nb, loc_size, n_e)
        r_idx = (row_base + np.arange(nb * loc_size, dtype=np.int64)).reshape(nb, loc_size, 1)
        out[r_idx, ge] = loc_exp[None, :, :]
        row_base += nb * loc_size
    return out


def _eval_rep_subset_sum(
    rep_edges: np.ndarray,
    rep_exps: np.ndarray,
    counts: Sequence[int],
    iu: np.ndarray,
    ju: np.ndarray,
    tri: np.ndarray,
    block_atom_pools: Sequence[np.ndarray],
    y_vec: np.ndarray,
) -> float:
    """Exact orbit sum on a sparse-active y vector using only the tiny active atom pools."""
    if rep_edges.size == 0:
        return 1.0
    rows = expand_orbit_from_rep(
        rep_edges, rep_exps, counts, iu, ju, tri, block_atom_pools=block_atom_pools
    )
    if rows.shape[0] == 0:
        return 0.0
    # Compute product directly in y-space (zero-safe when inactive edges are 0.0)
    nz_cols = np.nonzero(rows.any(axis=0))[0]
    if nz_cols.size == 0:
        return float(rows.shape[0])
    y_sub = y_vec[nz_cols].astype(np.float64)
    r_sub = rows[:, nz_cols]
    # Direct power-product over active nonzero columns (at most <= sub_N*(sub_N-1)/2)
    # Zero entries only contribute when exponent == 0 (0**0 = 1).
    acc = np.ones(rows.shape[0], dtype=np.float64)
    for ci in range(nz_cols.size):
        ec = r_sub[:, ci]
        nz = ec > 0
        if np.any(nz):
            acc[nz] *= y_sub[ci] ** ec[nz]
    return float(acc.sum())


def compile_star_chord_from_reps(
    counts: Sequence[int],
    rep_offsets: np.ndarray,
    rep_edges: np.ndarray,
    rep_exps: np.ndarray,
    orbit_lens: np.ndarray,
    dtype: Any = None,
    *,
    skip_profitability_check: bool = True,
) -> Optional[StarChordPlan]:
    """Compile irreducible orbits directly from compact CSR representatives (zero flat B).

    Arguments:
        counts: Contiguous element block counts ``(M_0, ..., M_{B-1})``.
        rep_offsets: ``(n_irr + 1,)`` int32 CSR offsets into ``rep_edges`` / ``rep_exps``.
        rep_edges: ``(nnz,)`` int32 global upper-triangular edge indices in ``[0, N_d)``.
        rep_exps: ``(nnz,)`` uint8 positive exponents for each active edge.
        orbit_lens: ``(n_irr,)`` int64 exact orbit lengths.
        dtype: Target floating dtype (``jnp.float64`` or ``jnp.float32``).
        skip_profitability_check: When True (default for zero-materialization path),
            compiles every Star-Chord-eligible orbit even on tiny test systems.
    """
    counts_t = tuple(int(c) for c in counts)
    n_atoms = sum(counts_t)
    n_irr = int(orbit_lens.shape[0])
    if n_atoms < 2 or n_irr == 0:
        return None

    tri, pair_idx = _pair_layout(n_atoms)
    n_d = n_atoms * (n_atoms - 1) // 2
    iu, ju = np.triu_indices(n_atoms, k=1)
    block_sizes = counts_t
    block_of = np.repeat(np.arange(len(counts_t), dtype=np.int32), counts_t)

    m_irr = int(orbit_lens.astype(np.int64).sum())
    if not skip_profitability_check and not _star_chord_compression_is_profitable(m_irr, n_irr):
        return None

    max_irr_deg = 1
    classic_cands: Dict[int, tuple] = {}
    k4_cands: Dict[int, tuple] = {}
    ext_cands: Dict[int, tuple] = {}
    compiler = _SymbolicOrbitCompiler()

    max_active_per_blk = [0] * len(counts_t)
    e0_buf = np.zeros(n_d, dtype=np.uint8)
    for slot in range(n_irr):
        a, b = int(rep_offsets[slot]), int(rep_offsets[slot + 1])
        re_s = rep_edges[a:b]
        rx_s = rep_exps[a:b]
        deg = int(rx_s.sum()) if rx_s.size else 0
        if deg > max_irr_deg:
            max_irr_deg = deg
        e0_buf.fill(0)
        if re_s.size:
            e0_buf[re_s] = rx_s
            atoms_s = set(iu[re_s].tolist()) | set(ju[re_s].tolist())
            blk_cnt = defaultdict(int)
            for at in atoms_s:
                blk_cnt[int(block_of[at])] += 1
            for bk, cnt in blk_cnt.items():
                if cnt > max_active_per_blk[bk]:
                    max_active_per_blk[bk] = cnt

        olen = int(orbit_lens[slot])
        spec = _classify_orbit(e0_buf, olen, iu, ju, block_of, block_sizes)
        if spec is not None:
            classic_cands[slot] = spec
            continue
        k4_spec = _classify_k4_clique(e0_buf, olen, iu, ju, block_of, block_sizes)
        if k4_spec is not None:
            k4_cands[slot] = k4_spec
            continue
        ext = _classify_extended_orbit(
            e0_buf, olen, iu, ju, block_of, block_sizes, compiler
        )
        if ext is not None:
            ext_cands[slot] = ext

    if not classic_cands and not k4_cands and not ext_cands:
        return None

    # ------------------------------------------------------------------
    # Zero-memory 3-point exact FP64 verification on the FULL N x N graph:
    #   Point 0: block-constant y_const on ALL N atoms (analytical O(1) ref)
    #   Points 1 & 2: two independent sparse-active random y vectors on a
    #     compact active subset per block (exact subset sum < 0.2 s, < 1 MB)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(0x57A2C40D)
    n_blk = len(counts_t)
    c_mat = rng.uniform(0.35, 0.90, size=(n_blk, n_blk))
    c_mat = 0.5 * (c_mat + c_mat.T)
    y_const = c_mat[block_of[iu], block_of[ju]]

    offsets = [sum(counts_t[:bk]) for bk in range(n_blk)]
    # Cap active verification pool per block so subset sums stay tiny yet exercise overlaps
    pools: List[np.ndarray] = []
    active_mask_atoms = np.zeros(n_atoms, dtype=np.bool_)
    for bk in range(n_blk):
        cap = min(
            counts_t[bk],
            max(5, max_active_per_blk[bk] + (1 if max_active_per_blk[bk] <= 5 else 0)),
        )
        chosen = offsets[bk] + np.sort(rng.choice(counts_t[bk], size=cap, replace=False))
        pools.append(chosen.astype(np.int64))
        active_mask_atoms[chosen] = True

    active_edge_mask = active_mask_atoms[iu] & active_mask_atoms[ju]
    tests = [y_const]
    for _ in range(2):
        y_sp = np.zeros(n_d, dtype=np.float64)
        y_sp[active_edge_mask] = rng.uniform(0.25, 0.95, size=int(active_edge_mask.sum()))
        tests.append(y_sp)

    all_init_slots = sorted(set(classic_cands) | set(k4_cands) | set(ext_cands))
    refs: List[Dict[int, float]] = [{}, {}, {}]
    for slot in all_init_slots:
        a, b = int(rep_offsets[slot]), int(rep_offsets[slot + 1])
        re_s = rep_edges[a:b]
        rx_s = rep_exps[a:b]
        # Point 0: analytical O(1) reference at full N
        prod_c = 1.0
        for e_id, ex in zip(re_s.tolist(), rx_s.tolist()):
            prod_c *= float(y_const[e_id]) ** ex
        refs[0][slot] = float(orbit_lens[slot]) * prod_c
        # Points 1 & 2: exact active-subset sum
        for ti in (1, 2):
            refs[ti][slot] = _eval_rep_subset_sum(
                re_s, rx_s, counts_t, iu, ju, tri, pools, tests[ti]
            )

    is_fp32 = dtype is not None and jnp.dtype(dtype) == jnp.float32
    max_cond_limit = _FP32_MAX_COND if is_fp32 else _FP64_MAX_COND

    max_err = 0.0
    while True:
        cand_slots = set(classic_cands) | set(k4_cands) | set(ext_cands)
        candidate_saved = int(sum(int(orbit_lens[s]) for s in cand_slots))
        consts = _build_consts(
            classic_cands,
            ext_cands,
            compiler,
            block_of,
            pair_idx,
            saved_monos=(0 if skip_profitability_check else candidate_saved),
            max_irr_deg=max_irr_deg,
            k4_cands=k4_cands,
        )
        if consts is None:
            return None
        slots = sorted(cand_slots)
        bad = []
        iter_max_err = 0.0
        w_abs = None if consts.w_sparse is not None else np.abs(consts.w)
        for ti, y in enumerate(tests):
            feat, feat_abs = _forward_features(np, y, consts, track_bounds=True)
            if consts.w_sparse is not None:
                got = _eval_sparse_dir(np, feat, consts.w_sparse[0], consts.n_out, np.float64)
                abs_got = _eval_sparse_dir(
                    np, feat_abs, consts.w_sparse[0], consts.n_out, np.float64, use_abs=True
                )
            else:
                got = feat @ consts.w
                abs_got = feat_abs @ w_abs
            for col, slot in enumerate(slots):
                ref = refs[ti][slot]
                err = abs(float(got[col]) - ref) / max(1.0, abs(ref))
                cond = float(abs_got[col]) / max(1e-30, abs(ref))
                cond_ok = (slot in classic_cands) or (slot in k4_cands) or (cond <= max_cond_limit)
                if not (err <= VERIFY_RTOL and cond_ok):
                    bad.append(slot)
                else:
                    iter_max_err = max(iter_max_err, err)
        if not bad:
            max_err = iter_max_err
            break
        for slot in sorted(set(bad)):
            classic_cands.pop(slot, None)
            k4_cands.pop(slot, None)
            ext_cands.pop(slot, None)
        if not classic_cands and not k4_cands and not ext_cands:
            return None

    sc_slots = np.asarray(
        sorted(set(classic_cands) | set(k4_cands) | set(ext_cands)), dtype=np.int32
    )
    rem_slots = np.setdiff1d(np.arange(n_irr, dtype=np.int32), sc_slots)
    stitch = np.empty(n_irr, dtype=np.int32)
    stitch[sc_slots] = np.arange(sc_slots.size, dtype=np.int32)
    stitch[rem_slots] = sc_slots.size + np.arange(rem_slots.size, dtype=np.int32)

    family_counts: Dict[str, int] = {}
    for slot in sc_slots.tolist():
        if slot in classic_cands:
            name = classic_cands[slot][0]
        elif slot in k4_cands:
            name = k4_cands[slot][0]
        else:
            name = ext_cands[slot][0]
        family_counts[name] = family_counts.get(name, 0) + 1

    max_abs_w = float(np.max(np.abs(consts.w))) if consts.w.size else 0.0

    def _to_jnp(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.floating):
                return jnp.asarray(obj, dtype=dtype) if dtype is not None else jnp.asarray(obj)
            return jnp.asarray(obj)
        if isinstance(obj, tuple):
            return tuple(_to_jnp(x) for x in obj)
        return obj

    with jax.ensure_compile_time_eval():
        jconsts = _Consts()
        for name in _Consts.__slots__:
            val = getattr(consts, name) if hasattr(consts, name) else None
            if (
                name == "w"
                and consts.w_sparse is not None
                and val is not None
                and val.size > _SPARSE_DROP_DENSE_ELEMS
            ):
                setattr(jconsts, name, None)
            elif name == "ring_layers" and val:
                j_rings = []
                for (lyr, wp, pa, pb), sp_p in zip(val, consts.ring_sparse):
                    wp_j = (
                        None
                        if (sp_p is not None and wp is not None and wp.size > _SPARSE_DROP_DENSE_ELEMS)
                        else _to_jnp(wp)
                    )
                    j_rings.append((lyr, wp_j, _to_jnp(pa), _to_jnp(pb)))
                setattr(jconsts, name, tuple(j_rings))
            else:
                setattr(jconsts, name, _to_jnp(val))
        readout_w = jconsts.w
        readout_w_sparse_j = jconsts.w_sparse

    is_gpu_plat = jax.devices()[0].platform == "gpu"

    def eval_features_fn(y: jax.Array) -> jax.Array:
        if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
            return _forward_features(
                jnp,
                y,
                jconsts,
                mm_fn=_mm_hi,
                active_mm_fn=_mm_hi_export_safe,
                avoid_slice=True,
                is_gpu=is_gpu_plat,
            )
        return _forward_features(jnp, y, jconsts, mm_fn=_mm_hi, is_gpu=is_gpu_plat)

    def eval_fn(y: jax.Array) -> jax.Array:
        exporting = is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y)
        feat = eval_features_fn(y)
        if readout_w_sparse_j is not None and (not exporting or readout_w is None):
            return _apply_sparse_linear_jax(feat, readout_w_sparse_j)
        dt = y.dtype
        shp = y.shape[:-1]
        w = readout_w.astype(dt) if readout_w.dtype != dt else readout_w
        return _mm_hi(feat.reshape((-1, feat.shape[-1])), w).reshape(shp + (jconsts.n_out,))

    return StarChordPlan(
        eval_fn=eval_fn,
        eval_features_fn=eval_features_fn,
        _readout_w=readout_w,
        _readout_w_sparse_j=readout_w_sparse_j,
        _readout_w_sparse_np=consts.w_sparse,
        _dtype=dtype,
        max_abs_w=max_abs_w,
        sc_slots=sc_slots,
        rem_slots=rem_slots,
        rem_rows=np.zeros(0, dtype=np.int64),
        saved_monos=int(orbit_lens[sc_slots].astype(np.int64).sum()),
        stitch_perm=stitch,
        k_t=int(consts.k_t),
        p_max=int(consts.p_max),
        n_hub_products=int(consts.n_hub),
        n_pair_terms=int(consts.n_pair + consts.n_bi_L),
        family_counts=family_counts,
        block_sizes=block_sizes,
        max_verify_err=max_err,
        peak_elems_per_frame=int(consts.peak_elems_per_frame),
    )
