"""Compiled basis orchestration: validation, reduction, backend routing, and AD."""

from __future__ import annotations

import collections
import hashlib
import math
from typing import Any, Callable, Optional, Tuple

import jax
from jax import custom_batching
from jax import numpy as jnp
import numpy as np

from jaxpip.descriptor import _backends as _backends_mod
from jaxpip.descriptor._backends import (
    _ORIG_EQX_LINEAR_CALL,
    _ORIG_JNP_MATMUL,
    _PURE_LAX_FLAT_MAX_MONOS,
    _extract_factors_fast,
    _mm_hi,
    _mm_hi_export_safe,
    _tile_batch_scan,
    _tile_batch_scan_2,
    build_cpu_chunked_scan_irred,
    build_gpu_u_chunked_irred,
    build_pure_lax_chunked_irred as _build_pure_lax_chunked_irred,
    build_xla_scatter_free_irred,
    has_ad_tracer,
    has_jvp_tracer,
    is_export_or_symbolic_tracing,
)
from jaxpip.descriptor._pallas import (
    _HAS_PALLAS_TRITON,
    PallasOrbitEvaluator,
    _build_gpu_adaptive_star_chord,
    _pallas_triton_supported,
)
from jaxpip.descriptor._ring import (
    _MAX_RING_MATRIX_BYTES,
    _MAX_RING_SOLVE_FLOPS,
    _MAX_RING_TARGETS,
    _ring_step_is_profitable,
    _select_pivots_sparse,
    compile_invariant_ring,
)
from jaxpip.descriptor._schur_linear import (
    SchurLinearPlan,
    compile_schur_linear_plan,
)
from jaxpip.descriptor._star_chord import (
    StarChordPlan,
    _pair_layout,
    _star_chord_compression_is_profitable,
    _star_chord_readout_is_profitable,
    compile_star_chord_from_reps,
    compile_star_chord_irred,
    expand_orbit_from_rep,
)
from jaxpip.descriptor._validation import (
    _hash_u8_matvec,
    _validate_alpha,
    _validate_flat_basis,
    _validate_nested_basis,
)
from jaxpip.types import BasisInfo, InvariantBasis

# Defaults captured before either compatibility namespace is monkeypatched.
_DEFAULT_MAX_RING_TARGETS = _MAX_RING_TARGETS
_DEFAULT_MAX_RING_MATRIX_BYTES = _MAX_RING_MATRIX_BYTES
_DEFAULT_MAX_RING_SOLVE_FLOPS = _MAX_RING_SOLVE_FLOPS
_DEFAULT_SELECT_PIVOTS = _select_pivots_sparse
_DEFAULT_RING_STEP_IS_PROFITABLE = _ring_step_is_profitable
_DEFAULT_HAS_PALLAS_TRITON = _HAS_PALLAS_TRITON
_DEFAULT_PALLAS_EVALUATOR = PallasOrbitEvaluator
_DEFAULT_PURE_LAX_FLAT_MAX_MONOS = _PURE_LAX_FLAT_MAX_MONOS


def build_pure_lax_chunked_irred(
    exps_u8: np.ndarray,
    orb_lens: np.ndarray,
    max_deg: int,
    dtype: Any,
    chunk_m: int = 4096,
    flat_max_monos: Optional[int] = None,
) -> Callable[[jax.Array], jax.Array]:
    """Forward module-level ``_PURE_LAX_FLAT_MAX_MONOS`` so patching ``_plan`` or ``_backends`` works."""
    if flat_max_monos is None:
        if _PURE_LAX_FLAT_MAX_MONOS != _DEFAULT_PURE_LAX_FLAT_MAX_MONOS:
            flat_max_monos = _PURE_LAX_FLAT_MAX_MONOS
        else:
            flat_max_monos = _backends_mod._PURE_LAX_FLAT_MAX_MONOS
    return _build_pure_lax_chunked_irred(
        exps_u8,
        orb_lens,
        max_deg,
        dtype,
        chunk_m=chunk_m,
        flat_max_monos=flat_max_monos,
    )


def _query_gpu_vram_bytes() -> int:
    """Return device-0 GPU memory limit in bytes, or 0 if unavailable."""
    try:
        devs = jax.devices("gpu")
        if not devs:
            return 0
        stats = devs[0].memory_stats()
        if isinstance(stats, dict) and stats.get("bytes_limit"):
            return int(stats["bytes_limit"])
    except Exception:
        pass
    return 0


def _build_gpu_vram_tiled_sc(
    sc_fn: Callable[[jax.Array], jax.Array],
    peak_elems_per_frame: int,
    vram_bytes: int,
) -> Callable[[jax.Array], jax.Array]:
    """VRAM-budget batch tiling wrapper for Star-Chord on memory-constrained GPUs.

    Transparent pass-through (zero rematerialization / overhead) whenever the
    batch fits inside ``0.38 * vram_bytes``; otherwise tiles forward and VJP
    over large ``lax.scan`` chunks (``512``–``2048``) to avoid OOM on 12 GB GPUs.
    """
    if vram_bytes <= 0 or peak_elems_per_frame <= 0:
        return sc_fn

    def _tile_for(batch_size: int, dt: Any, *, is_bwd: bool) -> int:
        if not isinstance(batch_size, int) or batch_size <= 256:
            return 0
        mult = 3 if is_bwd else 1.2
        bpf = int(peak_elems_per_frame * mult * jnp.dtype(dt).itemsize)
        if batch_size * bpf <= int(0.42 * vram_bytes):
            return 0
        target = int(0.25 * vram_bytes)
        for cand in (2048, 1024, 512, 256, 128):
            if cand < batch_size and cand * bpf <= target:
                return cand
        return min(128, batch_size) if batch_size > 128 else 0

    def _fwd_2d(y_b: jax.Array) -> jax.Array:
        tile = _tile_for(y_b.shape[0], y_b.dtype, is_bwd=False)
        if tile > 0:
            return _tile_batch_scan(sc_fn, y_b, tile)
        return sc_fn(y_b)

    def _bwd_2d(y_b: jax.Array, gp_b: jax.Array) -> jax.Array:
        tile = _tile_for(y_b.shape[0], y_b.dtype, is_bwd=True)

        def _vjp_chunk(yc: jax.Array, gc: jax.Array) -> jax.Array:
            _, vjp_fn = jax.vjp(sc_fn, yc)
            return vjp_fn(gc)[0]

        if tile > 0:
            return _tile_batch_scan_2(_vjp_chunk, y_b, gp_b, tile)
        return _vjp_chunk(y_b, gp_b)

    @custom_batching.custom_vmap
    def _fwd_1d(y_1d: jax.Array) -> jax.Array:
        return sc_fn(y_1d)

    @_fwd_1d.def_vmap
    def _fwd_vmap(axis_size, in_b, y_b):
        if not in_b[0]:
            return _fwd_1d(y_b), False
        return _fwd_2d(y_b), True

    @custom_batching.custom_vmap
    def _bwd_1d(y_1d: jax.Array, gp_1d: jax.Array) -> jax.Array:
        _, vjp_fn = jax.vjp(sc_fn, y_1d)
        return vjp_fn(gp_1d)[0]

    @_bwd_1d.def_vmap
    def _bwd_vmap(axis_size, in_b, y_b, gp_b):
        if not in_b[0]:
            y_b = jnp.broadcast_to(y_b, (axis_size,) + y_b.shape)
        if not in_b[1]:
            gp_b = jnp.broadcast_to(gp_b, (axis_size,) + gp_b.shape)
        return _bwd_2d(y_b, gp_b), True

    @jax.custom_vjp
    def _op_1d(y_1d: jax.Array) -> jax.Array:
        return _fwd_1d(y_1d)

    _op_1d.defvjp(lambda y: (_fwd_1d(y), y), lambda y, gp: (_bwd_1d(y, gp),))

    def _call(y: jax.Array) -> jax.Array:
        if has_jvp_tracer(y) or is_export_or_symbolic_tracing(y):
            return sc_fn(y)
        if y.ndim == 1:
            return _op_1d(y)
        orig_batch = y.shape[:-1]
        if all(isinstance(d, int) for d in orig_batch):
            B = math.prod(orig_batch)
            if _tile_for(B, y.dtype, is_bwd=True) > 0:
                y2 = y.reshape((B, y.shape[-1]))
                out2 = jax.vmap(_op_1d)(y2)
                return out2.reshape(orig_batch + (out2.shape[-1],))
        return sc_fn(y)

    return _call


class CompiledBasisPlan:
    """Algebraic Invariant-Ring + Adaptive Star-Chord/Pallas/XLA/SIMD-Scan Execution Engine."""

    _STAR_CHORD_MIN_MONOS: int = 20_000
    _PURE_LAX_STAR_CHORD_MIN_MONOS: int = 1_024
    _GPU_STAR_CHORD_MIN_BATCH: int = 8
    _CPU_CACHE_BUDGET_BYTES: int = 20 * 1024 * 1024
    _SCHUR_LINEAR_MIN_MONOS: int = 2_000
    _SCHUR_LINEAR_MAX_DIST_D3: int = 300
    _SCHUR_LINEAR_MAX_DIST_D4: int = 91
    _SCHUR_LINEAR_CACHE_MAX: int = 4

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

    @classmethod
    def from_reps(
        cls,
        counts: Any,
        rep_offsets: Any,
        rep_edges: Any,
        rep_exps: Any,
        orbit_lens: Any,
        *,
        poly_of_orbit: Any = None,
        coeff_of_orbit: Any = None,
        alpha: float = 1.0,
        decay_kernel: str = "morse",
        dtype: Any = jnp.float64,
        remainder_policy: str = "lazy",
        max_rem_rows: int = 2_000_000,
    ) -> "CompiledBasisPlan":
        """Build a zero-materialization plan directly from CSR orbit representatives.

        Never allocates the global ``(N_mu, N_d)`` flat monomial matrix ``B`` for
        orbits covered by Star-Chord; only uncovered remainder orbits (if any)
        are handled according to ``remainder_policy``.

        Arguments:
            counts: Contiguous element block sizes ``(M_0, ..., M_{B-1})``.
            rep_offsets: ``(n_orbits + 1,)`` CSR offsets into ``rep_edges`` / ``rep_exps``.
            rep_edges: ``(nnz,)`` upper-triangular edge indices in ``[0, N_d)``.
            rep_exps: ``(nnz,)`` uint8 positive exponents for each active edge.
            orbit_lens: ``(n_orbits,)`` positive integer orbit sizes.
            poly_of_orbit: Optional ``(n_orbits,)`` int32 mapping each orbit to an
                output polynomial index ``0 .. P - 1`` (for multi-orbit FIs).
            coeff_of_orbit: Optional ``(n_orbits,)`` float64 linear coefficient per
                orbit (defaults to 1.0).
            alpha, decay_kernel, dtype: Same as ``__init__``.
            remainder_policy: How to handle degree >= 2 orbits not covered by
                Star-Chord (e.g. 4-cliques K4):
                - ``"lazy"`` (default): expand ONLY the uncovered remainder orbits
                  up to ``max_rem_rows`` and evaluate via hybrid fallback.
                - ``"drop_unsupported"``: drop uncovered orbits (and any multi-orbit
                  polynomials depending on them) for pure zero-materialization speed.
                - ``"error"``: raise ``ValueError`` if any orbit is uncovered.
            max_rem_rows: Safety cap on total expanded remainder rows under
                ``remainder_policy="lazy"``.
        """
        plan = cls.__new__(cls)
        plan._init_from_reps(
            counts=counts,
            rep_offsets=rep_offsets,
            rep_edges=rep_edges,
            rep_exps=rep_exps,
            orbit_lens=orbit_lens,
            poly_of_orbit=poly_of_orbit,
            coeff_of_orbit=coeff_of_orbit,
            alpha=alpha,
            decay_kernel=decay_kernel,
            dtype=dtype,
            remainder_policy=remainder_policy,
            max_rem_rows=max_rem_rows,
        )
        return plan

    def _build_gpu_1wave_arrays(self) -> None:
        """Populate the compact row-major 1-wave buffers (and the tiny FP64 dtype cache)."""
        m = self.basis_info.num_flat_mono
        self._gpu_1wave_E_u8 = jnp.asarray(self.raw_flat_u8, dtype=jnp.uint8)
        self._gpu_1wave_seg = jnp.asarray(
            np.repeat(
                np.arange(self.raw_num_poly, dtype=np.int32),
                self.raw_orbit_len,
            ),
            dtype=jnp.int32,
        )
        # Tiny FP64 bases avoid the runtime uint8 -> FP64 conversion. FP32 keeps
        # uint8 so Tensor Core default precision cannot downgrade exponents.
        self._gpu_1wave_E_dtype = (
            jnp.asarray(self.raw_flat_u8, dtype=self.dtype)
            if (0 < m <= 20_000 and jnp.dtype(self.dtype) == jnp.float64)
            else None
        )

    def _init_gpu_1wave_buffers(self) -> None:
        """Store compact row-major buffers used by single-wave GPU evaluation."""
        m = self.basis_info.num_flat_mono
        if self.platform == "gpu" and 0 < m <= 400_000:
            self._build_gpu_1wave_arrays()
        else:
            self._gpu_1wave_E_u8 = None
            self._gpu_1wave_seg = None
            self._gpu_1wave_E_dtype = None

    def _ensure_gpu_1wave_hessian_buffers(self, dt: Any) -> bool:
        """Lazily build the 1-wave buffers for a Hessian call, or report ineligibility.

        ``E`` / ``E+F`` never pay this VRAM: the buffers only materialize when the
        analytical Hessian router asks for them on GPU with a bounded tangent size.
        """
        if self._gpu_1wave_E_u8 is not None:
            return True
        if self.raw_flat_u8 is None:
            return False
        m = self.basis_info.num_flat_mono
        if self.platform != "gpu" or not (400_000 < m <= 2_000_000):
            return False
        n_cols = min(3 * self.num_atoms, self.num_dist)
        if n_cols * m * jnp.dtype(dt).itemsize > 512_000_000:
            return False
        with jax.ensure_compile_time_eval():
            self._build_gpu_1wave_arrays()
        return True

    def _deduplicate_orbits(self):
        """Deduplicate exact orbit multisets and return the reduced basis tables."""
        raw_flat_u8 = self.raw_flat_u8
        raw_orbit_len = self.raw_orbit_len
        raw_num_poly = self.raw_num_poly
        num_dist = self.num_dist
        num_flat_mono = self.basis_info.num_flat_mono
        max_deg = self.basis_info.max_degree
        raw_mono_degs = raw_flat_u8.sum(axis=1, dtype=np.int32)
        raw_offsets = np.zeros(raw_num_poly + 1, dtype=np.int32)
        np.cumsum(raw_orbit_len, out=raw_offsets[1:])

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

        self.has_dup_orbits = has_dup_orbits
        self.num_poly = num_poly
        self._dedup_flat_u8 = flat_u8
        self._dedup_orbit_len = orbit_len
        return (
            num_poly, orbit_len, flat_u8, orb_offsets, mono_degs,
            raw_to_uniq, raw_hashes, rng_h,
        )

    def _build_irred_fallback(
        self, exps_u8: np.ndarray, orb_lens: np.ndarray, max_d: int
    ):
        """Select Pallas / chunked-scan / scatter-free XLA backend for dense orbits."""
        m_tot = int(orb_lens.sum())
        n_orb = int(orb_lens.size)
        if (
            self.platform == "gpu"
            and _pallas_triton_supported(
                self.platform,
                has_pallas_triton=(
                    None if _HAS_PALLAS_TRITON is _DEFAULT_HAS_PALLAS_TRITON
                    else _HAS_PALLAS_TRITON
                ),
            )
            and m_tot > 4096
        ):
            fn = PallasOrbitEvaluator(exps_u8, orb_lens, max_d, self.num_dist, self.dtype)
            return "pallas", fn, None, (exps_u8, orb_lens, max_d, m_tot)
        if m_tot > 8192 or (m_tot * n_orb > 200_000):
            cpu_sparse = (self.num_dist > 8 * max_d) if self.platform == "cpu" else None
            cpu_tile_b = 32 if (self.platform == "cpu" and cpu_sparse) else 0
            fn = build_cpu_chunked_scan_irred(
                exps_u8,
                orb_lens,
                max_d,
                self.dtype,
                sparse_bwd=cpu_sparse,
                cpu_tile_b=cpu_tile_b,
            )
            return "cpu_scan", fn, None, (exps_u8, orb_lens, max_d, m_tot)
        fn = build_xla_scatter_free_irred(exps_u8, orb_lens, max_d, self.dtype)
        return "xla", fn, fn, None

    def _init_irred_backend(
        self, flat_u8, orbit_len, orb_offsets, irred_higher, num_dist, dtype
    ) -> None:
        """Select and construct the eager backend for higher-degree orbits."""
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
        if not self.has_irred_higher:
            self.chosen_irred_backend = "none"
            self.eval_irred_fn = None
            return

        irr_orb_lens = np.array([orbit_len[k] for k in irred_higher], dtype=np.int32)
        self.m_irr_total = int(irr_orb_lens.sum())
        irr_slices = [flat_u8[orb_offsets[k] : orb_offsets[k + 1]] for k in irred_higher]
        irr_exps_u8 = np.vstack(irr_slices)
        max_irr_deg = max(1, int(irr_exps_u8.sum(axis=1).max()))

        _build_irred_fallback = self._build_irred_fallback

        min_sc_monos = int(self._STAR_CHORD_MIN_MONOS)
        sc_plan = (
            compile_star_chord_irred(
                flat_u8, orbit_len, irr_exps_u8, irr_orb_lens, dtype=dtype
            )
            if (
                self.m_irr_total >= min_sc_monos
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
            sc_runtime_fn = (
                _build_gpu_vram_tiled_sc(
                    sc_plan.eval_fn,
                    sc_plan.peak_elems_per_frame,
                    self._gpu_vram_bytes,
                )
                if self.platform == "gpu"
                else sc_plan.eval_fn
            )
            if (
                self.platform == "gpu"
                and _pallas_triton_supported(
                    self.platform,
                    has_pallas_triton=(
                        None if _HAS_PALLAS_TRITON is _DEFAULT_HAS_PALLAS_TRITON
                        else _HAS_PALLAS_TRITON
                    ),
                )
                and self.m_irr_total > 4096
            ):
                pallas_small = PallasOrbitEvaluator(
                    irr_exps_u8, irr_orb_lens, max_irr_deg, num_dist, dtype
                )
                self._sc_gpu_pallas_small = pallas_small
                self.eval_irred_fn = _build_gpu_adaptive_star_chord(
                    sc_runtime_fn,
                    pallas_small,
                    min_sc_batch=int(self._GPU_STAR_CHORD_MIN_BATCH),
                )
            else:
                self.eval_irred_fn = sc_runtime_fn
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
            sc_runtime_fn = (
                _build_gpu_vram_tiled_sc(
                    sc_fn, sc_plan.peak_elems_per_frame, self._gpu_vram_bytes
                )
                if self.platform == "gpu"
                else sc_fn
            )

            def _stitch(fn_sc, fn_rem):
                def _eval(y):
                    return jnp.concatenate([fn_sc(y), fn_rem(y)], axis=-1)[..., stitch_j]

                return _eval

            self.chosen_irred_backend = f"star_chord+{rem_backend}"
            self.eval_irred_fn = _stitch(sc_runtime_fn, rem_fn)
            if rem_pure_fn is not None:
                self._eval_irred_pure_fn_cache = _stitch(sc_fn, rem_pure_fn)
            else:
                self._irr_pure_build_args = (rem_backend, rem_pure_args, sc_fn, stitch_j)
        else:
            backend, fn, pure_fn, pure_args = _build_irred_fallback(
                irr_exps_u8, irr_orb_lens, max_irr_deg
            )
            self.chosen_irred_backend = backend
            self.eval_irred_fn = fn
            if pure_fn is not None:
                self._eval_irred_pure_fn_cache = pure_fn
            else:
                self._irr_pure_build_args = (backend, pure_args, None, None)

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
        self._rep_poly_agg = None
        self._rep_fingerprint_payload = None
        self.counts: Optional[Tuple[int, ...]] = None
        self.remainder_policy: Optional[str] = None
        self.max_rem_rows: Optional[int] = None
        self.dropped_orbit_indices = np.zeros(0, dtype=np.int32)
        self.kept_poly_indices = np.arange(raw_num_poly, dtype=np.int32)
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

        if num_atoms <= 64:
            s_inc = np.zeros((num_atoms, num_dist), dtype=np.float64)
            if num_dist > 0:
                s_inc[idx_i_np, np.arange(num_dist)] = 1.0
                s_inc[idx_j_np, np.arange(num_dist)] = -1.0
            self.S_inc: Optional[jax.Array] = jnp.asarray(s_inc, dtype=dtype)
        else:
            self.S_inc = None

        self.platform = jax.devices()[0].platform
        self._gpu_vram_bytes = _query_gpu_vram_bytes() if self.platform == "gpu" else 0
        self._cpu_flat_desc_fn: Optional[Callable[[jax.Array], jax.Array]] = None
        self._cpu_1wave_E_u8: Optional[jax.Array] = None
        self._cpu_1wave_seg: Optional[jax.Array] = None
        self._cpu_1wave_E_dtype: Optional[jax.Array] = None
        self._schur_cache: collections.OrderedDict[
            bytes, Optional[SchurLinearPlan]
        ] = collections.OrderedDict()

        self._init_gpu_1wave_buffers()

        (
            num_poly, orbit_len, flat_u8, orb_offsets, mono_degs,
            raw_to_uniq, raw_hashes, rng_h,
        ) = self._deduplicate_orbits()
        has_dup_orbits = self.has_dup_orbits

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

        irred_by_deg, deg_plans = compile_invariant_ring(
            flat_u8, orbit_len, by_deg, orb_offsets, raw_hashes,
            self.has_dup_orbits, rng_h, max_deg, num_dist, num_poly,
            dtype, min_saved_monos,
            max_targets=(
                None if _MAX_RING_TARGETS is _DEFAULT_MAX_RING_TARGETS
                else _MAX_RING_TARGETS
            ),
            max_matrix_bytes=(
                None if _MAX_RING_MATRIX_BYTES is _DEFAULT_MAX_RING_MATRIX_BYTES
                else _MAX_RING_MATRIX_BYTES
            ),
            max_solve_flops=(
                None if _MAX_RING_SOLVE_FLOPS is _DEFAULT_MAX_RING_SOLVE_FLOPS
                else _MAX_RING_SOLVE_FLOPS
            ),
            select_pivots=(
                None if _select_pivots_sparse is _DEFAULT_SELECT_PIVOTS
                else _select_pivots_sparse
            ),
            step_is_profitable=(
                None if _ring_step_is_profitable is _DEFAULT_RING_STEP_IS_PROFITABLE
                else _ring_step_is_profitable
            ),
        )

        deg0_orbits = irred_by_deg.get(0, []) if is_homogeneous else []
        deg1_orbits = irred_by_deg.get(1, []) if is_homogeneous else []
        handled_01 = set(deg0_orbits) | set(deg1_orbits)
        irred_higher = [
            k
            for d in sorted(irred_by_deg.keys())
            for k in irred_by_deg[d]
            if k not in handled_01
        ]

        self._init_irred_backend(
            flat_u8, orbit_len, orb_offsets, irred_higher, num_dist, dtype
        )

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
        # Dense reconstruction cost of the ring (rows x cols of every Wp / Wi).
        self._ring_dense_elems = sum(
            int(step[4].size) + (int(step[5].size) if step[5] is not None else 0)
            for step in compiled_steps
        )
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

    def _init_from_reps(
        self,
        *,
        counts: Any,
        rep_offsets: Any,
        rep_edges: Any,
        rep_exps: Any,
        orbit_lens: Any,
        poly_of_orbit: Any,
        coeff_of_orbit: Any,
        alpha: float,
        decay_kernel: str,
        dtype: Any,
        remainder_policy: str,
        max_rem_rows: int,
    ) -> None:
        """Zero-materialization initialization directly from CSR orbit representatives."""
        if remainder_policy not in ("lazy", "drop_unsupported", "error"):
            raise ValueError(
                f"remainder_policy must be 'lazy', 'drop_unsupported', or 'error', "
                f"got {remainder_policy!r}"
            )
        if not isinstance(max_rem_rows, (int, np.integer)) or int(max_rem_rows) < 0:
            raise ValueError(f"max_rem_rows must be a non-negative int, got {max_rem_rows!r}")
        max_rem_rows = int(max_rem_rows)
        self.remainder_policy = remainder_policy
        self.max_rem_rows = max_rem_rows

        alpha_val = _validate_alpha(alpha)
        self.alpha = alpha_val
        self.inv_neg_alpha = -1.0 / alpha_val
        self.ln_alpha = math.log(alpha_val)
        self.decay_kernel = decay_kernel
        self.dtype = dtype

        counts_t = tuple(int(c) for c in counts)
        if not counts_t or any(c <= 0 for c in counts_t):
            raise ValueError(f"counts must be non-empty positive integers, got {counts_t}")
        num_atoms = sum(counts_t)
        if num_atoms < 2:
            raise ValueError(f"At least 2 atoms are required, got {num_atoms}")
        num_dist = num_atoms * (num_atoms - 1) // 2
        self.counts = counts_t
        self.num_atoms = num_atoms
        self.num_dist = num_dist

        rep_offsets_arr = np.asarray(rep_offsets, dtype=np.int64)
        rep_edges_arr = np.asarray(rep_edges, dtype=np.int32)
        rep_exps_arr = np.asarray(rep_exps)
        orbit_lens_arr = np.asarray(orbit_lens, dtype=np.int64)

        if orbit_lens_arr.ndim != 1 or orbit_lens_arr.size == 0:
            raise ValueError("orbit_lens must be a non-empty 1D positive integer array")
        if int(orbit_lens_arr.min()) < 1:
            raise ValueError("orbit_lens entries must be >= 1")
        n_orbits = int(orbit_lens_arr.shape[0])

        if rep_offsets_arr.ndim != 1 or rep_offsets_arr.shape[0] != n_orbits + 1:
            raise ValueError(
                f"rep_offsets must have shape ({n_orbits + 1},), got {rep_offsets_arr.shape}"
            )
        if int(rep_offsets_arr[0]) != 0 or bool(np.any(np.diff(rep_offsets_arr) < 0)):
            raise ValueError("rep_offsets must start at 0 and be non-decreasing")
        nnz = int(rep_offsets_arr[-1])
        if rep_edges_arr.ndim != 1 or rep_edges_arr.shape[0] != nnz:
            raise ValueError(
                f"rep_edges must be 1D of length {nnz}, got shape={rep_edges_arr.shape}"
            )
        if rep_exps_arr.ndim != 1 or rep_exps_arr.shape[0] != nnz:
            raise ValueError(
                f"rep_exps must be 1D of length {nnz}, got shape={rep_exps_arr.shape}"
            )
        if rep_exps_arr.size:
            if not np.issubdtype(rep_exps_arr.dtype, np.integer) or rep_exps_arr.dtype == np.bool_:
                raise ValueError(f"rep_exps must be integer dtype, got {rep_exps_arr.dtype}")
            if int(rep_exps_arr.min()) < 1 or int(rep_exps_arr.max()) > 255:
                raise ValueError("rep_exps entries must lie in [1, 255]")
        rep_exps_u8 = rep_exps_arr.astype(np.uint8, copy=False)
        if rep_edges_arr.size and (
            int(rep_edges_arr.min()) < 0 or int(rep_edges_arr.max()) >= num_dist
        ):
            raise ValueError(f"rep_edges entries must lie in [0, {num_dist})")

        if poly_of_orbit is None:
            poly_arr = np.arange(n_orbits, dtype=np.int32)
            n_in_poly = n_orbits
        else:
            poly_arr = np.asarray(poly_of_orbit, dtype=np.int32)
            if poly_arr.ndim != 1 or poly_arr.shape[0] != n_orbits:
                raise ValueError(
                    f"poly_of_orbit must have length {n_orbits}, got {poly_arr.shape}"
                )
            if int(poly_arr.min()) < 0:
                raise ValueError("poly_of_orbit entries must be >= 0")
            n_in_poly = int(poly_arr.max()) + 1

        if coeff_of_orbit is None:
            coeff_arr = np.ones(n_orbits, dtype=np.float64)
        else:
            coeff_arr = np.asarray(coeff_of_orbit, dtype=np.float64)
            if coeff_arr.ndim != 1 or coeff_arr.shape[0] != n_orbits:
                raise ValueError(
                    f"coeff_of_orbit must have length {n_orbits}, got {coeff_arr.shape}"
                )

        # Common geometric arrays & platform state (no flat B allocated).
        self.raw_flat_u8 = None
        self.raw_orbit_len = None
        self._dedup_flat_u8 = None
        self._dedup_orbit_len = None
        self._basis_fingerprint = None
        self._gpu_1wave_E_u8 = None
        self._gpu_1wave_seg = None
        self._gpu_1wave_E_dtype = None
        self._cpu_flat_desc_fn = None
        self._cpu_1wave_E_u8 = None
        self._cpu_1wave_seg = None
        self._cpu_1wave_E_dtype = None
        self._schur_cache = collections.OrderedDict()
        self.has_dup_orbits = False
        self.raw_to_uniq_j = None
        self.compiled_steps = []
        self._ring_dense_elems = 0

        idx_i_np, idx_j_np = np.triu_indices(num_atoms, k=1)
        self.idx_i = jnp.asarray(idx_i_np, dtype=jnp.int32)
        self.idx_j = jnp.asarray(idx_j_np, dtype=jnp.int32)

        if num_atoms <= 64:
            s_inc = np.zeros((num_atoms, num_dist), dtype=np.float64)
            if num_dist > 0:
                s_inc[idx_i_np, np.arange(num_dist)] = 1.0
                s_inc[idx_j_np, np.arange(num_dist)] = -1.0
            self.S_inc: Optional[jax.Array] = jnp.asarray(s_inc, dtype=dtype)
        else:
            self.S_inc = None

        self.platform = jax.devices()[0].platform
        self._gpu_vram_bytes = _query_gpu_vram_bytes() if self.platform == "gpu" else 0

        tri, _ = _pair_layout(num_atoms)
        block_of = np.repeat(np.arange(len(counts_t), dtype=np.int32), counts_t)

        # Validate per-orbit edge uniqueness and partition by total degree.
        orb_degs = np.empty(n_orbits, dtype=np.int32)
        deg0_orbits: list[int] = []
        deg1_orbits: list[int] = []
        irred_higher: list[int] = []
        for k in range(n_orbits):
            a, b = int(rep_offsets_arr[k]), int(rep_offsets_arr[k + 1])
            re_k = rep_edges_arr[a:b]
            rx_k = rep_exps_u8[a:b]
            if re_k.size > 1 and np.unique(re_k).size != re_k.size:
                raise ValueError(f"Duplicate edge index in representative orbit {k}")
            d = int(rx_k.sum()) if rx_k.size else 0
            orb_degs[k] = d
            if d == 0:
                deg0_orbits.append(k)
            elif d == 1:
                deg1_orbits.append(k)
            else:
                irred_higher.append(k)

        def _slice_csr(orb_indices: list[int]):
            off = np.empty(len(orb_indices) + 1, dtype=np.int32)
            off[0] = 0
            e_parts = []
            x_parts = []
            lens = np.empty(len(orb_indices), dtype=np.int64)
            for idx, k in enumerate(orb_indices):
                a, b = int(rep_offsets_arr[k]), int(rep_offsets_arr[k + 1])
                e_parts.append(rep_edges_arr[a:b])
                x_parts.append(rep_exps_u8[a:b])
                off[idx + 1] = off[idx] + (b - a)
                lens[idx] = orbit_lens_arr[k]
            ed = np.concatenate(e_parts) if e_parts else np.zeros(0, dtype=np.int32)
            ex = np.concatenate(x_parts) if x_parts else np.zeros(0, dtype=np.uint8)
            return off, ed, ex, lens

        # Backend state defaults
        self.star_chord_plan: Optional[StarChordPlan] = None
        self.m_sc_saved = 0
        self._sc_slots_j = None
        self._rem_slots_j = None
        self._sc_rem_fn = None
        self._sc_rem_pure_fn = None
        self._sc_gpu_pallas_small = None
        self._eval_irred_pure_fn_cache = None
        self._irr_pure_build_args = None

        dropped_orbits_set: set[int] = set()
        dropped_polys_set: set[int] = set()
        kept_poly_indices = np.arange(n_in_poly, dtype=np.int32)

        if not irred_higher:
            self.has_irred_higher = False
            self.m_irr_total = 0
            self.n_irr_orbits = 0
            self.chosen_irred_backend = "none"
            self.eval_irred_fn = None
        else:
            irr_off, irr_ed, irr_ex, irr_lens64 = _slice_csr(irred_higher)
            sc_plan = compile_star_chord_from_reps(
                counts_t,
                irr_off,
                irr_ed,
                irr_ex,
                irr_lens64,
                dtype=dtype,
                skip_profitability_check=True,
            )

            # Determine uncovered slots
            if sc_plan is None:
                uncovered_slots = np.arange(len(irred_higher), dtype=np.int32)
            else:
                uncovered_slots = sc_plan.rem_slots

            if uncovered_slots.size > 0 and remainder_policy == "error":
                rem_rows_tot = int(irr_lens64[uncovered_slots].sum())
                raise ValueError(
                    f"{int(uncovered_slots.size)} orbit(s) ({rem_rows_tot:,} monomials) "
                    f"are not covered by Star-Chord compilation; pass "
                    f"remainder_policy='lazy' or 'drop_unsupported'."
                )

            if uncovered_slots.size > 0 and remainder_policy == "drop_unsupported":
                dropped_orbits_set = {irred_higher[int(s)] for s in uncovered_slots.tolist()}
                dropped_polys_set = {int(poly_arr[o]) for o in dropped_orbits_set}
                # Any orbit belonging to a dropped multi-orbit polynomial is also dropped
                # so every surviving output polynomial stays strictly G-invariant.
                for o in range(n_orbits):
                    if int(poly_arr[o]) in dropped_polys_set:
                        dropped_orbits_set.add(o)

                kept_poly_indices = np.asarray(
                    [p for p in range(n_in_poly) if p not in dropped_polys_set],
                    dtype=np.int32,
                )
                if kept_poly_indices.size == 0:
                    raise ValueError(
                        "All polynomials were dropped by remainder_policy='drop_unsupported'"
                    )

                deg0_orbits = [k for k in deg0_orbits if k not in dropped_orbits_set]
                deg1_orbits = [k for k in deg1_orbits if k not in dropped_orbits_set]

                if sc_plan is not None:
                    sc_surv = [
                        irred_higher[int(s)]
                        for s in sc_plan.sc_slots.tolist()
                        if irred_higher[int(s)] not in dropped_orbits_set
                    ]
                    need_recompile = len(sc_surv) != sc_plan.n_sc
                    irred_higher = sc_surv
                    if not irred_higher:
                        sc_plan = None
                    elif need_recompile:
                        irr_off, irr_ed, irr_ex, irr_lens64 = _slice_csr(irred_higher)
                        sc_plan = compile_star_chord_from_reps(
                            counts_t,
                            irr_off,
                            irr_ed,
                            irr_ex,
                            irr_lens64,
                            dtype=dtype,
                            skip_profitability_check=True,
                        )
                    else:
                        # Compact sc_slots to 0..n_sc-1 (exact same compiled eval_fn!)
                        n_sc = sc_plan.n_sc
                        sc_plan.sc_slots = np.arange(n_sc, dtype=np.int32)
                        sc_plan.rem_slots = np.zeros(0, dtype=np.int32)
                        sc_plan.stitch_perm = np.arange(n_sc, dtype=np.int32)
                        irr_lens64 = np.asarray(
                            [orbit_lens_arr[k] for k in irred_higher], dtype=np.int64
                        )
                else:
                    irred_higher = []

            self.has_irred_higher = len(irred_higher) > 0
            self.n_irr_orbits = len(irred_higher)
            self.m_irr_total = int(
                sum(int(orbit_lens_arr[k]) for k in irred_higher)
            )

            if not self.has_irred_higher:
                self.chosen_irred_backend = "none"
                self.eval_irred_fn = None
            elif sc_plan is not None and sc_plan.n_rem == 0:
                self.star_chord_plan = sc_plan
                self.m_sc_saved = sc_plan.saved_monos
                self._sc_slots_j = jnp.asarray(sc_plan.sc_slots, dtype=jnp.int32)
                self.chosen_irred_backend = "star_chord"
                self._eval_irred_pure_fn_cache = sc_plan.eval_fn
                self.eval_irred_fn = (
                    _build_gpu_vram_tiled_sc(
                        sc_plan.eval_fn,
                        sc_plan.peak_elems_per_frame,
                        self._gpu_vram_bytes,
                    )
                    if self.platform == "gpu"
                    else sc_plan.eval_fn
                )
            elif sc_plan is not None and sc_plan.n_rem > 0:
                # Lazy remainder expansion: expand ONLY sc_plan.rem_slots.
                rem_slots = sc_plan.rem_slots
                rem_lens64 = irr_lens64[rem_slots]
                rem_total_rows = int(rem_lens64.sum())
                if rem_total_rows > max_rem_rows:
                    raise ValueError(
                        f"Lazy remainder expansion requires {rem_total_rows:,} monomial rows "
                        f"across {int(rem_slots.size)} uncovered orbit(s), exceeding "
                        f"max_rem_rows={max_rem_rows:,}. Increase max_rem_rows or use "
                        f"remainder_policy='drop_unsupported'."
                    )
                rem_blocks = []
                for s in rem_slots.tolist():
                    orig_k = irred_higher[int(s)]
                    a, b = int(rep_offsets_arr[orig_k]), int(rep_offsets_arr[orig_k + 1])
                    rem_blocks.append(
                        expand_orbit_from_rep(
                            rep_edges_arr[a:b],
                            rep_exps_u8[a:b],
                            counts_t,
                            idx_i_np,
                            idx_j_np,
                            tri,
                            expected_len=int(orbit_lens_arr[orig_k]),
                        )
                    )
                rem_exps_u8 = np.vstack(rem_blocks)
                rem_orb_lens = rem_lens64.astype(np.int32)
                rem_max_deg = max(1, int(rem_exps_u8.sum(axis=1).max()))
                rem_backend, rem_fn, rem_pure_fn, rem_pure_args = (
                    self._build_irred_fallback(rem_exps_u8, rem_orb_lens, rem_max_deg)
                )
                self.star_chord_plan = sc_plan
                self.m_sc_saved = sc_plan.saved_monos
                self._sc_slots_j = jnp.asarray(sc_plan.sc_slots, dtype=jnp.int32)
                self._rem_slots_j = jnp.asarray(sc_plan.rem_slots, dtype=jnp.int32)
                self._sc_rem_fn = rem_fn
                self._sc_rem_pure_fn = rem_pure_fn
                stitch_j = jnp.asarray(sc_plan.stitch_perm, dtype=jnp.int32)
                sc_fn = sc_plan.eval_fn
                sc_runtime_fn = (
                    _build_gpu_vram_tiled_sc(
                        sc_fn, sc_plan.peak_elems_per_frame, self._gpu_vram_bytes
                    )
                    if self.platform == "gpu"
                    else sc_fn
                )

                def _stitch(fn_sc, fn_rem):
                    def _eval(y):
                        return jnp.concatenate([fn_sc(y), fn_rem(y)], axis=-1)[
                            ..., stitch_j
                        ]

                    return _eval

                self.chosen_irred_backend = f"star_chord+{rem_backend}"
                self.eval_irred_fn = _stitch(sc_runtime_fn, rem_fn)
                if rem_pure_fn is not None:
                    self._eval_irred_pure_fn_cache = _stitch(sc_fn, rem_pure_fn)
                else:
                    self._irr_pure_build_args = (
                        rem_backend,
                        rem_pure_args,
                        sc_fn,
                        stitch_j,
                    )
            else:
                # sc_plan is None under remainder_policy="lazy": expand all irred_higher.
                tot_irr_rows = int(irr_lens64.sum())
                if tot_irr_rows > max_rem_rows:
                    raise ValueError(
                        f"No orbits were compiled by Star-Chord; expanding {tot_irr_rows:,} "
                        f"monomial rows exceeds max_rem_rows={max_rem_rows:,}."
                    )
                irr_blocks = []
                for orig_k in irred_higher:
                    a, b = int(rep_offsets_arr[orig_k]), int(rep_offsets_arr[orig_k + 1])
                    irr_blocks.append(
                        expand_orbit_from_rep(
                            rep_edges_arr[a:b],
                            rep_exps_u8[a:b],
                            counts_t,
                            idx_i_np,
                            idx_j_np,
                            tri,
                            expected_len=int(orbit_lens_arr[orig_k]),
                        )
                    )
                irr_exps_u8 = np.vstack(irr_blocks)
                irr_orb_lens = irr_lens64.astype(np.int32)
                max_irr_deg = max(1, int(irr_exps_u8.sum(axis=1).max()))
                backend, fn, pure_fn, pure_args = self._build_irred_fallback(
                    irr_exps_u8, irr_orb_lens, max_irr_deg
                )
                self.chosen_irred_backend = backend
                self.eval_irred_fn = fn
                if pure_fn is not None:
                    self._eval_irred_pure_fn_cache = pure_fn
                else:
                    self._irr_pure_build_args = (backend, pure_args, None, None)

        # Build running_order over surviving orbits (original orbit indices)
        running_order_orig: list[int] = []
        self.n_deg0 = len(deg0_orbits)
        if deg0_orbits:
            self.deg0_vec = jnp.asarray(
                [float(orbit_lens_arr[k]) for k in deg0_orbits], dtype=dtype
            )
            running_order_orig.extend(deg0_orbits)
        else:
            self.deg0_vec = None

        self.n_deg1 = len(deg1_orbits)
        if deg1_orbits:
            W_deg1 = np.zeros((num_dist, len(deg1_orbits)), dtype=np.float64)
            bu_all = block_of[idx_i_np]
            bv_all = block_of[idx_j_np]
            for col, k in enumerate(deg1_orbits):
                a = int(rep_offsets_arr[k])
                e_id = int(rep_edges_arr[a])
                b0 = int(block_of[idx_i_np[e_id]])
                b1 = int(block_of[idx_j_np[e_id]])
                if b0 > b1:
                    b0, b1 = b1, b0
                mask = (bu_all == b0) & (bv_all == b1)
                if int(mask.sum()) != int(orbit_lens_arr[k]):
                    raise ValueError(
                        f"Degree-1 orbit {k} expected length {int(orbit_lens_arr[k])}, "
                        f"got {int(mask.sum())} edges for blocks ({b0}, {b1})"
                    )
                W_deg1[mask, col] = 1.0
            self.W_deg1 = jnp.asarray(W_deg1, dtype=dtype)
            running_order_orig.extend(deg1_orbits)
        else:
            self.W_deg1 = None

        if irred_higher:
            running_order_orig.extend(irred_higher)

        # Compact surviving orbits to contiguous indices 0 .. n_surv_orbits - 1
        surv_orig_orbits = sorted(running_order_orig)
        n_surv_orbits = len(surv_orig_orbits)
        orig_to_surv = {orig_k: i for i, orig_k in enumerate(surv_orig_orbits)}
        running_order = [orig_to_surv[orig_k] for orig_k in running_order_orig]
        g_to_run = {k: idx for idx, k in enumerate(running_order)}

        self.num_poly = n_surv_orbits
        self.dropped_orbit_indices = np.asarray(sorted(dropped_orbits_set), dtype=np.int32)
        self.kept_poly_indices = kept_poly_indices

        n_out_poly = int(kept_poly_indices.shape[0])
        self.raw_num_poly = n_out_poly

        # Remap poly_of_orbit / coeff_of_orbit to surviving compact orbit/poly indices
        old_p_to_new = {int(old_p): new_p for new_p, old_p in enumerate(kept_poly_indices.tolist())}
        surv_poly = np.asarray(
            [old_p_to_new[int(poly_arr[orig_k])] for orig_k in surv_orig_orbits],
            dtype=np.int32,
        )
        surv_coeff = np.asarray(
            [float(coeff_arr[orig_k]) for orig_k in surv_orig_orbits],
            dtype=np.float64,
        )
        is_identity_poly_map = (
            n_out_poly == n_surv_orbits
            and np.array_equal(surv_poly, np.arange(n_surv_orbits, dtype=np.int32))
            and bool(np.all(surv_coeff == 1.0))
        )
        if is_identity_poly_map:
            self._rep_poly_agg = None
        else:
            self._rep_poly_agg = (
                jnp.asarray(surv_poly, dtype=jnp.int32),
                jnp.asarray(surv_coeff, dtype=dtype),
                n_out_poly,
            )

        self.is_pure_irred_identity = (
            self._rep_poly_agg is None
            and self.n_deg0 == 0
            and self.n_deg1 == 0
            and running_order == list(range(n_surv_orbits))
        )
        uniq_to_run = np.asarray(
            [g_to_run[k] for k in range(n_surv_orbits)], dtype=np.int32
        )
        self.final_perm = jnp.asarray(uniq_to_run, dtype=jnp.int32)
        self.run_to_uniq = jnp.asarray(running_order, dtype=jnp.int32)

        surv_lens = orbit_lens_arr[surv_orig_orbits]
        surv_degs = orb_degs[surv_orig_orbits]
        self.basis_info = BasisInfo(
            num_atoms=num_atoms,
            num_flat_mono=int(surv_lens.sum()),
            num_poly=n_out_poly,
            max_degree=int(surv_degs.max()) if surv_degs.size else 0,
        )
        # Compact deterministic fingerprint payload (O(nnz), never touches flat B)
        fp_off, fp_ed, fp_ex, fp_lens = _slice_csr(surv_orig_orbits)
        self._rep_fingerprint_payload = (
            counts_t,
            n_out_poly,
            fp_off,
            fp_ed,
            fp_ex,
            fp_lens,
            surv_poly,
            surv_coeff,
        )

    def basis_fingerprint(self) -> str:
        """Hex SHA-256 digest of the raw flat basis, computed once and cached.

        Covers the ``(M, D)`` shape, the polynomial count, the uint8 exponent
        matrix and the int32 orbit lengths, so any change to the basis content
        or ordering produces a different digest.  ``Init`` pays nothing until
        ``save()`` / ``from_file()`` requests it.
        """
        if self._basis_fingerprint is None:
            h = hashlib.sha256()
            if self.raw_flat_u8 is not None:
                h.update(
                    f"{self.raw_flat_u8.shape[0]}:{self.raw_flat_u8.shape[1]}:"
                    f"{self.raw_orbit_len.shape[0]}|".encode("ascii")
                )
                h.update(np.ascontiguousarray(self.raw_flat_u8, dtype=np.uint8).tobytes())
                h.update(np.ascontiguousarray(self.raw_orbit_len, dtype=np.int32).tobytes())
            else:
                (
                    counts_t,
                    n_out_poly,
                    fp_off,
                    fp_ed,
                    fp_ex,
                    fp_lens,
                    surv_poly,
                    surv_coeff,
                ) = self._rep_fingerprint_payload
                h.update(
                    f"reps_v1:{counts_t}:{n_out_poly}:{fp_lens.shape[0]}|".encode("ascii")
                )
                h.update(np.ascontiguousarray(fp_off, dtype=np.int32).tobytes())
                h.update(np.ascontiguousarray(fp_ed, dtype=np.int32).tobytes())
                h.update(np.ascontiguousarray(fp_ex, dtype=np.uint8).tobytes())
                h.update(np.ascontiguousarray(fp_lens, dtype=np.int64).tobytes())
                h.update(np.ascontiguousarray(surv_poly, dtype=np.int32).tobytes())
                h.update(np.ascontiguousarray(surv_coeff, dtype=np.float64).tobytes())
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
                    if self.platform == "gpu" and rem_m > 8192:
                        return build_gpu_u_chunked_irred(
                            rem_exps, rem_lens, rem_max_d, self.dtype
                        )
                    return build_pure_lax_chunked_irred(
                        rem_exps, rem_lens, rem_max_d, self.dtype
                    )

                # None until a remainder evaluator is built; an eager hybrid arrives with sc_fn set.
                rem_pure = None
                if (
                    sc_fn is None
                    and self._dedup_flat_u8 is not None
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

    def _has_fragmented_irred_orbits(self) -> bool:
        """Return True when irreducible orbits are shorter than a 32-lane Pallas tile."""
        return (
            self.n_irr_orbits > 0
            and not _star_chord_compression_is_profitable(
                self.m_irr_total, self.n_irr_orbits
            )
        )

    def _should_use_gpu_1wave(self, batch_size: int, dt: Any) -> bool:
        """Return True when single-wave 1-pass evaluation beats multi-kernel/Pallas launch on GPU."""
        m = self.basis_info.num_flat_mono
        if (
            self._gpu_1wave_E_u8 is None
            or m > 400_000
            or self.chosen_irred_backend == "star_chord"
        ):
            return False
        low_compression = self.m_irr_total >= (m // 2)
        fragmented_orbits = self._has_fragmented_irred_orbits()
        if jnp.dtype(dt) == jnp.float32:
            if low_compression:
                if batch_size < 32:
                    return m <= 25_000 or fragmented_orbits
                return batch_size <= 512 and batch_size * m <= 100_000_000
            return len(self.compiled_steps) > 0 and batch_size * m < 6_000_000
        if low_compression:
            if fragmented_orbits:
                return batch_size <= 512 and batch_size * m <= 90_000_000
            return m <= 25_000 and batch_size * m < 1_000_000
        return len(self.compiled_steps) > 0 and batch_size * m < 1_000_000

    def _should_use_gpu_1wave_hessian(self, dt: Any) -> bool:
        """Return True when the B = 1 analytical Hessian is fastest on the 1-wave path.

        Routing only; ``Init`` / ``Desc`` / ``E`` / ``E+F`` keep using
        ``_should_use_gpu_1wave`` / ``_should_use_gpu_1wave_desc``.
        """
        if not self._ensure_gpu_1wave_hessian_buffers(dt):
            return False
        m = self.basis_info.num_flat_mono
        n_cols = min(3 * self.num_atoms, self.num_dist)
        is_f32 = jnp.dtype(dt) == jnp.float32
        if self.chosen_irred_backend == "star_chord":
            # A single small GEMM beats ~30 Star-Chord launches. FP64 uses a 10x
            # tighter FLOP budget than FP32 so tiny bases (e.g. ethanol, ~33M)
            # take 1-wave while medium/large FP64 bases (benzene ~146M,
            # naphthalene, aspirin) keep the Star-Chord win.
            max_flops = 500_000_000 if is_f32 else 50_000_000
            return n_cols * m * self.num_dist <= max_flops
        if self.chosen_irred_backend == "xla":
            return self._should_use_gpu_1wave(1, dt)
        # Hybrid Star-Chord + remainder bases that already eliminated >=50% of
        # flat monomials stay on the compressed Star-Chord + GPU u-space
        # remainder path instead of expanding all M raw monomials in 1-wave.
        # Non-Star-Chord bases (e.g. pure algebraic pallas/cpu_scan) keep the
        # 512 MB 1-wave tangent guard so medium bases avoid lazy Star-Chord overhead.
        if self.star_chord_plan is not None and self.m_sc_saved > 0:
            rem_m = self.m_irr_total - self.m_sc_saved
            if rem_m <= (m // 2):
                return False
        return n_cols * m * (4 if is_f32 else 8) <= 512_000_000

    def _ensure_cpu_1wave_arrays(self) -> None:
        """Lazily build compact row-major 1-wave buffers for CPU low-symmetry / Hessian paths."""
        if self._cpu_1wave_E_u8 is not None:
            return
        with jax.ensure_compile_time_eval():
            m = self.basis_info.num_flat_mono
            self._cpu_1wave_E_u8 = jnp.asarray(self.raw_flat_u8, dtype=jnp.uint8)
            self._cpu_1wave_seg = jnp.asarray(
                np.repeat(
                    np.arange(self.raw_num_poly, dtype=np.int32),
                    self.raw_orbit_len,
                ),
                dtype=jnp.int32,
            )
            # Pre-cast compact FP64 bases (<= 8 MB) once to avoid per-call uint8 -> FP64 casts.
            self._cpu_1wave_E_dtype = (
                jnp.asarray(self.raw_flat_u8, dtype=self.dtype)
                if (
                    0 < m
                    and m * self.num_dist <= 1_000_000
                    and jnp.dtype(self.dtype) == jnp.float64
                )
                else None
            )

    def _get_1wave_E_and_seg(self, dt: Any) -> Tuple[jax.Array, jax.Array]:
        """Return ``(E_dt, seg)`` for the active 1-wave path (GPU or lazy CPU)."""
        if self._gpu_1wave_E_u8 is not None:
            return self._get_gpu_1wave_E(dt), self._gpu_1wave_seg
        self._ensure_cpu_1wave_arrays()
        cached = self._cpu_1wave_E_dtype
        if cached is not None and cached.dtype == jnp.dtype(dt):
            return cached, self._cpu_1wave_seg
        return self._cpu_1wave_E_u8.astype(dt), self._cpu_1wave_seg

    def _is_cpu_low_sym_1wave(self) -> bool:
        """Return True for large low-symmetry CPU bases with no ring/Star-Chord compression."""
        if self.raw_flat_u8 is None:
            return False
        m = self.basis_info.num_flat_mono
        return (
            self.platform == "cpu"
            and self.chosen_irred_backend == "cpu_scan"
            and not self.compiled_steps
            and self.star_chord_plan is None
            and 8_192 < m <= 200_000
            and self.num_dist <= 32
            and self.raw_num_poly > 0
            and m <= 2 * self.raw_num_poly
        )

    def _should_use_cpu_1wave_hessian(self, dt: Any) -> bool:
        """Return True when CPU B = 1 analytical Hessian would otherwise run pure-LAX lax.scan."""
        if self.raw_flat_u8 is None:
            return False
        if self.platform != "cpu" or self.chosen_irred_backend not in (
            "cpu_scan",
            "star_chord+cpu_scan",
        ):
            return False
        m = self.basis_info.num_flat_mono
        rem_m = self.m_irr_total - self.m_sc_saved
        if not (_PURE_LAX_FLAT_MAX_MONOS < rem_m and m <= 2_000_000):
            return False
        n_cols = min(3 * self.num_atoms, self.num_dist)
        if n_cols * m * jnp.dtype(dt).itemsize > 512_000_000:
            return False
        self._ensure_cpu_1wave_arrays()
        return True

    def _should_use_1wave_hessian(self, dt: Any) -> bool:
        """Return True when B = 1 analytical Hessian routes to the 1-wave u-space path."""
        return (
            self._should_use_gpu_1wave_hessian(dt)
            or self._should_use_cpu_1wave_hessian(dt)
        )

    def _should_use_gpu_1wave_desc(self, batch_size: int) -> bool:
        """Return True when small-batch GPU descriptor evaluation beats Pallas launch latency."""
        m = self.basis_info.num_flat_mono
        if (
            self._gpu_1wave_E_u8 is None
            or m > 400_000
            or self.chosen_irred_backend == "star_chord"
        ):
            return False
        if self._ring_desc_is_more_expensive_than_flat():
            # Dense ring reconstruction loses to the flat basis here, so bypass the
            # compression guard below and evaluate the raw monomials in one wave.
            return batch_size <= 512 and batch_size * m <= 90_000_000
        if self.m_irr_total < (m // 2):
            return False
        if self._has_fragmented_irred_orbits():
            return batch_size <= 512 and batch_size * m <= 90_000_000
        return m <= 25_000 and batch_size * m <= 800_000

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
        p_orb = p_run[..., self.final_perm]
        if self._rep_poly_agg is not None:
            poly_j, coeff_j, n_out = self._rep_poly_agg
            c_cast = coeff_j.astype(dt) if coeff_j.dtype != dt else coeff_j
            p_w = p_orb * c_cast
            if p_w.ndim == 1:
                return jax.ops.segment_sum(p_w, poly_j, num_segments=n_out)
            return jnp.moveaxis(
                jax.ops.segment_sum(
                    jnp.moveaxis(p_w, -1, 0), poly_j, num_segments=n_out
                ),
                0,
                -1,
            )
        return p_orb

    def _coords_to_u(self, xyz: jax.Array) -> jax.Array:
        diff = xyz[..., self.idx_i, :] - xyz[..., self.idx_j, :]
        r = jnp.linalg.norm(diff, axis=-1)
        return self._r_to_u(r)

    def _ring_desc_is_more_expensive_than_flat(self) -> bool:
        """Return True when the dense ring reconstruction costs more than the flat basis."""
        return (
            self.raw_flat_u8 is not None
            and len(self.compiled_steps) > 0
            and self.basis_info.num_flat_mono <= 400_000
            and self._ring_dense_elems
            > self.basis_info.num_flat_mono * max(4, self.num_dist)
        )

    def _get_cpu_flat_desc_fn(self) -> Callable[[jax.Array], jax.Array]:
        """Lazily build a flat CPU descriptor evaluator for a cheap bare ``desc(xyz)``."""
        if self._cpu_flat_desc_fn is None:
            with jax.ensure_compile_time_eval():
                self._cpu_flat_desc_fn = build_cpu_chunked_scan_irred(
                    np.asarray(self.raw_flat_u8, dtype=np.uint8),
                    np.asarray(self.raw_orbit_len, dtype=np.int32),
                    max(1, int(self.basis_info.max_degree)),
                    self.dtype,
                )
        return self._cpu_flat_desc_fn

    def _est_bytes_per_frame(self, dt: Any, *, is_ef: bool) -> int:
        """Estimate per-frame working-set bytes for cache (CPU) / VRAM (GPU) batch tiling."""
        itemsize = jnp.dtype(dt).itemsize
        sc = self.star_chord_plan
        if sc is not None:
            # Star-Chord forward ~1.5x primary (N,N) tensors; E+F reverse-mode ~3-4x.
            mult = 4 if (is_ef and self.platform == "cpu") else (3 if is_ef else 2)
            elems = sc.peak_elems_per_frame * mult
            rem_m = self.m_irr_total - self.m_sc_saved
            if rem_m > 0:
                elems += min(rem_m, 4096) * max(1, int(self.basis_info.max_degree)) * 2
            return int(elems * itemsize)
        if self.chosen_irred_backend == "cpu_scan":
            m_irr = self.m_irr_total
            n_irr = self.n_irr_orbits
            if (
                0 < m_irr <= 200_000
                and self.num_dist <= 32
                and n_irr > 0
                and m_irr <= 2 * n_irr
            ):
                # use_logexp materializes (B, m_irr) monomials + output + AD copies.
                return int(m_irr * (4 if is_ef else 2) * itemsize)
            chunk = min(m_irr, 4096) if m_irr > 6144 else m_irr
            md = max(1, int(self.basis_info.max_degree))
            return int((chunk * (md + 2) + self.raw_num_poly * 2) * itemsize)
        return int((self.raw_num_poly * 4 + self.num_dist * 4) * itemsize)

    def _choose_batch_tile(self, batch_size: int, dt: Any, *, is_ef: bool) -> int:
        """Choose a batch tile size (0 = untiled) for CPU L3 residency or GPU VRAM safety."""
        if not isinstance(batch_size, int) or batch_size <= 32:
            return 0
        if self.platform == "cpu":
            if self.chosen_irred_backend == "xla":
                return 0
            bpf = self._est_bytes_per_frame(dt, is_ef=is_ef)
            budget = int(self._CPU_CACHE_BUDGET_BYTES)
            if batch_size * bpf <= budget:
                return 0
            for cand in (64, 32, 16, 8):
                if cand < batch_size and cand * bpf <= budget:
                    return cand
            return 8 if batch_size > 8 else 0
        if self.platform == "gpu" and self._gpu_vram_bytes > 0 and batch_size > 256:
            bpf = self._est_bytes_per_frame(dt, is_ef=is_ef)
            if batch_size * bpf <= int(0.42 * self._gpu_vram_bytes):
                return 0
            target = int(0.25 * self._gpu_vram_bytes)
            for cand in (2048, 1024, 512, 256, 128):
                if cand < batch_size and cand * bpf <= target:
                    return cand
            return 128 if batch_size > 128 else 0
        return 0

    def __call__(self, xyz: jax.Array) -> jax.Array:
        if (
            self.platform == "cpu"
            and not is_export_or_symbolic_tracing(xyz)
            and not has_ad_tracer(xyz)
        ):
            if xyz.ndim <= 3 and self._is_cpu_low_sym_1wave():
                self._ensure_cpu_1wave_arrays()
                return self._eval_p_from_u_1wave(self._coords_to_u(xyz))
            if self._ring_desc_is_more_expensive_than_flat():
                # Bare descriptor evaluation only: the NN readout keeps its folded ring.
                return self._get_cpu_flat_desc_fn()(self.coords_to_y(xyz))
        if is_export_or_symbolic_tracing(xyz) or has_ad_tracer(xyz):
            return self.eval_y(self.coords_to_y(xyz))
        if xyz.ndim == 3 and isinstance(xyz.shape[0], int):
            B = int(xyz.shape[0])
            if self._should_use_gpu_1wave_desc(B):
                return self._eval_p_from_u_1wave(self._coords_to_u(xyz))
            tile = self._choose_batch_tile(B, xyz.dtype, is_ef=False)
            if tile > 0:
                return _tile_batch_scan(
                    lambda xb: self.eval_y(self.coords_to_y(xb)), xyz, tile
                )
            return self.eval_y(self.coords_to_y(xyz))
        if self.platform != "cpu" and not self._should_use_gpu_1wave_desc(1) and self._gpu_vram_bytes <= 0:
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
            if isinstance(axis_size, int) and not has_ad_tracer(xb):
                tile = self._choose_batch_tile(axis_size, xb.dtype, is_ef=False)
                if tile > 0:
                    return (
                        _tile_batch_scan(
                            lambda xt: self.eval_y(self.coords_to_y(xt)), xb, tile
                        ),
                        True,
                    )
            return self.eval_y(self.coords_to_y(xb)), True

        return _desc_1d(xyz)

    def prepare_readout_weights(self, A_raw: jax.Array):
        dt = A_raw.dtype
        if self._rep_poly_agg is not None:
            poly_j, coeff_j, _ = self._rep_poly_agg
            c_cast = coeff_j.astype(dt) if coeff_j.dtype != dt else coeff_j
            if A_raw.ndim == 1:
                A_uniq = A_raw[poly_j] * c_cast
            else:
                A_uniq = A_raw[poly_j] * c_cast[:, None]
        elif self.has_dup_orbits:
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
                    W_sc_eff = sc.fold_readout(A_sc)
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
        use_pure = pure_lax or has_jvp_tracer(y)
        dt = y.dtype
        tag = prepared[0]
        if tag == "direct":
            a_raw = prepared[1]
            a_cast = a_raw.astype(dt) if a_raw.dtype != dt else a_raw
            return _mm_hi(self.eval_y(y, pure_lax=use_pure), a_cast)
        if tag == "sc_folded":
            _, c0, A_y1, W_sc_eff, A_rem, A_raw = prepared
            if (
                not use_pure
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
                if use_pure:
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
        p_run, top_info, _ = self._eval_core(y, pure_lax=use_pure)
        return _mm_hi(p_run, a_pre) + _mm_hi(top_info[0], a_top)

    # ------------------------------------------------------------------
    # GPU Single-Wave 1-Pass + Adaptive Batching for Linear & PIP-NN
    # ------------------------------------------------------------------
    def _eval_p_from_u_1wave(self, u: jax.Array) -> jax.Array:
        E, seg = self._get_1wave_E_and_seg(u.dtype)
        if u.ndim == 1:
            flat_m = jnp.exp(_mm_hi(E, u))
            if self.basis_info.num_flat_mono == self.raw_num_poly:
                return flat_m
            return jax.ops.segment_sum(
                flat_m,
                seg,
                num_segments=self.raw_num_poly,
                indices_are_sorted=True,
            )
        # Batched u: (B, D) -> E @ u.T: (M, B) keeps B contiguous for aligned BLAS & axis-0 segment_sum
        flat_m_T = jnp.exp(_mm_hi(E, u.T))
        if self.basis_info.num_flat_mono == self.raw_num_poly:
            return flat_m_T.T
        return jax.ops.segment_sum(
            flat_m_T,
            seg,
            num_segments=self.raw_num_poly,
            indices_are_sorted=True,
        ).T

    def _is_schur_linear_eligible(self, *, force: bool = False) -> bool:
        """Check whether this basis qualifies for Schur-block bilinear linear contraction."""
        if self.raw_flat_u8 is None or self.raw_orbit_len is None:
            return False
        max_deg = self.basis_info.max_degree
        if not (1 <= max_deg <= 4) or self.num_dist <= 0:
            return False
        max_d = (
            self._SCHUR_LINEAR_MAX_DIST_D3
            if max_deg <= 3
            else self._SCHUR_LINEAR_MAX_DIST_D4
        )
        if self.num_dist > max_d:
            return False
        if not force:
            if self.basis_info.num_flat_mono < int(self._SCHUR_LINEAR_MIN_MONOS):
                return False
            if (
                self.chosen_irred_backend == "star_chord"
                and self._sc_rem_fn is None
                and self.basis_info.num_poly < 2_000
            ):
                return False
        return True

    def _get_schur_linear_plan(
        self, coeffs: jax.Array, *, force: bool = False
    ) -> Optional[SchurLinearPlan]:
        """Lazily compile and LRU-cache a verified SchurLinearPlan for concrete ``coeffs``."""
        if not self._is_schur_linear_eligible(force=force):
            return None
        if isinstance(coeffs, jax.core.Tracer) or has_ad_tracer(coeffs):
            return None
        with jax.ensure_compile_time_eval():
            coeffs_np = np.ascontiguousarray(
                np.asarray(coeffs, dtype=np.float64)
            ).reshape(-1)
            if coeffs_np.size != self.raw_num_poly:
                return None
            key = hashlib.blake2b(
                coeffs_np.tobytes() + (b"\x01" if force else b"\x00"),
                digest_size=16,
            ).digest()
            if key in self._schur_cache:
                self._schur_cache.move_to_end(key)
                return self._schur_cache[key]
            schur = compile_schur_linear_plan(
                self.raw_flat_u8,
                self.raw_orbit_len,
                coeffs_np,
                alpha=self.alpha,
                decay_kernel=self.decay_kernel,
                verify=True,
            )
            if schur is not None and not force:
                mono_work = max(
                    50_000,
                    self.basis_info.num_flat_mono * max(1, self.basis_info.max_degree),
                )
                if schur.est_fmas_ef > mono_work:
                    schur = None
            self._schur_cache[key] = schur
            while len(self._schur_cache) > int(self._SCHUR_LINEAR_CACHE_MAX):
                self._schur_cache.popitem(last=False)
            return schur

    def _choose_schur_batch_tile(
        self, schur: SchurLinearPlan, batch_size: int, dt: Any
    ) -> int:
        """Choose a memory-safe batch tile size for Schur SoA evaluation (0 = no tiling)."""
        if batch_size <= 64:
            return 0
        bpf = schur.batch_peak_bytes_per_frame(dt)
        if bpf <= 0:
            return 0
        if self.platform == "gpu":
            budget = (
                min(2_000_000_000, max(256_000_000, self._gpu_vram_bytes // 6))
                if self._gpu_vram_bytes > 0
                else 512_000_000
            )
        else:
            budget = 128 * 1024 * 1024
        if batch_size * bpf <= budget:
            return 0
        return max(32, min(4096, budget // bpf))

    def linear_energy(self, xyz: jax.Array, coeffs: jax.Array) -> jax.Array:
        if not is_export_or_symbolic_tracing(xyz):
            schur = self._get_schur_linear_plan(coeffs)
            if schur is not None:
                out_dt = jnp.result_type(xyz.dtype, coeffs.dtype)
                evs = schur.get_evaluators(out_dt, self.platform)
                if has_ad_tracer(xyz):
                    return (
                        evs["eval_batch_e"](xyz)
                        if xyz.ndim == 3
                        else evs["eval_1d_e"](xyz)
                    )
                if xyz.ndim == 3 and isinstance(xyz.shape[0], int):
                    tile = self._choose_schur_batch_tile(
                        schur, int(xyz.shape[0]), out_dt
                    )
                    if tile > 0:
                        return _tile_batch_scan(evs["eval_batch_e"], xyz, tile)
                    return evs["eval_batch_e"](xyz)

                @custom_batching.custom_vmap
                def _schur_e_1d(x1: jax.Array) -> jax.Array:
                    return evs["eval_1d_e"](x1)

                @_schur_e_1d.def_vmap
                def _schur_e_vmap(axis_size, in_b, xb):
                    if not in_b[0]:
                        return _schur_e_1d(xb), False
                    if has_ad_tracer(xb):
                        return jax.vmap(evs["eval_1d_e"])(xb), True
                    if isinstance(axis_size, int):
                        if self.platform == "cpu" and axis_size < 4:
                            return jax.vmap(evs["eval_1d_e"])(xb), True
                        tile = self._choose_schur_batch_tile(schur, axis_size, out_dt)
                        if tile > 0:
                            return _tile_batch_scan(evs["eval_batch_e"], xb, tile), True
                    return evs["eval_batch_e"](xb), True

                return _schur_e_1d(xyz)

        if (
            xyz.ndim <= 3
            and not is_export_or_symbolic_tracing(xyz)
            and not has_ad_tracer(xyz, coeffs)
            and self._gpu_1wave_E_u8 is None
            and self._is_cpu_low_sym_1wave()
        ):
            E, seg = self._get_1wave_E_and_seg(xyz.dtype)
            c_flat = (
                coeffs.astype(xyz.dtype)
                if self.basis_info.num_flat_mono == self.raw_num_poly
                else coeffs.astype(xyz.dtype)[seg]
            )
            u = self._coords_to_u(xyz)
            if u.ndim == 1:
                return jnp.dot(
                    jnp.exp(_mm_hi(E, u)),
                    c_flat,
                    precision=jax.lax.Precision.HIGHEST,
                )
            return _mm_hi(jnp.exp(_mm_hi(E, u.T)).T, c_flat)
        if is_export_or_symbolic_tracing(xyz) or has_ad_tracer(xyz, coeffs):
            prep = self.prepare_readout_weights(coeffs)
            return self.readout_from_y_prepared(self.coords_to_y(xyz), prep)
        if xyz.ndim == 3 and isinstance(xyz.shape[0], int):
            prep = self.prepare_readout_weights(coeffs)
            tile = self._choose_batch_tile(int(xyz.shape[0]), xyz.dtype, is_ef=False)
            if tile > 0:
                return _tile_batch_scan(
                    lambda xt: self.readout_from_y_prepared(self.coords_to_y(xt), prep),
                    xyz,
                    tile,
                )
            return self.readout_from_y_prepared(self.coords_to_y(xyz), prep)

        @custom_batching.custom_vmap
        def _lin_e_1d(x1: jax.Array) -> jax.Array:
            prep = self.prepare_readout_weights(coeffs)
            return self.readout_from_y_prepared(self.coords_to_y(x1), prep)

        @_lin_e_1d.def_vmap
        def _lin_e_vmap(axis_size, in_b, xb):
            if not in_b[0]:
                return _lin_e_1d(xb), False
            prep = self.prepare_readout_weights(coeffs)
            if isinstance(axis_size, int) and not has_ad_tracer(xb):
                tile = self._choose_batch_tile(axis_size, xb.dtype, is_ef=False)
                if tile > 0:
                    return (
                        _tile_batch_scan(
                            lambda xt: self.readout_from_y_prepared(
                                self.coords_to_y(xt), prep
                            ),
                            xb,
                            tile,
                        ),
                        True,
                    )
            return self.readout_from_y_prepared(self.coords_to_y(xb), prep), True

        return _lin_e_1d(xyz)

    def linear_energy_and_forces(
        self, xyz: jax.Array, coeffs: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        if not is_export_or_symbolic_tracing(xyz):
            schur = self._get_schur_linear_plan(coeffs)
            if schur is not None:
                out_dt = jnp.result_type(xyz.dtype, coeffs.dtype)
                evs = schur.get_evaluators(out_dt, self.platform)
                if has_ad_tracer(xyz):
                    return (
                        evs["eval_batch_ef"](xyz)
                        if xyz.ndim == 3
                        else evs["eval_1d_ef"](xyz)
                    )
                if xyz.ndim == 3 and isinstance(xyz.shape[0], int):
                    tile = self._choose_schur_batch_tile(
                        schur, int(xyz.shape[0]), out_dt
                    )
                    if tile > 0:
                        return _tile_batch_scan(evs["eval_batch_ef"], xyz, tile)
                    return evs["eval_batch_ef"](xyz)

                @custom_batching.custom_vmap
                def _schur_ef_1d(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
                    return evs["eval_1d_ef"](x1)

                @_schur_ef_1d.def_vmap
                def _schur_ef_vmap(axis_size, in_b, xb):
                    if not in_b[0]:
                        v, f = _schur_ef_1d(xb)
                        return (v, f), (False, False)
                    if has_ad_tracer(xb):
                        return jax.vmap(evs["eval_1d_ef"])(xb), (True, True)
                    if isinstance(axis_size, int):
                        if self.platform == "cpu" and axis_size < 4:
                            return jax.vmap(evs["eval_1d_ef"])(xb), (True, True)
                        tile = self._choose_schur_batch_tile(schur, axis_size, out_dt)
                        if tile > 0:
                            return (
                                _tile_batch_scan(evs["eval_batch_ef"], xb, tile),
                                (True, True),
                            )
                    return evs["eval_batch_ef"](xb), (True, True)

                return _schur_ef_1d(xyz)

        if (
            xyz.ndim <= 3
            and not is_export_or_symbolic_tracing(xyz)
            and not has_ad_tracer(xyz, coeffs)
            and self._gpu_1wave_E_u8 is None
            and self._is_cpu_low_sym_1wave()
        ):
            E, seg = self._get_1wave_E_and_seg(xyz.dtype)
            c_flat = (
                coeffs.astype(xyz.dtype)
                if self.basis_info.num_flat_mono == self.raw_num_poly
                else coeffs.astype(xyz.dtype)[seg]
            )
            return self._energy_and_forces_from_u(
                xyz,
                lambda uv: jnp.dot(
                    jnp.exp(_mm_hi(E, uv)),
                    c_flat,
                    precision=jax.lax.Precision.HIGHEST,
                ),
            )
        if is_export_or_symbolic_tracing(xyz) or has_ad_tracer(xyz, coeffs):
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
            tile = (
                self._choose_batch_tile(axis_size, xb.dtype, is_ef=True)
                if isinstance(axis_size, int)
                else 0
            )
            if tile > 0:
                v_b, f_b = _tile_batch_scan(jax.vmap(fn_ring), xb, tile)
            else:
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

    def _scatter_pair_forces(self, xyz: jax.Array, pair_f: jax.Array) -> jax.Array:
        if self.S_inc is not None:
            s_inc = (
                self.S_inc.astype(xyz.dtype)
                if self.S_inc.dtype != xyz.dtype
                else self.S_inc
            )
            return _mm_hi(s_inc, pair_f)
        g_xyz = jnp.zeros_like(xyz)
        g_xyz = g_xyz.at[self.idx_i].add(pair_f)
        g_xyz = g_xyz.at[self.idx_j].add(-pair_f)
        return g_xyz

    def energy_and_forces(
        self, xyz: jax.Array, energy_from_y_fn: Callable[[jax.Array], jax.Array]
    ) -> Tuple[jax.Array, jax.Array]:
        diff, _, _, _, y, dy_dr_over_r = self._pair_geom_y(xyz)
        V, g_y = jax.value_and_grad(energy_from_y_fn)(y)
        pair_w = g_y * dy_dr_over_r
        g_xyz = self._scatter_pair_forces(xyz, pair_w[:, None] * diff)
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
        g_xyz = self._scatter_pair_forces(xyz, (g_u * du_dr_over_r)[:, None] * diff)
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
        self._ensure_gpu_1wave_hessian_buffers(xyz.dtype)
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
