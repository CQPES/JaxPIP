"""Pallas-Triton GPU kernels and adaptive Star-Chord batching."""

from __future__ import annotations

import math
from typing import Any, Callable

import jax
from jax import custom_batching
from jax import numpy as jnp
import numpy as np

from jaxpip.descriptor._backends import (
    _extract_factors_fast,
    _mm_hi,
    _tile_batch_scan,
    _tile_batch_scan_2,
)

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    _HAS_PALLAS_TRITON = True
except Exception:
    pl = None
    plgpu = None
    _HAS_PALLAS_TRITON = False



def _pallas_triton_supported(platform: str | None = None, *, has_pallas_triton=None) -> bool:
    if has_pallas_triton is None:
        has_pallas_triton = _HAS_PALLAS_TRITON
    """Return whether the active device can run Pallas-Triton (sm_80 or newer).

    ``CompiledBasisPlan`` uses ``jax.devices()[0]`` for ``self.platform``, so the
    capability check deliberately uses device 0 of the requested platform too.
    Missing or malformed capability metadata fails closed.
    """
    if not has_pallas_triton:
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
        self.is_singleton = (max_orb_len == 1 and self.num_monos == self.num_orbits and self.num_orbits > 0)
        fwd_factors = _extract_factors_fast(exps_u8, self.max_deg)

        if self.is_singleton:
            # Pack 128 consecutive singleton orbits per tile: 0% wasted lanes and
            # 100% coalesced (B, P) stores instead of 31/32 padded lanes + strided writes.
            block_m_fwd = 128
            self.block_m_fwd = block_m_fwd
            self.single_tile_per_orbit = True
            n_fwd_tiles = max(1, (self.num_orbits + block_m_fwd - 1) // block_m_fwd)
            self.n_fwd_tiles = n_fwd_tiles
            padded_fwd_len = n_fwd_tiles * block_m_fwd
            tiled_factors = np.zeros((self.max_deg, padded_fwd_len), dtype=np.int32)
            tiled_valid = np.zeros(padded_fwd_len, dtype=np.bool_)
            tiled_factors[:, : self.num_monos] = fwd_factors
            tiled_valid[: self.num_monos] = True
            tile_orb_id = np.arange(n_fwd_tiles, dtype=np.int32)
        else:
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

        # Compact uint8 chunks for zero-atomic cuBLAS GEMM backward.
        # FP32 beats sparse atomics up to D <= 96; FP64 on 1/64-FP64 Ada GPUs beats
        # global FP64 atomic-scatter up to D <= 30 (e.g. A5B2C D=28, FI_A2B6 D=28),
        # while D >= 36 (e.g. A6B2C D=36) stays on B_tile=512 sparse Pallas.
        is_f32 = jnp.dtype(dtype) == jnp.float32
        if (
            self.num_monos > 32768
            and (self.num_dist <= 96 if is_f32 else self.num_dist <= 30)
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

    def _eval_2d_fwd_core(self, y_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        y_pad = jnp.concatenate([jnp.ones((B, 1), dtype=dt), y_2d], axis=1)
        K = self.max_deg
        BM = self.block_m_fwd
        P = self.num_orbits
        single_tile = self.single_tile_per_orbit

        if self.is_singleton:
            if B == 1:
                def fwd_sing_b1_kernel(yp_ref, fac_ref, out_ref):
                    pid_t = pl.program_id(0)
                    p_offs = pid_t * BM + jnp.arange(BM)
                    p_mask = p_offs < P
                    ms = pl.dslice(pid_t * BM, BM)
                    f0 = plgpu.load(fac_ref.at[0, ms])
                    prod = plgpu.load(yp_ref.at[0, f0], mask=p_mask, other=0.0)
                    for c in range(1, K):
                        fc = plgpu.load(fac_ref.at[c, ms])
                        prod = prod * plgpu.load(yp_ref.at[0, fc], mask=p_mask, other=1.0)
                    plgpu.store(out_ref.at[0, p_offs], prod, mask=p_mask)

                return pl.pallas_call(
                    fwd_sing_b1_kernel,
                    out_shape=jax.ShapeDtypeStruct((1, P), dt),
                    grid=(self.n_fwd_tiles,),
                    backend="triton",
                )(y_pad, self.fwd_factors_j)

            BB = 16 if B <= 32 else 32
            grid_b = (B + BB - 1) // BB

            def fwd_sing_2d_kernel(yp_ref, fac_ref, out_ref):
                pid_t = pl.program_id(0)
                pid_b = pl.program_id(1)
                b_offs = pid_b * BB + jnp.arange(BB)
                b_mask = b_offs < B
                p_offs = pid_t * BM + jnp.arange(BM)
                p_mask = p_offs < P
                m2d = b_mask[:, None] & p_mask[None, :]
                ms = pl.dslice(pid_t * BM, BM)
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
                plgpu.store(
                    out_ref.at[b_offs[:, None], p_offs[None, :]], prod, mask=m2d
                )

            return pl.pallas_call(
                fwd_sing_2d_kernel,
                out_shape=jax.ShapeDtypeStruct((B, P), dt),
                grid=(self.n_fwd_tiles, grid_b),
                backend="triton",
            )(y_pad, self.fwd_factors_j)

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

    def eval_2d_fwd(self, y_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        if (
            isinstance(B, int)
            and B > 512
            and B * self.num_orbits * jnp.dtype(y_2d.dtype).itemsize > 128_000_000
        ):
            return _tile_batch_scan(self._eval_2d_fwd_core, y_2d, 512)
        return self._eval_2d_fwd_core(y_2d)

    def _eval_2d_bwd_gemm(self, y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        """Zero-atomic memory-bounded chunked GEMM backward (FP32 D<=96, FP64 D<=30)."""
        B = y_2d.shape[0]
        dt = y_2d.dtype
        # Keep FP64 (B_tile, 32768) = 64 MiB inside 72 MiB L2 on Ada GPUs (vs 128 MiB spill at B=512).
        b_tile = 256 if dt == jnp.float64 else 512
        if isinstance(B, int) and B > b_tile:
            return _tile_batch_scan_2(self._eval_2d_bwd_gemm, y_2d, gp_2d, b_tile)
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

    def _eval_2d_bwd_pallas_core(self, y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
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

    def eval_2d_bwd(self, y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        dt = y_2d.dtype
        use_gemm = (
            self._sg_exp_j is not None
            and isinstance(B, int)
            and (B >= 32 if dt == jnp.float32 else B >= 64)
        )
        if use_gemm:
            return jax.lax.cond(
                jnp.all(y_2d != 0.0),
                lambda args: self._eval_2d_bwd_gemm(args[0], args[1]),
                lambda args: self._eval_2d_bwd_pallas(args[0], args[1]),
                (y_2d, gp_2d),
            )
        return self._eval_2d_bwd_pallas(y_2d, gp_2d)

    def _eval_2d_bwd_pallas(self, y_2d: jax.Array, gp_2d: jax.Array) -> jax.Array:
        B = y_2d.shape[0]
        if isinstance(B, int) and B > 512:
            # Keep (B_tile, P) L2-resident and preserve n_split=16 (4x less atomic contention).
            return _tile_batch_scan_2(self._eval_2d_bwd_pallas_core, y_2d, gp_2d, 512)
        return self._eval_2d_bwd_pallas_core(y_2d, gp_2d)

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


def _build_gpu_adaptive_star_chord(
    sc_fn: Callable[[jax.Array], jax.Array],
    small_eval: Any = None,
    min_sc_batch: int = 8,
    *,
    evaluator_factory=None,
) -> Callable[[jax.Array], jax.Array]:
    if small_eval is None:
        if evaluator_factory is None:
            raise TypeError("small_eval or evaluator_factory is required")
        small_eval = evaluator_factory()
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
