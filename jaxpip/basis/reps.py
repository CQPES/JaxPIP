"""Zero-materialization CSR orbit-representative compression for PIP / SC-PIP / FI bases."""

from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from jaxpip.basis import load_basis
from jaxpip.types import BasisInfo


def _infer_contiguous_counts(
    B: np.ndarray,
    orbit_len: np.ndarray,
    tri: np.ndarray,
) -> Tuple[int, ...]:
    """Infer contiguous element block counts from a flat basis."""
    from jaxpip.descriptor._star_chord_symbolic import _infer_atom_blocks

    block_of, block_sizes = _infer_atom_blocks(B, orbit_len, tri)
    expected = np.repeat(np.arange(block_sizes.size, dtype=np.int32), block_sizes)
    if not np.array_equal(block_of, expected):
        raise ValueError(
            "Inferred atom symmetry blocks are not contiguous "
            f"(block_of={block_of.tolist()}). Reorder atoms into contiguous "
            "same-element blocks or pass counts explicitly."
        )
    return tuple(int(c) for c in block_sizes.tolist())


def compress_flat_to_reps(
    basis_matrix: np.ndarray,
    poly_seg_ids: np.ndarray,
    *,
    counts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Decompose a flat ``(B, s)`` basis into exact CSR G-orbit representatives.

    Handles single-orbit PIP / SC-PIP bases as well as multi-orbit linear
    combinations (e.g. Fundamental Invariant bases where one polynomial sums
    several G-orbits, possibly with integer multiplicities).  Every polynomial
    is verified row-for-row against exact orbit expansion.

    Returns a dictionary ready to be serialized as ``scpip_reps_v1`` ``.npz``
    or passed directly to :meth:`PolynomialDescriptor.from_reps`.
    """
    from jaxpip.descriptor._star_chord import _pair_layout, expand_orbit_from_rep
    from jaxpip.descriptor._validation import _validate_flat_basis

    B, seg = _validate_flat_basis(basis_matrix, poly_seg_ids)
    n_poly = int(seg.max()) + 1 if seg.size else 0
    orbit_len = (
        np.bincount(seg, minlength=n_poly).astype(np.int32)
        if seg.size
        else np.zeros(0, dtype=np.int32)
    )
    num_dist = int(B.shape[1])
    num_atoms = (1 + math.isqrt(1 + 8 * num_dist)) // 2
    tri, _ = _pair_layout(num_atoms)
    iu, ju = np.triu_indices(num_atoms, k=1)

    if counts is None:
        counts_t = _infer_contiguous_counts(B, orbit_len, tri)
    else:
        counts_t = tuple(int(c) for c in counts)
        if not counts_t or any(c <= 0 for c in counts_t) or sum(counts_t) != num_atoms:
            raise ValueError(
                f"counts must be positive integers summing to {num_atoms}, got {counts_t}"
            )

    offsets = np.zeros(n_poly + 1, dtype=np.int64)
    np.cumsum(orbit_len, out=offsets[1:])

    void_dt = np.dtype((np.void, num_dist)) if num_dist > 0 else None

    rep_offsets = [0]
    rep_edges_parts: list[np.ndarray] = []
    rep_exps_parts: list[np.ndarray] = []
    rep_orb_lens: list[int] = []
    poly_of_orbit: list[int] = []
    coeff_of_orbit: list[float] = []
    poly_degrees = np.empty(n_poly, dtype=np.uint8)

    for p in range(n_poly):
        s0, s1 = int(offsets[p]), int(offsets[p + 1])
        rows = B[s0:s1]
        m_p = s1 - s0
        p_deg = int(rows.sum(axis=1, dtype=np.int32).max()) if m_p else 0
        poly_degrees[p] = p_deg

        if m_p == 0:
            continue
        if p_deg == 0:
            rep_offsets.append(rep_offsets[-1])
            rep_orb_lens.append(1)
            poly_of_orbit.append(p)
            coeff_of_orbit.append(float(m_p))
            continue

        # Build exact sorted multiset of unique rows for polynomial p
        rows_c = np.ascontiguousarray(rows, dtype=np.uint8)
        rows_v = rows_c.view(void_dt).ravel()
        uniq_v, uniq_idx, counts_v = np.unique(
            rows_v, return_index=True, return_counts=True
        )
        uniq_rows = rows_c[uniq_idx]
        rem_cnt = counts_v.astype(np.int64, copy=True)
        n_uniq = int(uniq_v.size)

        # Peel off exact G-orbits until all rows of polynomial p are accounted for
        cursor = 0
        while True:
            while cursor < n_uniq and rem_cnt[cursor] == 0:
                cursor += 1
            if cursor >= n_uniq:
                break

            mult = int(rem_cnt[cursor])
            r0 = uniq_rows[cursor]
            nz_e = np.flatnonzero(r0).astype(np.int32)
            nz_x = r0[nz_e].astype(np.uint8)

            orb_rows = expand_orbit_from_rep(nz_e, nz_x, counts_t, iu, ju, tri)
            orb_len = int(orb_rows.shape[0])
            orb_v = np.ascontiguousarray(orb_rows, dtype=np.uint8).view(void_dt).ravel()

            pos = np.searchsorted(uniq_v, orb_v)
            in_bounds = pos < n_uniq
            if not bool(np.all(in_bounds)):
                raise ValueError(
                    f"Polynomial {p} is not invariant under element blocks {counts_t}: "
                    f"generated orbit of size {orb_len} contains rows absent from polynomial {p}."
                )
            if not bool(np.array_equal(uniq_v[pos], orb_v)):
                raise ValueError(
                    f"Polynomial {p} is not invariant under element blocks {counts_t}: "
                    f"missing orbit members in polynomial {p}."
                )
            if not bool(np.all(rem_cnt[pos] == mult)):
                raise ValueError(
                    f"Polynomial {p} has non-uniform multiplicities across a single "
                    f"G-orbit under element blocks {counts_t}."
                )

            rem_cnt[pos] -= mult
            rep_edges_parts.append(nz_e)
            rep_exps_parts.append(nz_x)
            rep_offsets.append(rep_offsets[-1] + int(nz_e.size))
            rep_orb_lens.append(orb_len)
            poly_of_orbit.append(p)
            coeff_of_orbit.append(float(mult))

    rep_edges_arr = (
        np.concatenate(rep_edges_parts).astype(np.int32, copy=False)
        if rep_edges_parts
        else np.zeros(0, dtype=np.int32)
    )
    rep_exps_arr = (
        np.concatenate(rep_exps_parts).astype(np.uint8, copy=False)
        if rep_exps_parts
        else np.zeros(0, dtype=np.uint8)
    )
    rep_offsets_arr = np.asarray(rep_offsets, dtype=np.int32)
    orbit_lens_arr = np.asarray(rep_orb_lens, dtype=np.int64)
    poly_of_orbit_arr = np.asarray(poly_of_orbit, dtype=np.int32)
    coeff_of_orbit_arr = np.asarray(coeff_of_orbit, dtype=np.float64)

    return {
        "format": "scpip_reps_v1",
        "counts": np.asarray(counts_t, dtype=np.int32),
        "rep_offsets": rep_offsets_arr,
        "rep_edges": rep_edges_arr,
        "rep_exps": rep_exps_arr,
        "orbit_lens": orbit_lens_arr,
        "poly_of_orbit": poly_of_orbit_arr,
        "coeff_of_orbit": coeff_of_orbit_arr,
        "poly_degree": poly_degrees,
        "basis_info": BasisInfo(
            num_atoms=num_atoms,
            num_flat_mono=int(B.shape[0]),
            num_poly=n_poly,
            max_degree=int(poly_degrees.max()) if poly_degrees.size else 0,
        ),
    }


def compress_basis_to_reps(
    src_path: str,
    dst_path: str,
    *,
    counts: Optional[Sequence[int]] = None,
) -> BasisInfo:
    """Compress any flat ``.npz`` or ``InvariantBasis`` ``.json``/``.json.gz`` into ``scpip_reps_v1`` ``.npz``.

    Works for SC-PIP, Full PIP (MSA), and multi-orbit Fundamental Invariant (FI)
    bases.  The output ``dst_path`` is written atomically and can be loaded
    directly by :meth:`PolynomialDescriptor.from_file`.
    """
    from jaxpip.descriptor._validation import _validate_flat_basis, _validate_nested_basis

    src_path = os.path.abspath(src_path)
    dst_path = os.path.abspath(dst_path)
    if not dst_path.endswith(".npz"):
        dst_path += ".npz"

    if src_path.endswith(".npz"):
        with np.load(src_path, allow_pickle=False) as z:
            keys = z.files
            b_key = "B" if "B" in keys else "basis_matrix"
            s_key = "s" if "s" in keys else "poly_seg_ids"
            if b_key not in keys or s_key not in keys:
                raise KeyError(
                    f"expected flat basis keys ('B', 's') or ('basis_matrix', 'poly_seg_ids'), got {keys}"
                )
            B, seg = _validate_flat_basis(z[b_key], z[s_key])
    else:
        basis_set = load_basis(src_path)
        B, orb_len = _validate_nested_basis(basis_set)
        seg = np.repeat(np.arange(orb_len.shape[0], dtype=np.int32), orb_len)

    packed = compress_flat_to_reps(B, seg, counts=counts)
    info: BasisInfo = packed["basis_info"]
    meta = json.dumps(
        {
            "format": "scpip_reps_v1",
            "N": info.num_atoms,
            "N_d": info.num_atoms * (info.num_atoms - 1) // 2,
            "N_p": info.num_poly,
            "N_orbits": int(packed["orbit_lens"].shape[0]),
            "N_mu": info.num_flat_mono,
            "stoichiometry": [int(c) for c in packed["counts"].tolist()],
            "source": os.path.basename(src_path),
        }
    )

    parent = os.path.dirname(dst_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".reps_tmp_", suffix=".npz", dir=parent or ".")
    os.close(fd)
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                format=np.array("scpip_reps_v1"),
                counts=packed["counts"],
                rep_offsets=packed["rep_offsets"],
                rep_edges=packed["rep_edges"],
                rep_exps=packed["rep_exps"],
                orbit_lens=packed["orbit_lens"],
                poly_of_orbit=packed["poly_of_orbit"],
                coeff_of_orbit=packed["coeff_of_orbit"],
                poly_degree=packed["poly_degree"],
                meta=np.array(meta),
            )
        os.replace(tmp_path, dst_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    return info
