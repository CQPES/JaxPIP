"""Basis serialization: InvariantBasis JSON delivery + .npz fast cache.

* ``InvariantBasis`` JSON (optionally gzip) is the OFFICIAL delivery format
  consumed unchanged by the whole JaxPIP ecosystem
  (``PolynomialDescriptor.from_file``, ``jaxpip show``, checkpoints, ONNX
  export, ASE, C API).  The degree-0 constant orbit is always element 0
  (``basis[0] == [[0, ..., 0]]``), matching MSA / JaxPIP convention.
* ``.npz`` stores the raw ``(B, s)`` uint8/int32 arrays plus metadata for
  large systems.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import tempfile
from typing import Iterator, List

import numpy as np

from .builder import GlobalSCPIPBasis, OrbitRepBasis
from .centered import CenteredOrbitRepBasis

__all__ = [
    "to_invariant_basis",
    "save_basis_json",
    "save_basis_npz",
    "load_basis_npz",
    "save_reps_npz",
    "load_reps_npz",
    "save_centered_reps_npz",
    "load_centered_reps_npz",
]

# Rows formatted per NumPy batch: (5 * N_d + 4) bytes per row before compaction,
# i.e. ~1.4 MB for N_d = 276.
_ROW_CHUNK = 16384


def _validate_basis(basis: GlobalSCPIPBasis) -> None:
    """Check the flat-basis invariants before any output file is created.

    Raises ``ValueError`` if ``B`` is not 2D uint8 of shape ``(N_mu, N_d)``,
    ``s`` is not 1D of length ``N_mu``, or ``poly_n_monomials`` does not have
    length ``N_p`` with non-negative entries summing to ``N_mu``.
    """
    B = basis.B
    s = basis.s
    if B.ndim != 2 or B.dtype != np.uint8:
        raise ValueError(
            f"B must be a 2D uint8 array, got shape={B.shape}, dtype={B.dtype}"
        )
    if B.shape != (basis.N_mu, basis.N_d):
        raise ValueError(
            f"B shape {B.shape} != (N_mu={basis.N_mu}, N_d={basis.N_d})"
        )
    if s.ndim != 1 or s.shape[0] != B.shape[0]:
        raise ValueError(
            f"s must be 1D of length N_mu={B.shape[0]}, got shape={s.shape}"
        )
    counts = np.asarray(basis.poly_n_monomials)
    if counts.ndim != 1 or counts.shape[0] != basis.N_p:
        raise ValueError(
            f"poly_n_monomials must have length N_p={basis.N_p}, "
            f"got shape={counts.shape}"
        )
    if np.any(counts < 0) or int(counts.astype(np.int64).sum()) != basis.N_mu:
        raise ValueError(
            "poly_n_monomials must be non-negative and sum to N_mu"
        )


@contextlib.contextmanager
def _atomic_target(path: str) -> Iterator[str]:
    """Yield a sibling temp path, atomically replacing ``path`` on success.

    The caller writes the payload to the yielded temp path.  On any failure
    the temp file is removed, so a failed write never leaves a truncated or
    corrupt destination (or a stray temp file) behind.
    """
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(
        dir=directory, prefix=f".{os.path.basename(path)}.", suffix=".tmp"
    )
    os.close(fd)
    try:
        yield tmp_path
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def to_invariant_basis(basis: GlobalSCPIPBasis) -> List[List[List[int]]]:
    """Reshape the flat basis into JaxPIP's nested ``InvariantBasis``.

    ``basis[0] == [[0, ..., 0]]`` (constant).  O(N_mu): rows of polynomial p
    are the contiguous slice of ``B`` with ``s == p`` (s is non-decreasing
    by construction), so the reshape walks ``poly_n_monomials`` offsets.
    """
    out: List[List[List[int]]] = []
    start = 0
    for pid in range(basis.N_p):
        n = int(basis.poly_n_monomials[pid])
        rows = basis.B[start : start + n]
        out.append([row.tolist() for row in rows])
        start += n
    if start != basis.N_mu:
        raise RuntimeError(
            f"inconsistent poly_n_monomials: covered {start} of {basis.N_mu} rows"
        )
    return out


def _format_rows(rows: np.ndarray) -> bytes:
    """Format uint8 exponent rows as JSON, joined by ``", "``.

    Returns ``b'[a, b, ...], [c, d, ...]'``, byte-identical to
    ``", ".join(json.dumps(r.tolist()) for r in rows)``.  Every row is laid
    out in a fixed-width buffer: a ``", "`` slot (empty for the first row),
    ``[``, then one 5-column group per exponent (``", "`` + three digit
    slots), then ``]``.  Leading zero digits are written as NUL and compacted
    away, so no Python-level integer formatting is needed.
    """
    n, d = rows.shape
    buf = np.zeros((n, 5 * d + 4), dtype=np.uint8)
    buf[:, 2] = ord("[")
    buf[:, 5 * d + 3] = ord("]")
    g = 5 * np.arange(d) + 3  # digits of exponent j start at column 3 + 5j
    buf[:, g] = np.where(rows >= 100, 48 + rows // 100, 0).astype(np.uint8)
    buf[:, g + 1] = np.where(rows >= 10, 48 + (rows // 10) % 10, 0).astype(np.uint8)
    buf[:, g + 2] = (48 + rows % 10).astype(np.uint8)
    buf[:, g[1:] - 2] = ord(",")  # ", " before exponent j >= 1
    buf[:, g[1:] - 1] = ord(" ")
    buf[1:, 0] = ord(",")  # ", " before every row but the first
    buf[1:, 1] = ord(" ")
    flat = buf.reshape(-1)
    return flat[flat != 0].tobytes()


def _iter_json_chunks(
    basis: GlobalSCPIPBasis, chunk_rows: int = _ROW_CHUNK
) -> Iterator[bytes]:
    """Yield the ``InvariantBasis`` JSON text of ``basis`` as ``bytes``.

    Concatenated, the chunks are exactly ``json.dumps(to_invariant_basis(basis))``
    (default separators, no indentation).  Rows are formatted by NumPy in
    batches, so the nested ``list[list[list[int]]]`` is never built.
    """
    n_d = basis.N_d
    if n_d < 1:
        raise ValueError(f"basis has N_d = {n_d}; nothing to serialize")

    counts = np.asarray(basis.poly_n_monomials, dtype=np.int64)
    if int(counts.sum()) != basis.N_mu:
        raise RuntimeError(
            f"inconsistent poly_n_monomials: covered {int(counts.sum())} "
            f"of {basis.N_mu} rows"
        )
    # Polynomial p owns rows [start, start + counts[p]); s is non-decreasing
    # by construction, so those rows are contiguous in B.
    B = np.ascontiguousarray(basis.B)

    yield b"["
    start = 0
    for pid in range(basis.N_p):
        if pid:
            yield b", "
        yield b"["
        stop = start + int(counts[pid])
        for a in range(start, stop, chunk_rows):
            if a > start:
                yield b", "
            yield _format_rows(B[a : min(a + chunk_rows, stop)])
        yield b"]"
        start = stop
    yield b"]"


def save_basis_json(
    path: str, basis: GlobalSCPIPBasis, gz: bool = True, compresslevel: int = 9
) -> str:
    """Write the basis as JaxPIP ``InvariantBasis`` JSON (gzip recommended).

    Streaming: the text is written polynomial by polynomial straight into the
    (optionally gzipped) file, so the nested Python list is never built and
    peak memory stays at one row batch.  The basis is validated and the file
    is committed atomically (sibling temp + ``os.replace``), so a failed write
    never leaves a truncated/corrupt destination.  Returns the absolute path
    actually written (``.gz`` is appended when ``gz=True`` and missing).
    """
    _validate_basis(basis)
    path = os.path.abspath(path)
    if gz and not path.endswith(".gz"):
        path += ".gz"
    with _atomic_target(path) as tmp_path:
        ctx = (
            gzip.open(tmp_path, "wb", compresslevel=int(compresslevel))
            if gz
            else open(tmp_path, "wb")
        )
        with ctx as f:
            for chunk in _iter_json_chunks(basis):
                f.write(chunk)
    return path


def save_basis_npz(path: str, basis: GlobalSCPIPBasis) -> str:
    """Save the flat basis + metadata to a compressed ``.npz`` cache (atomic)."""
    _validate_basis(basis)
    path = os.path.abspath(path)
    if not path.endswith(".npz"):
        path += ".npz"
    meta = json.dumps(
        {
            "N": basis.N,
            "N_d": basis.N_d,
            "N_p": basis.N_p,
            "N_mu": basis.N_mu,
            "stoichiometry": list(basis.stoichiometry),
            "species": list(basis.species) if basis.species else None,
            "rule": basis.rule,
            "d_max_by_k": {str(k): v for k, v in basis.d_max_by_k.items()},
        }
    )
    with _atomic_target(path) as tmp_path:
        # Pass an open binary handle so np.savez_compressed never appends .npz
        # to the temp name.
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                B=basis.B,
                s=basis.s,
                poly_degree=basis.poly_degree,
                poly_body_order=basis.poly_body_order,
                poly_n_monomials=basis.poly_n_monomials,
                meta=np.array(meta),
            )
    return path


def load_basis_npz(path: str) -> GlobalSCPIPBasis:
    """Load a basis previously written by :func:`save_basis_npz`.

    Validates that ``B`` is 2D uint8 of shape ``(N_mu, N_d)``, ``s`` is 1D
    int32 of length ``N_mu``, and ``poly_n_monomials`` has length ``N_p`` and
    sums to ``N_mu``; violations raise ``ValueError``.
    """
    path = os.path.abspath(path)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        B = z["B"]
        s = z["s"]
        pnm = z["poly_n_monomials"]
        n_mu, n_p, n_d = meta["N_mu"], meta["N_p"], meta["N_d"]
        if B.ndim != 2 or B.dtype != np.uint8 or B.shape != (n_mu, n_d):
            raise ValueError(
                f"cached B must be 2D uint8 of shape ({n_mu}, {n_d}), "
                f"got shape={B.shape}, dtype={B.dtype}"
            )
        if s.ndim != 1 or s.dtype != np.int32 or s.shape[0] != n_mu:
            raise ValueError(
                f"cached s must be 1D int32 of length {n_mu}, "
                f"got shape={s.shape}, dtype={s.dtype}"
            )
        if (
            pnm.ndim != 1
            or pnm.shape[0] != n_p
            or int(pnm.astype(np.int64).sum()) != n_mu
        ):
            raise ValueError(
                f"cached poly_n_monomials must have length {n_p} and sum to {n_mu}"
            )
        species = meta["species"]
        return GlobalSCPIPBasis(
            B=B,
            s=s,
            N=meta["N"],
            N_d=n_d,
            N_p=n_p,
            N_mu=n_mu,
            stoichiometry=tuple(meta["stoichiometry"]),
            species=tuple(species) if species else None,
            rule=meta["rule"],
            d_max_by_k={int(k): v for k, v in meta["d_max_by_k"].items()},
            poly_degree=z["poly_degree"],
            poly_body_order=z["poly_body_order"],
            poly_n_monomials=pnm,
        )


def _validate_reps(reps: OrbitRepBasis) -> None:
    n_orb = int(reps.orbit_lens.shape[0])
    if reps.rep_offsets.ndim != 1 or reps.rep_offsets.shape[0] != n_orb + 1:
        raise ValueError(
            f"rep_offsets must have shape ({n_orb + 1},), got {reps.rep_offsets.shape}"
        )
    nnz = int(reps.rep_offsets[-1])
    if reps.rep_edges.ndim != 1 or reps.rep_edges.shape[0] != nnz:
        raise ValueError(f"rep_edges length {reps.rep_edges.shape} != {nnz}")
    if reps.rep_exps.ndim != 1 or reps.rep_exps.shape[0] != nnz or reps.rep_exps.dtype != np.uint8:
        raise ValueError(
            f"rep_exps must be 1D uint8 of length {nnz}, got shape={reps.rep_exps.shape}, dtype={reps.rep_exps.dtype}"
        )
    if reps.poly_of_orbit.shape != (n_orb,) or reps.coeff_of_orbit.shape != (n_orb,):
        raise ValueError("poly_of_orbit and coeff_of_orbit must have length n_orbits")


def save_reps_npz(path: str, reps: OrbitRepBasis) -> str:
    """Save compact CSR orbit representatives to a compressed ``.npz`` (atomic)."""
    _validate_reps(reps)
    path = os.path.abspath(path)
    if not path.endswith(".npz"):
        path += ".npz"
    meta = json.dumps(
        {
            "format": "scpip_reps_v1",
            "N": reps.N,
            "N_d": reps.N_d,
            "N_p": reps.N_p,
            "N_mu": reps.N_mu,
            "stoichiometry": list(reps.stoichiometry),
            "species": list(reps.species) if reps.species else None,
            "rule": reps.rule,
            "d_max_by_k": {str(k): v for k, v in reps.d_max_by_k.items()},
            "canon_keys": [
                [int(ck[0]), int(ck[1]), list(ck[2]), list(ck[3])]
                for ck in reps.canon_keys
            ],
        }
    )
    with _atomic_target(path) as tmp_path:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                format=np.array("scpip_reps_v1"),
                counts=np.asarray(reps.stoichiometry, dtype=np.int32),
                rep_offsets=np.asarray(reps.rep_offsets, dtype=np.int32),
                rep_edges=np.asarray(reps.rep_edges, dtype=np.int32),
                rep_exps=np.asarray(reps.rep_exps, dtype=np.uint8),
                orbit_lens=np.asarray(reps.orbit_lens, dtype=np.int64),
                poly_of_orbit=np.asarray(reps.poly_of_orbit, dtype=np.int32),
                coeff_of_orbit=np.asarray(reps.coeff_of_orbit, dtype=np.float64),
                poly_degree=np.asarray(reps.poly_degree, dtype=np.uint8),
                poly_body_order=np.asarray(reps.poly_body_order, dtype=np.uint8),
                meta=np.array(meta),
            )
    return path


def load_reps_npz(path: str) -> OrbitRepBasis:
    """Load an :class:`OrbitRepBasis` previously written by :func:`save_reps_npz`."""
    path = os.path.abspath(path)
    with np.load(path, allow_pickle=False) as z:
        fmt = str(z["format"]) if "format" in z.files else ""
        if fmt != "scpip_reps_v1":
            raise ValueError(f"unsupported reps format {fmt!r}; expected 'scpip_reps_v1'")
        meta = json.loads(str(z["meta"]))
        species = meta.get("species")
        raw_ck = meta.get("canon_keys") or []
        canon_keys = tuple(
            (int(ck[0]), int(ck[1]), tuple(ck[2]), tuple(ck[3])) for ck in raw_ck
        )
        reps = OrbitRepBasis(
            N=int(meta["N"]),
            N_d=int(meta["N_d"]),
            N_p=int(meta["N_p"]),
            N_mu=int(meta["N_mu"]),
            stoichiometry=tuple(int(c) for c in z["counts"].tolist()),
            species=tuple(species) if species else None,
            rule=str(meta["rule"]),
            d_max_by_k={int(k): int(v) for k, v in meta.get("d_max_by_k", {}).items()},
            rep_offsets=z["rep_offsets"].astype(np.int32, copy=False),
            rep_edges=z["rep_edges"].astype(np.int32, copy=False),
            rep_exps=z["rep_exps"].astype(np.uint8, copy=False),
            orbit_lens=z["orbit_lens"].astype(np.int64, copy=False),
            poly_of_orbit=z["poly_of_orbit"].astype(np.int32, copy=False),
            coeff_of_orbit=z["coeff_of_orbit"].astype(np.float64, copy=False),
            poly_degree=z["poly_degree"].astype(np.uint8, copy=False),
            poly_body_order=z["poly_body_order"].astype(np.uint8, copy=False),
            canon_keys=canon_keys,
        )
        _validate_reps(reps)
        return reps


def _validate_centered_reps(reps: CenteredOrbitRepBasis) -> None:
    n_orb = int(reps.orbit_sizes.shape[0])
    if reps.rep_offsets.ndim != 1 or reps.rep_offsets.shape[0] != n_orb + 1:
        raise ValueError(
            f"rep_offsets must have shape ({n_orb + 1},), got {reps.rep_offsets.shape}"
        )
    nnz = int(reps.rep_offsets[-1])
    if reps.rep_edges.ndim != 1 or reps.rep_edges.shape[0] != nnz:
        raise ValueError(f"rep_edges length {reps.rep_edges.shape} != {nnz}")
    if reps.rep_exps.ndim != 1 or reps.rep_exps.shape[0] != nnz or reps.rep_exps.dtype != np.uint8:
        raise ValueError(
            f"rep_exps must be 1D uint8 of length {nnz}, got shape={reps.rep_exps.shape}, dtype={reps.rep_exps.dtype}"
        )


def save_centered_reps_npz(path: str, reps: CenteredOrbitRepBasis) -> str:
    """Save compact centered CSR orbit representatives to ``.npz`` (atomic)."""
    _validate_centered_reps(reps)
    path = os.path.abspath(path)
    if not path.endswith(".npz"):
        path += ".npz"
    meta = json.dumps(
        {
            "format": "centered_scpip_reps_v1",
            "n_cluster": reps.n_cluster,
            "n_pairs": reps.n_pairs,
            "N_p": reps.N_p,
            "N_mu": reps.N_mu,
            "eff_degree": reps.eff_degree,
            "cluster_counts": list(reps.cluster_counts),
            "rule": reps.rule,
            "max_chords": reps.max_chords,
            "d_max_by_k": {str(k): v for k, v in reps.d_max_by_k.items()},
        }
    )
    with _atomic_target(path) as tmp_path:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                format=np.array("centered_scpip_reps_v1"),
                cluster_counts=np.asarray(reps.cluster_counts, dtype=np.int32),
                rep_offsets=np.asarray(reps.rep_offsets, dtype=np.int32),
                rep_edges=np.asarray(reps.rep_edges, dtype=np.int32),
                rep_exps=np.asarray(reps.rep_exps, dtype=np.uint8),
                orbit_sizes=np.asarray(reps.orbit_sizes, dtype=np.int64),
                poly_degree=np.asarray(reps.poly_degree, dtype=np.uint8),
                poly_body_order=np.asarray(reps.poly_body_order, dtype=np.uint8),
                meta=np.array(meta),
            )
    return path


def load_centered_reps_npz(path: str) -> CenteredOrbitRepBasis:
    """Load a :class:`CenteredOrbitRepBasis` written by :func:`save_centered_reps_npz`."""
    path = os.path.abspath(path)
    with np.load(path, allow_pickle=False) as z:
        fmt = str(z["format"]) if "format" in z.files else ""
        if fmt != "centered_scpip_reps_v1":
            raise ValueError(
                f"unsupported centered reps format {fmt!r}; expected 'centered_scpip_reps_v1'"
            )
        meta = json.loads(str(z["meta"]))
        reps = CenteredOrbitRepBasis(
            rep_offsets=z["rep_offsets"].astype(np.int32, copy=False),
            rep_edges=z["rep_edges"].astype(np.int32, copy=False),
            rep_exps=z["rep_exps"].astype(np.uint8, copy=False),
            orbit_sizes=z["orbit_sizes"].astype(np.int64, copy=False),
            n_pairs=int(meta["n_pairs"]),
            n_cluster=int(meta["n_cluster"]),
            N_p=int(meta["N_p"]),
            N_mu=int(meta["N_mu"]),
            eff_degree=int(meta["eff_degree"]),
            cluster_counts=tuple(int(c) for c in z["cluster_counts"].tolist()),
            rule=str(meta["rule"]),
            max_chords=meta.get("max_chords"),
            d_max_by_k={int(k): int(v) for k, v in meta.get("d_max_by_k", {}).items()},
            poly_degree=z["poly_degree"].astype(np.uint8, copy=False),
            poly_body_order=z["poly_body_order"].astype(np.uint8, copy=False),
        )
        _validate_centered_reps(reps)
        return reps
