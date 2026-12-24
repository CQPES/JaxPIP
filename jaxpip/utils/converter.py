from __future__ import annotations

import gzip
import json
import math

import numpy as np

from jaxpip.types import BasisInfo, InvariantBasis


def _parse_bas(bas_file: str) -> InvariantBasis:
    basis_set: InvariantBasis = []
    orbit_id = -1

    with open(bas_file, "r") as f:
        for line in f:
            line = line.strip()

            if not line or ":" not in line:
                continue

            label_part, basis_part = line.split(":")

            # first number is the polynomial (orbit) id, ascending per orbit
            current_id = int(label_part.split()[0])
            exponents = [int(b) for b in basis_part.split()]

            if current_id != orbit_id:
                basis_set.append([exponents])
                orbit_id = current_id
            else:
                basis_set[-1].append(exponents)

    return basis_set


def bas2json(
    bas_file: str,
    json_file: str,
    gz: bool,
) -> InvariantBasis:
    if gz and not json_file.endswith(".gz"):
        json_file += ".gz"

    basis_set = _parse_bas(bas_file)

    if json_file.endswith(".json.gz"):
        with gzip.open(json_file, "wt") as f:
            json.dump(basis_set, f)
    else:
        with open(json_file, "w") as f:
            json.dump(basis_set, f)

    return basis_set


def _load_flat_npz(npz_file: str) -> tuple[np.ndarray, np.ndarray]:
    from jaxpip.descriptor._validation import _validate_flat_basis

    with np.load(npz_file, allow_pickle=False) as z:
        keys = z.files
        if (
            ("format" in keys and str(z["format"]) in ("scpip_reps_v1", "centered_scpip_reps_v1"))
            or ("rep_offsets" in keys and "rep_edges" in keys)
        ):
            fmt = str(z["format"]) if "format" in keys else "scpip_reps_v1"
            raise ValueError(
                f"{npz_file!r} is a zero-materialization {fmt} archive "
                "and cannot be converted as a flat (B, s) basis. Load it directly "
                "with PolynomialDescriptor.from_file(...) or inspect it with 'jaxpip show'."
            )
        b_key = "B" if "B" in keys else "basis_matrix"
        s_key = "s" if "s" in keys else "poly_seg_ids"
        if b_key not in keys or s_key not in keys:
            raise KeyError(
                "expected keys ('B', 's') or "
                f"('basis_matrix', 'poly_seg_ids'), got {keys}"
            )
        return _validate_flat_basis(z[b_key], z[s_key])


def convert_basis(
    input_file: str,
    output_file: str,
) -> BasisInfo:
    """Convert a JaxPIP basis file between ``.BAS``, ``.json``, ``.json.gz``, and ``.npz``."""
    from jaxpip.basis import flatten_basis, load_basis
    from jaxpip.descriptor._validation import _validate_flat_basis

    in_lower = input_file.lower()
    out_lower = output_file.lower()

    if out_lower.endswith(".npz"):
        out_fmt = "npz"
    elif out_lower.endswith(".json.gz"):
        out_fmt = "json.gz"
    elif out_lower.endswith(".json"):
        out_fmt = "json"
    else:
        raise ValueError(
            f"Unsupported output basis format: {output_file!r} "
            "(expected .json, .json.gz, or .npz)"
        )

    flat_pair: tuple[np.ndarray, np.ndarray] | None = None
    basis_set: InvariantBasis | None = None

    if in_lower.endswith(".npz"):
        flat_pair = _load_flat_npz(input_file)
    elif in_lower.endswith(".json.gz") or in_lower.endswith(".json"):
        basis_set = load_basis(input_file)
    elif in_lower.endswith(".bas"):
        basis_set = _parse_bas(input_file)
    else:
        raise ValueError(
            f"Unsupported input basis format: {input_file!r} "
            "(expected .BAS, .json, .json.gz, or .npz)"
        )

    if out_fmt == "npz":
        if flat_pair is None:
            assert basis_set is not None
            exponents, segments = flatten_basis(basis_set)
            B, s = _validate_flat_basis(exponents, segments)
        else:
            B, s = flat_pair
        np.savez_compressed(output_file, B=B, s=s)
        num_dist = int(B.shape[1])
        return BasisInfo(
            num_atoms=(1 + math.isqrt(1 + 8 * num_dist)) // 2,
            num_flat_mono=int(B.shape[0]),
            num_poly=int(s.max()) + 1,
            max_degree=int(B.sum(axis=1, dtype=np.int32).max()),
        )

    if basis_set is None:
        assert flat_pair is not None
        B, s = flat_pair
        num_poly = int(s.max()) + 1
        basis_set = [[] for _ in range(num_poly)]
        for row, seg in zip(B.tolist(), s.tolist()):
            basis_set[seg].append(row)
        num_dist = int(B.shape[1])
        basis_info = BasisInfo(
            num_atoms=(1 + math.isqrt(1 + 8 * num_dist)) // 2,
            num_flat_mono=int(B.shape[0]),
            num_poly=num_poly,
            max_degree=int(B.sum(axis=1, dtype=np.int32).max()),
        )
    else:
        num_dist = len(basis_set[0][0])
        basis_info = BasisInfo(
            num_atoms=(1 + math.isqrt(1 + 8 * num_dist)) // 2,
            num_flat_mono=sum(len(orb) for orb in basis_set),
            num_poly=len(basis_set),
            max_degree=max(sum(m) for orb in basis_set for m in orb),
        )

    if out_fmt == "json.gz":
        with gzip.open(output_file, "wt") as f:
            json.dump(basis_set, f)
    else:
        with open(output_file, "w") as f:
            json.dump(basis_set, f)

    return basis_info
