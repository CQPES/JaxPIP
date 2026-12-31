import gzip
import itertools
import json
import math
from typing import List, Tuple

import numpy as np

from jaxpip.types import BasisInfo, InvariantBasis


def load_basis(
    basis_file: str,
) -> InvariantBasis:
    if basis_file.endswith(".json.gz"):
        with gzip.open(basis_file, "rt") as f:
            basis_set = json.load(f)
    else:
        with open(basis_file, "r") as f:
            basis_set = json.load(f)

    return basis_set


def get_basis_info(
    basis_set: InvariantBasis,
) -> BasisInfo:
    if (
        isinstance(basis_set, (str, bytes))
        or not hasattr(basis_set, "__len__")
        or len(basis_set) < 1
    ):
        raise ValueError("basis_set must be a non-empty list of non-empty orbits")

    num_poly = len(basis_set)
    for i, orb in enumerate(basis_set):
        if isinstance(orb, (str, bytes)) or not hasattr(orb, "__len__") or len(orb) < 1:
            raise ValueError(f"basis_set[{i}] must be a non-empty list of monomials")

    rows = list(itertools.chain.from_iterable(basis_set))
    row_types = set(map(type, rows))
    if row_types <= {list, tuple}:
        elem_types = set(map(type, itertools.chain.from_iterable(rows)))
        if bool in elem_types or any(issubclass(t, np.bool_) for t in elem_types):
            raise ValueError("Monomial exponents must be integers in [0, 255], not bool")
    else:
        for row in rows:
            if isinstance(row, np.ndarray):
                if row.dtype == np.bool_:
                    raise ValueError(
                        "Monomial exponents must be integers in [0, 255], not bool"
                    )
            elif isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
                raise ValueError(
                    "Each monomial in basis_set must be a sequence of integers"
                )
            else:
                elem_types = set(map(type, row))
                if bool in elem_types or any(
                    issubclass(t, np.bool_) for t in elem_types
                ):
                    raise ValueError(
                        "Monomial exponents must be integers in [0, 255], not bool"
                    )

    try:
        arr = np.asarray(rows)
    except ValueError as exc:
        raise ValueError(
            "All monomials in basis_set must have identical length"
        ) from exc

    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"Monomial exponents must form a 2-D integer array, got shape={arr.shape}, dtype={arr.dtype}"
        )
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
        raise ValueError(
            f"Monomial exponents must lie in [0, 255], got [{int(arr.min())}, {int(arr.max())}]"
        )

    num_dist = int(arr.shape[1])
    root = math.isqrt(1 + 8 * num_dist)
    if num_dist < 1 or root * root != 1 + 8 * num_dist:
        raise ValueError(
            f"Each monomial must have D = N * (N - 1) / 2 entries, got D = {num_dist}"
        )
    num_atoms = (1 + root) // 2
    max_degree = int(arr.sum(axis=1, dtype=np.int32).max())

    return BasisInfo(
        num_atoms=num_atoms,
        num_flat_mono=int(arr.shape[0]),
        num_poly=num_poly,
        max_degree=max_degree,
    )


def flatten_basis(
    basis_set: InvariantBasis,
) -> Tuple[List[int], List[int]]:
    exponents = [m for b in basis_set for m in b]
    segments = [i for i, b in enumerate(basis_set) for _ in b]

    return exponents, segments


from jaxpip.basis import nrpip, scpip  # noqa: E402
from jaxpip.basis.nrpip import (  # noqa: E402
    NRPIP_PREFERENCES,
    NRPIPPlan,
    build_nrpip,
    build_nrpip_reps,
    molien_hilbert_series,
    plan_nrpip,
)
from jaxpip.basis.reps import compress_basis_to_reps, compress_flat_to_reps  # noqa: E402
from jaxpip.basis.scpip import (  # noqa: E402
    BuildPlan,
    GlobalSCPIPBasis,
    OrbitRepBasis,
    build_global_sc_pip,
    build_orbit_reps,
    load_reps_npz,
    plan_global_sc_pip,
    save_reps_npz,
)

__all__ = [
    "BuildPlan",
    "GlobalSCPIPBasis",
    "NRPIP_PREFERENCES",
    "NRPIPPlan",
    "OrbitRepBasis",
    "build_global_sc_pip",
    "build_nrpip",
    "build_nrpip_reps",
    "build_orbit_reps",
    "compress_basis_to_reps",
    "compress_flat_to_reps",
    "flatten_basis",
    "get_basis_info",
    "load_basis",
    "load_reps_npz",
    "molien_hilbert_series",
    "nrpip",
    "plan_global_sc_pip",
    "plan_nrpip",
    "save_reps_npz",
    "scpip",
]
