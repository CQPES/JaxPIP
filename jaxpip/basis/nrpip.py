"""Non-Redundant Permutation Invariant Polynomial (NR-PIP) basis generator.

Constructs minimal homogeneous **single-orbit** generator sets of the
permutation-invariant polynomial algebra (primary and independent secondary
invariants prescribed by Molien's series; Jiang & Guo, *J. Chem. Phys.* **139**,
054112 (2013); Li, Jiang & Guo, *J. Chem. Phys.* **139**, 204103 (2013);
Lu & Li, *J. Chem. Phys.* **145**, 014303 (2016), PES-III) in pure Python +
NumPy with **zero** ``jax`` import and **zero** flat ``(B, s)`` materialization
during algebraic reduction.

Mathematical highlights:
  * Built-in conjugacy-class **Molien-Hilbert series** engine computes exact
    per-degree invariant space dimensions directly from ``G = prod_a S_{M_a}``
    acting on the ``N_d = C(N, 2)`` internuclear pairs.
  * By Graded Nakayama's Lemma, minimal homogeneous algebra generators at
    degree ``d`` correspond 1-to-1 to a basis of the quotient space
    ``R_d / (R_+^2)_d``, where ``(R_+^2)_d = sum_{1 <= d1 <= d//2} NR_{d1} * R_{d - d1}``.
    Because single-orbit sums form an orthogonal-support basis of ``R_d`` and
    every disconnected orbit reduces modulo ``Connected_d + (R_+^2)_d``, a
    minimal generating set can **always** be chosen strictly from **connected
    single-orbit PIPs** (every emitted polynomial is a single global ``G``-orbit
    with unit coefficient and zero duplicate rows).
  * **Zero-materialization overlap-binomial orbit multiplication**: pairwise
    orbit products are evaluated symbolically on micro-cluster integer-partition
    templates using the exact ``M_a``-cancelled binomial identity
    ``C(M_a, c1) * C(M_a - c1, c2 - o) / C(M_a, c1 + c2 - o) == C(c1 + c2 - o, c1)``,
    making elimination independent of total atom count ``N`` and free of
    ``int64`` binomial overflow even for thousands of atoms.
  * **Exact dual-prime + Bareiss integer pivot selection**: column elimination
    runs over two independent 31-bit prime fields (with arbitrary-precision
    fraction-free Bareiss fallback), guaranteeing zero floating-point drift and
    bit-identical determinism across all CPU/BLAS platforms.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import itertools
import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from jaxpip.basis.scpip.builder import (
    GlobalSCPIPBasis,
    OrbitRepBasis,
    Spec,
    _INT32_MAX,
    _SCATTER_CHUNK,
    _check_body_order,
    _check_degree,
    _cols_table,
    _local_pair_arrays,
    bounded_compositions,
    normalize_spec,
)
from jaxpip.basis.scpip.filters import (
    edge_atom_masks,
    passes_rule_support,
    triu_pairs,
)
from jaxpip.basis.scpip.io import (
    load_basis_npz,
    load_reps_npz,
    save_basis_json,
    save_basis_npz,
    save_reps_npz,
    to_invariant_basis,
)
from jaxpip.basis.scpip.schema import Template, _check_strict_int, compile_template

__all__ = [
    "NRPIP_PREFERENCES",
    "NRPIPPlan",
    "build_nrpip",
    "build_nrpip_reps",
    "load_basis_npz",
    "load_reps_npz",
    "molien_hilbert_series",
    "plan_nrpip",
    "save_basis_json",
    "save_basis_npz",
    "save_reps_npz",
    "to_invariant_basis",
]

NRPIP_PREFERENCES = ("elementary", "power_sum")

# Two independent 31-bit primes: (p - 1)^2 < 2^62 < 2^63 - 1, so vectorized
# modular multiplication in signed int64 never overflows.
_MOD_P1 = 2_147_483_647  # 2^31 - 1
_MOD_P2 = 2_147_483_629  # 2^31 - 19
_INT64_MAX = (1 << 63) - 1

# Proven ring-completion degree upper bounds for small permutation groups
# (N <= 5 and |G| = prod(M_a!) <= 24), keyed by sorted non-singleton block counts.
_SMALL_GROUP_DEGREE_BOUNDS: Dict[Tuple[int, ...], int] = {
    (): 1,        # |G| = 1  (all distinct atoms: AB, ABC, ABCD, ABCDE)
    (2,): 2,      # |G| = 2  (S2: A2, A2B, A2BC, A2BCD)
    (2, 2): 3,    # |G| = 4  (S2 x S2: A2B2, A2B2C; Schmid bound = 3)
    (3,): 4,      # |G| = 6  (S3: A3, A3B, A3BC; Cziszter-Domokos bound = 4)
    (3, 2): 6,    # |G| = 12 (S3 x S2: A3B2)
    (4,): 6,      # |G| = 24 (S4 on pairs: A4, A4B; Gobel pair bound = C(4, 2) = 6)
}


@dataclass(frozen=True)
class NRPIPPlan:
    """Exact dry-run plan for a Non-Redundant single-orbit PIP basis."""

    N: int
    N_d: int
    N_p: int  # includes the degree-0 constant orbit
    N_mu: int  # exact Python int (never overflows int64)
    stoichiometry: Tuple[int, ...]
    species: Optional[Tuple[str, ...]]
    d_max: int
    eff_d_max: int
    k_max: Optional[int]
    prefer: str
    is_ring_complete: bool
    molien_series: Tuple[int, ...]
    per_degree_full: Dict[int, int]
    per_degree_nr: Dict[int, int]
    estimated_B_bytes: int

    def __repr__(self) -> str:
        return (
            f"NRPIPPlan(N={self.N}, N_d={self.N_d}, N_p={self.N_p}, "
            f"N_mu={self.N_mu}, d_max={self.d_max}, eff_d_max={self.eff_d_max}, "
            f"k_max={self.k_max!r}, prefer={self.prefer!r}, "
            f"is_ring_complete={self.is_ring_complete}, "
            f"per_degree_nr={self.per_degree_nr})"
        )


# ---------------------------------------------------------------------------
# Built-in exact conjugacy-class Molien-Hilbert series
# ---------------------------------------------------------------------------


def _integer_partitions(n: int, max_part: Optional[int] = None) -> Iterator[Tuple[int, ...]]:
    if max_part is None or max_part > n:
        max_part = n
    if n == 0:
        yield ()
        return
    for first in range(max_part, 0, -1):
        for rest in _integer_partitions(n - first, first):
            yield (first,) + rest


def _conjugacy_class_size(n: int, part: Tuple[int, ...]) -> int:
    freq: Dict[int, int] = {}
    for length in part:
        freq[length] = freq.get(length, 0) + 1
    denom = 1
    for length, mult in freq.items():
        denom *= (length**mult) * math.factorial(mult)
    return math.factorial(n) // denom


def molien_hilbert_series(
    spec: Spec,
    d_max: int,
) -> Tuple[int, ...]:
    """Compute exact Molien series coefficients ``(H_0, H_1, ..., H_{d_max})``.

    Evaluates ``Phi_G(t) = (1 / |G|) sum_{g in G} 1 / det(I - t * rho(g))``
    exactly in integer arithmetic by grouping ``G = prod_a S_{M_a}`` into
    conjugacy classes and decomposing induced permutations on the
    ``N_d = C(N, 2)`` internuclear pairs into disjoint edge cycles.

    Because any degree-``<= d_max`` monomial touches at most ``2 * d_max``
    atoms per element block, block sizes above ``2 * d_max`` stabilize
    identically and are clamped automatically for ``O(1)`` scaling in ``N``.
    """
    counts, _ = normalize_spec(spec)
    d_max = _check_degree(d_max)
    if d_max == 0:
        return (1,)

    cap = max(1, 2 * d_max)
    eff_counts = tuple(min(int(c), cap) for c in counts)

    block_classes = [
        [(part, _conjugacy_class_size(m, part)) for part in _integer_partitions(m)]
        for m in eff_counts
    ]
    group_order = math.prod(math.factorial(m) for m in eff_counts)
    acc = [0] * (d_max + 1)

    for combo in itertools.product(*block_classes):
        weight = 1
        cycles: List[int] = []
        for part, cls_w in combo:
            weight *= cls_w
            cycles.extend(part)

        edge_cycles: Dict[int, int] = {}
        for length in cycles:
            if length >= 2:
                if length % 2 == 1:
                    if length <= d_max:
                        edge_cycles[length] = edge_cycles.get(length, 0) + (length - 1) // 2
                else:
                    half = length // 2
                    if length <= d_max and half > 1:
                        edge_cycles[length] = edge_cycles.get(length, 0) + (half - 1)
                    if half <= d_max:
                        edge_cycles[half] = edge_cycles.get(half, 0) + 1

        n_cyc = len(cycles)
        for u in range(n_cyc):
            lu = cycles[u]
            for v in range(u + 1, n_cyc):
                lv = cycles[v]
                g = math.gcd(lu, lv)
                lcm = (lu * lv) // g
                if lcm <= d_max:
                    edge_cycles[lcm] = edge_cycles.get(lcm, 0) + g

        poly = [1] + [0] * d_max
        for c_len, mult in edge_cycles.items():
            for _ in range(mult):
                for deg in range(c_len, d_max + 1):
                    poly[deg] += poly[deg - c_len]

        for deg in range(d_max + 1):
            acc[deg] += weight * poly[deg]

    if any(val % group_order != 0 for val in acc):
        raise RuntimeError("Molien series integrality check failed")
    return tuple(val // group_order for val in acc)


# ---------------------------------------------------------------------------
# Template caches and argument validation
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=512)
def _template_local_canon_map(
    partition: Tuple[int, ...],
    d_max: int,
) -> Dict[Tuple[int, ...], Tuple[int, ...]]:
    """Map every local exponent tuple in ``compile_template(partition, d_max, 'full')`` to its orbit canon."""
    tmpl = compile_template(partition, d_max, "full")
    mapping: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    for oi, canon in enumerate(tmpl.orbit_canons):
        r0 = int(tmpl.orbit_row_starts[oi])
        sz = int(tmpl.orbit_sizes[oi])
        for r in range(r0, r0 + sz):
            mapping[tuple(int(x) for x in tmpl.B_sub[r])] = canon
    return mapping


@functools.lru_cache(maxsize=512)
def _template_orbit_topology_flags(
    partition: Tuple[int, ...],
    d_max: int,
    rule: str,
) -> Tuple[Tuple[bool, bool, int], ...]:
    """Return ``(is_connected, is_hub_sc, max_exp)`` for each orbit in ``compile_template``."""
    tmpl = compile_template(partition, d_max, rule)
    k = tmpl.k
    pairs = triu_pairs(k)
    emasks = edge_atom_masks(k, pairs)
    flags: List[Tuple[bool, bool, int]] = []
    for canon in tmpl.orbit_canons:
        support = [j for j, val in enumerate(canon) if val > 0]
        is_conn = passes_rule_support(support, "connected", k, pairs, emasks)
        is_hub = is_conn and passes_rule_support(support, "hub_sc", k, pairs, emasks)
        max_e = max(canon) if canon else 0
        flags.append((is_conn, is_hub, int(max_e)))
    return tuple(flags)


@functools.lru_cache(maxsize=64)
def _union_triu_lookup(k_u: int) -> Dict[Tuple[int, int], int]:
    tri_u: Dict[Tuple[int, int], int] = {}
    for e_idx, (u, v) in enumerate(triu_pairs(k_u)):
        tri_u[(u, v)] = e_idx
        tri_u[(v, u)] = e_idx
    return tri_u


def _resolve_nrpip_params(
    counts: Tuple[int, ...],
    d_max: Optional[int],
    k_max: Optional[int],
    prefer: str,
) -> Tuple[int, Optional[int], bool]:
    """Validate and resolve ``(d_max, k_max, is_ring_complete)``."""
    if prefer not in NRPIP_PREFERENCES:
        raise ValueError(
            f"unknown prefer {prefer!r}; expected one of {NRPIP_PREFERENCES}"
        )

    n_atoms = sum(counts)
    nontrivial = tuple(sorted((c for c in counts if c > 1), reverse=True))
    group_order = math.prod(math.factorial(c) for c in nontrivial)
    known_complete_bound = (
        _SMALL_GROUP_DEGREE_BOUNDS.get(nontrivial)
        if (n_atoms <= 5 and group_order <= 24)
        else None
    )
    if nontrivial == ():
        # For G = {e} of any atom count N, every pair variable y_{ij} is already
        # G-invariant, so degree 1 is unconditionally ring-complete.
        known_complete_bound = 1

    if d_max is None:
        if known_complete_bound is None:
            raise ValueError(
                f"d_max is required for stoichiometry {counts} "
                f"(N={n_atoms}, |G|={group_order}); automatic ring completion "
                "is only enabled for N <= 5 with |G| <= 24 (or all-distinct atoms)"
            )
        resolved_d = known_complete_bound
    else:
        resolved_d = _check_degree(d_max)

    if k_max is None:
        resolved_k: Optional[int] = None
    else:
        kk = _check_strict_int(k_max, "k_max")
        if kk < 1:
            raise ValueError(f"k_max must be >= 1, got {kk}")
        _check_body_order(min(kk, n_atoms))
        resolved_k = min(kk, n_atoms)

    is_complete = (
        known_complete_bound is not None
        and resolved_d >= known_complete_bound
        and (
            resolved_k is None
            or resolved_k >= min(n_atoms, known_complete_bound + 1)
        )
    )
    return resolved_d, resolved_k, is_complete


# ---------------------------------------------------------------------------
# Exact prime-field & fraction-free Bareiss pivot elimination
# ---------------------------------------------------------------------------


def _non_pivots_mod_p(
    sparse_rows: List[Dict[int, int]],
    n_cols: int,
    elim_order: List[int],
    mod_p: int,
) -> List[int]:
    """Return sorted original column indices of non-pivot columns over GF(mod_p)."""
    n_rows = len(sparse_rows)
    if n_rows == 0 or n_cols == 0:
        return list(range(n_cols))

    inv_elim = [0] * n_cols
    for pos, orig_col in enumerate(elim_order):
        inv_elim[orig_col] = pos

    A = np.zeros((n_rows, n_cols), dtype=np.int64)
    for r, row_dict in enumerate(sparse_rows):
        for orig_c, val in row_dict.items():
            v_mod = val % mod_p
            if v_mod:
                A[r, inv_elim[orig_c]] = v_mod

    non_piv: List[int] = []
    r_cur = 0
    for col_pos in range(n_cols):
        if r_cur >= n_rows:
            non_piv.append(elim_order[col_pos])
            continue
        nz = np.flatnonzero(A[r_cur:, col_pos])
        if nz.size == 0:
            non_piv.append(elim_order[col_pos])
            continue
        piv_r = r_cur + int(nz[0])
        if piv_r != r_cur:
            A[[r_cur, piv_r]] = A[[piv_r, r_cur]]
        pval = int(A[r_cur, col_pos])
        inv_p = pow(pval, mod_p - 2, mod_p)
        if r_cur + 1 < n_rows and col_pos + 1 < n_cols:
            rem_nz = np.flatnonzero(A[r_cur + 1 :, col_pos])
            if rem_nz.size:
                r_idx = (r_cur + 1) + rem_nz
                fac = (A[r_idx, col_pos] * inv_p) % mod_p
                A[r_idx, col_pos + 1 :] = (
                    A[r_idx, col_pos + 1 :]
                    - (fac[:, None] * A[r_cur, col_pos + 1 :][None, :]) % mod_p
                ) % mod_p
                A[r_idx, col_pos] = 0
        r_cur += 1

    return sorted(non_piv)


def _non_pivots_exact_bareiss(
    sparse_rows: List[Dict[int, int]],
    n_cols: int,
    elim_order: List[int],
) -> List[int]:
    """Arbitrary-precision fraction-free Bareiss elimination over Q (fallback)."""
    n_rows = len(sparse_rows)
    if n_rows == 0 or n_cols == 0:
        return list(range(n_cols))

    inv_elim = [0] * n_cols
    for pos, orig_col in enumerate(elim_order):
        inv_elim[orig_col] = pos

    mat = [[0] * n_cols for _ in range(n_rows)]
    for r, row_dict in enumerate(sparse_rows):
        row_r = mat[r]
        for orig_c, val in row_dict.items():
            row_r[inv_elim[orig_c]] = int(val)

    non_piv: List[int] = []
    r_cur = 0
    prev_piv = 1
    for col_pos in range(n_cols):
        piv_r = -1
        for r in range(r_cur, n_rows):
            if mat[r][col_pos] != 0:
                piv_r = r
                break
        if piv_r < 0:
            non_piv.append(elim_order[col_pos])
            continue
        if piv_r != r_cur:
            mat[r_cur], mat[piv_r] = mat[piv_r], mat[r_cur]
        pval = mat[r_cur][col_pos]
        piv_row = mat[r_cur]
        for r in range(r_cur + 1, n_rows):
            row_r = mat[r]
            rc = row_r[col_pos]
            for j in range(col_pos + 1, n_cols):
                row_r[j] = (pval * row_r[j] - rc * piv_row[j]) // prev_piv
            row_r[col_pos] = 0
        prev_piv = pval
        r_cur += 1

    return sorted(non_piv)


def _select_non_pivots_exact(
    sparse_rows: List[Dict[int, int]],
    n_cols: int,
    elim_order: List[int],
) -> List[int]:
    """Certify exact rational non-pivot columns via dual-prime + Bareiss fallback."""
    np1 = _non_pivots_mod_p(sparse_rows, n_cols, elim_order, _MOD_P1)
    np2 = _non_pivots_mod_p(sparse_rows, n_cols, elim_order, _MOD_P2)
    if np1 == np2:
        return np1
    return _non_pivots_exact_bareiss(sparse_rows, n_cols, elim_order)


# ---------------------------------------------------------------------------
# Core zero-materialization symbolic NR-PIP solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _OrbitRecord:
    """Lightweight symbolic descriptor for one global G-orbit (no flat B rows)."""

    degree: int
    k: int
    stoich: Tuple[int, ...]
    active: Tuple[Tuple[int, int], ...]
    partition: Tuple[int, ...]
    canon: Tuple[int, ...]
    tmpl: Template
    oi: int
    loc_size: int
    global_len: int  # exact Python int
    is_conn: bool
    is_hub: bool
    max_exp: int


def _global_comb_count(
    counts: Tuple[int, ...],
    active: Tuple[Tuple[int, int], ...],
) -> int:
    n_comb = 1
    for c, a in active:
        n_comb *= math.comb(counts[a], c)
    return n_comb


def _elimination_sort_key(rec: _OrbitRecord, idx: int, prefer: str) -> Tuple:
    """Ascending key = eliminated FIRST (pivot); largest keys survive as NR-PIPs."""
    conn_rank = 1 if rec.is_conn else 0  # 0 (disconnected) ALWAYS eliminated first
    if prefer == "elementary":
        return (
            conn_rank,
            1 if rec.is_hub else 0,
            -rec.max_exp,
            -rec.global_len,
            -idx,
        )
    # prefer == "power_sum": keep compact low-body-order high-exponent power sums
    return (
        conn_rank,
        -rec.k,
        rec.max_exp,
        -rec.global_len,
        -idx,
    )


def _solve_nrpip_symbolic(
    counts: Tuple[int, ...],
    d_max: int,
    k_max: Optional[int],
    prefer: str,
    *,
    _force_full_symbolic: bool = False,
) -> Tuple[List[_OrbitRecord], Tuple[int, ...], Dict[int, int], Dict[int, int]]:
    """Run zero-materialization NR-PIP reduction and return surviving connected records.

    When ``min(counts) >= 2 * d`` (every element block has enough atoms to host
    any pair of degree-``< d`` sub-clusters disjointly), unique multigraph
    factorization guarantees zero syzygies among connected degree-``d`` orbits,
    so ``NR_d == Connected_d`` without enumerating ``k > d + 1`` disconnected
    templates.  When ``min(counts) < 2 * d`` for any ``d <= d_max`` (or when
    ``_force_full_symbolic=True`` in verification tests), exact overlap-binomial
    symbolic elimination runs over ``R_d``.
    """
    n_atoms = sum(counts)
    n_blocks = len(counts)
    molien = molien_hilbert_series(counts, d_max)
    per_deg_full = {d: int(molien[d]) for d in range(1, d_max + 1)}

    if d_max == 0 or (k_max is not None and k_max < 2):
        return [], molien, per_deg_full, {d: 0 for d in range(1, d_max + 1)}

    min_block = min(counts)
    # Highest degree requiring finite-atom-count syzygy elimination:
    max_syzygy_deg = (
        d_max
        if (_force_full_symbolic or min_block < 2 * d_max)
        else 0
    )

    # 1. If every degree d <= d_max satisfies min_block >= 2 * d, NR_d == Connected_d!
    if max_syzygy_deg == 0:
        k_conn_lim = min(n_atoms, d_max + 1)
        if k_max is not None:
            k_conn_lim = min(k_conn_lim, k_max)
        raw_conn: List[_OrbitRecord] = []
        for k in range(2, k_conn_lim + 1):
            for stoich in bounded_compositions(counts, k):
                active = tuple(
                    sorted(
                        ((c, a) for a, c in enumerate(stoich) if c > 0),
                        key=lambda ca: (-ca[0], ca[1]),
                    )
                )
                part = tuple(c for c, _ in active)
                tmpl = compile_template(part, d_max, "connected")
                if tmpl.n_poly == 0:
                    continue
                flags = _template_orbit_topology_flags(part, d_max, "connected")
                n_comb = _global_comb_count(counts, active)
                for oi, canon in enumerate(tmpl.orbit_canons):
                    deg = int(tmpl.poly_degrees[oi])
                    loc_sz = int(tmpl.orbit_sizes[oi])
                    is_conn, is_hub, max_e = flags[oi]
                    raw_conn.append(
                        _OrbitRecord(
                            degree=deg,
                            k=k,
                            stoich=stoich,
                            active=active,
                            partition=part,
                            canon=canon,
                            tmpl=tmpl,
                            oi=oi,
                            loc_size=loc_sz,
                            global_len=n_comb * loc_sz,
                            is_conn=is_conn,
                            is_hub=is_hub,
                            max_exp=max_e,
                        )
                    )
        raw_conn.sort(key=lambda r: (r.degree, r.k, r.active, r.canon))
        per_deg_nr = {d: 0 for d in range(1, d_max + 1)}
        for rec in raw_conn:
            per_deg_nr[rec.degree] += 1
        return raw_conn, molien, per_deg_full, per_deg_nr

    # 2. General path: enumerate symbolic full-orbit catalog up to d_max.
    k_full_lim = min(n_atoms, 2 * d_max)
    raw_all: List[_OrbitRecord] = []
    for k in range(2, k_full_lim + 1):
        for stoich in bounded_compositions(counts, k):
            active = tuple(
                sorted(
                    ((c, a) for a, c in enumerate(stoich) if c > 0),
                    key=lambda ca: (-ca[0], ca[1]),
                )
            )
            part = tuple(c for c, _ in active)
            tmpl = compile_template(part, d_max, "full")
            if tmpl.n_poly == 0:
                continue
            flags = _template_orbit_topology_flags(part, d_max, "full")
            n_comb = _global_comb_count(counts, active)
            for oi, canon in enumerate(tmpl.orbit_canons):
                deg = int(tmpl.poly_degrees[oi])
                loc_sz = int(tmpl.orbit_sizes[oi])
                is_conn, is_hub, max_e = flags[oi]
                raw_all.append(
                    _OrbitRecord(
                        degree=deg,
                        k=k,
                        stoich=stoich,
                        active=active,
                        partition=part,
                        canon=canon,
                        tmpl=tmpl,
                        oi=oi,
                        loc_size=loc_sz,
                        global_len=n_comb * loc_sz,
                        is_conn=is_conn,
                        is_hub=is_hub,
                        max_exp=max_e,
                    )
                )
    raw_all.sort(key=lambda r: (r.degree, r.k, r.active, r.canon))

    by_deg: Dict[int, List[int]] = {d: [] for d in range(1, d_max + 1)}
    key_to_gid: Dict[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]], int] = {}
    for gid, rec in enumerate(raw_all):
        by_deg[rec.degree].append(gid)
        key_to_gid[(rec.degree, rec.k, rec.stoich, rec.canon)] = gid

    for d in range(1, d_max + 1):
        if len(by_deg[d]) != molien[d]:
            raise RuntimeError(
                f"Molien dimension mismatch at degree {d}: "
                f"enumerated {len(by_deg[d])} orbits != Molien {molien[d]}"
            )

    # Lazily cached local orbit member tuples per global orbit id
    members_cache: Dict[int, List[Tuple[int, ...]]] = {}

    def _get_members(gid: int) -> List[Tuple[int, ...]]:
        mem = members_cache.get(gid)
        if mem is None:
            rec = raw_all[gid]
            r0 = int(rec.tmpl.orbit_row_starts[rec.oi])
            mem = [
                tuple(int(x) for x in rec.tmpl.B_sub[r])
                for r in range(r0, r0 + rec.loc_size)
            ]
            members_cache[gid] = mem
        return mem

    irred_by_deg: Dict[int, List[int]] = {1: list(by_deg.get(1, []))}

    for d in range(2, d_max + 1):
        targets = by_deg[d]
        if not targets:
            irred_by_deg[d] = []
            continue

        if not _force_full_symbolic and min_block >= 2 * d:
            irred_by_deg[d] = [gid for gid in targets if raw_all[gid].is_conn]
            continue

        gid_to_col = {gid: col for col, gid in enumerate(targets)}
        t_loc_sizes = [raw_all[gid].loc_size for gid in targets]

        sparse_rows: List[Dict[int, int]] = []
        for d1 in range(1, d // 2 + 1):
            d2 = d - d1
            left_list = irred_by_deg[d1]
            right_list = by_deg[d2]
            left_set = set(left_list) if d1 == d2 else None

            for gid1 in left_list:
                rec1 = raw_all[gid1]
                rep1 = _get_members(gid1)[0]
                pairs1 = triu_pairs(rec1.k)
                loc1_atoms = [
                    (a, slot) for c, a in rec1.active for slot in range(c)
                ]
                st1 = rec1.stoich
                loc_len1 = rec1.loc_size

                for gid2 in right_list:
                    if left_set is not None and gid2 in left_set and gid2 < gid1:
                        continue
                    rec2 = raw_all[gid2]
                    st2 = rec2.stoich
                    pairs2 = triu_pairs(rec2.k)
                    mem2 = _get_members(gid2)

                    acc_col: Dict[int, int] = {}
                    o_ranges = [
                        range(
                            max(0, st1[a] + st2[a] - counts[a]),
                            min(st1[a], st2[a]) + 1,
                        )
                        for a in range(n_blocks)
                    ]
                    for o_tup in itertools.product(*o_ranges):
                        st_u = tuple(
                            st1[a] + st2[a] - o_tup[a] for a in range(n_blocks)
                        )
                        ratio_w = 1
                        for a in range(n_blocks):
                            ratio_w *= math.comb(st_u[a], st1[a])
                        weight_step = loc_len1 * ratio_w

                        k_u = sum(st_u)
                        act_u = tuple(
                            sorted(
                                ((c, a) for a, c in enumerate(st_u) if c > 0),
                                key=lambda ca: (-ca[0], ca[1]),
                            )
                        )
                        part_u = tuple(c for c, _ in act_u)
                        canon_map_u = _template_local_canon_map(part_u, d_max)
                        tri_u = _union_triu_lookup(k_u)
                        m_u = k_u * (k_u - 1) // 2

                        u_vtx: Dict[Tuple[int, int], int] = {}
                        iv = 0
                        for c, a in act_u:
                            for slot in range(c):
                                u_vtx[(a, slot)] = iv
                                iv += 1

                        base_e = [0] * m_u
                        for e1_idx, val1 in enumerate(rep1):
                            if val1:
                                u1, v1 = pairs1[e1_idx]
                                base_e[
                                    tri_u[(u_vtx[loc1_atoms[u1]], u_vtx[loc1_atoms[v1]])]
                                ] += val1

                        ov_choices = [
                            list(itertools.combinations(range(st1[a]), o_tup[a]))
                            if st2[a] > 0
                            else [()]
                            for a in range(n_blocks)
                        ]
                        for ov_combo in itertools.product(*ov_choices):
                            loc2_to_u: List[int] = []
                            for c2, a in rec2.active:
                                fresh = range(st1[a], st1[a] + c2 - o_tup[a])
                                for slot in itertools.chain(ov_combo[a], fresh):
                                    loc2_to_u.append(u_vtx[(a, slot)])
                            p2_to_eu = [
                                tri_u[(loc2_to_u[u2], loc2_to_u[v2])]
                                for u2, v2 in pairs2
                            ]
                            for m2_exp in mem2:
                                e_sum = base_e.copy()
                                for e2_idx, val2 in enumerate(m2_exp):
                                    if val2:
                                        e_sum[p2_to_eu[e2_idx]] += val2
                                can_u = canon_map_u[tuple(e_sum)]
                                gid_hit = key_to_gid[(d, k_u, st_u, can_u)]
                                col_hit = gid_to_col[gid_hit]
                                acc_col[col_hit] = acc_col.get(col_hit, 0) + weight_step

                    if acc_col:
                        exact_row: Dict[int, int] = {}
                        for col_idx, raw_num in acc_col.items():
                            denom = t_loc_sizes[col_idx]
                            if raw_num % denom != 0:
                                raise RuntimeError(
                                    f"Non-integer orbit product quotient {raw_num}/{denom}"
                                )
                            q = raw_num // denom
                            if q:
                                exact_row[col_idx] = q
                        if exact_row:
                            sparse_rows.append(exact_row)

        elim_order = sorted(
            range(len(targets)),
            key=lambda c: _elimination_sort_key(raw_all[targets[c]], c, prefer),
        )
        non_piv_cols = _select_non_pivots_exact(
            sparse_rows, len(targets), elim_order
        )
        kept_gids = [targets[c] for c in non_piv_cols]
        if any(not raw_all[gid].is_conn for gid in kept_gids):
            raise RuntimeError("Disconnected orbit unexpectedly survived NR-PIP reduction")
        irred_by_deg[d] = kept_gids

    surviving: List[_OrbitRecord] = []
    per_deg_nr: Dict[int, int] = {}
    for d in range(1, d_max + 1):
        gids_d = [
            gid
            for gid in irred_by_deg.get(d, [])
            if (k_max is None or raw_all[gid].k <= k_max)
        ]
        per_deg_nr[d] = len(gids_d)
        for gid in gids_d:
            surviving.append(raw_all[gid])

    return surviving, molien, per_deg_full, per_deg_nr


# ---------------------------------------------------------------------------
# Public API: plan_nrpip, build_nrpip_reps, build_nrpip
# ---------------------------------------------------------------------------


def plan_nrpip(
    spec: Spec,
    d_max: Optional[int] = None,
    *,
    k_max: Optional[int] = None,
    prefer: str = "elementary",
) -> NRPIPPlan:
    """Exact zero-allocation dry-run planner for Non-Redundant single-orbit PIPs."""
    counts, species = normalize_spec(spec)
    resolved_d, resolved_k, is_complete = _resolve_nrpip_params(
        counts, d_max, k_max, prefer
    )
    surviving, molien, per_deg_full, per_deg_nr = _solve_nrpip_symbolic(
        counts, resolved_d, resolved_k, prefer
    )

    n_atoms = sum(counts)
    n_d = n_atoms * (n_atoms - 1) // 2
    n_p = 1 + len(surviving)
    n_mu = 1 + sum(rec.global_len for rec in surviving)
    eff_d = max((rec.degree for rec in surviving), default=0)

    return NRPIPPlan(
        N=n_atoms,
        N_d=n_d,
        N_p=n_p,
        N_mu=n_mu,
        stoichiometry=counts,
        species=species,
        d_max=resolved_d,
        eff_d_max=eff_d,
        k_max=resolved_k,
        prefer=prefer,
        is_ring_complete=is_complete,
        molien_series=molien,
        per_degree_full=per_deg_full,
        per_degree_nr=per_deg_nr,
        estimated_B_bytes=n_mu * n_d,
    )


def _rule_tag(prefer: str) -> str:
    return "nrpip" if prefer == "elementary" else f"nrpip:{prefer}"


def _schedule_dict(
    n_atoms: int,
    resolved_d: int,
    resolved_k: Optional[int],
) -> Dict[int, int]:
    if resolved_d == 0:
        return {}
    kk_max = (
        min(n_atoms, resolved_d + 1)
        if resolved_k is None
        else min(resolved_k, n_atoms)
    )
    if kk_max < 2:
        return {}
    return {kk: resolved_d for kk in range(2, kk_max + 1)}


def build_nrpip_reps(
    spec: Spec,
    d_max: Optional[int] = None,
    *,
    k_max: Optional[int] = None,
    prefer: str = "elementary",
) -> OrbitRepBasis:
    """Build zero-materialization CSR orbit representatives for an NR-PIP basis.

    Emits an :class:`~jaxpip.basis.scpip.OrbitRepBasis` (``scpip_reps_v1``
    compatible, constant orbit at index 0) directly consumable by
    :meth:`~jaxpip.descriptor.PolynomialDescriptor.from_reps` and
    :func:`~jaxpip.basis.scpip.save_reps_npz` without allocating flat ``B``.
    """
    counts, species = normalize_spec(spec)
    resolved_d, resolved_k, _ = _resolve_nrpip_params(
        counts, d_max, k_max, prefer
    )
    surviving, _, _, _ = _solve_nrpip_symbolic(
        counts, resolved_d, resolved_k, prefer
    )

    n_atoms = sum(counts)
    n_d = n_atoms * (n_atoms - 1) // 2
    n_p = 1 + len(surviving)
    if n_p > _INT32_MAX:
        raise OverflowError(f"N_p = {n_p} exceeds the int32 polynomial-id range")
    for rec in surviving:
        if rec.global_len > _INT64_MAX:
            raise OverflowError(
                f"orbit length {rec.global_len} exceeds the int64 orbit_lens range"
            )
    n_mu = 1 + sum(rec.global_len for rec in surviving)

    iu, ju = np.triu_indices(n_atoms, k=1)
    if n_d > _INT32_MAX:
        raise OverflowError(f"N_d = {n_d} exceeds the int32 pair-index range")
    tri = np.zeros((n_atoms, n_atoms), dtype=np.int32)
    pair_ids = np.arange(n_d, dtype=np.int32)
    tri[iu, ju] = pair_ids
    tri[ju, iu] = pair_ids

    offsets = [sum(counts[:a]) for a in range(len(counts))]

    rep_offsets = np.zeros(n_p + 1, dtype=np.int32)
    orbit_lens = np.zeros(n_p, dtype=np.int64)
    poly_degree = np.zeros(n_p, dtype=np.uint8)
    poly_body_order = np.zeros(n_p, dtype=np.uint8)
    orbit_lens[0] = 1

    edge_chunks: List[np.ndarray] = []
    exp_chunks: List[np.ndarray] = []
    canon_keys: List[Tuple] = [(0, 0, (), ())]

    first_cols_cache: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], np.ndarray] = {}
    nnz_cursor = 0
    for pid, rec in enumerate(surviving, start=1):
        r0 = int(rec.tmpl.orbit_row_starts[rec.oi])
        sub_row = rec.tmpl.B_sub[r0]

        key = (rec.k, rec.active)
        g_cols = first_cols_cache.get(key)
        if g_cols is None:
            atoms0 = np.concatenate(
                [
                    np.arange(offsets[a], offsets[a] + c, dtype=np.int64)
                    for c, a in rec.active
                ]
            )
            lp_i, lp_j = _local_pair_arrays(rec.k)
            g_cols = tri[atoms0[lp_i], atoms0[lp_j]]
            first_cols_cache[key] = g_cols

        nz_loc = np.nonzero(sub_row)[0]
        g_edges = g_cols[nz_loc]
        g_exps = sub_row[nz_loc]
        order = np.argsort(g_edges)
        g_edges = g_edges[order]
        g_exps = g_exps[order]

        edge_chunks.append(g_edges)
        exp_chunks.append(g_exps)
        nnz_cursor += int(g_edges.size)
        rep_offsets[pid + 1] = nnz_cursor

        orbit_lens[pid] = rec.global_len
        poly_degree[pid] = rec.degree
        poly_body_order[pid] = rec.k
        canon_keys.append((rec.degree, rec.k, rec.stoich, rec.canon))

    rep_edges = (
        np.concatenate(edge_chunks).astype(np.int32, copy=False)
        if edge_chunks
        else np.zeros(0, dtype=np.int32)
    )
    rep_exps = (
        np.concatenate(exp_chunks).astype(np.uint8, copy=False)
        if exp_chunks
        else np.zeros(0, dtype=np.uint8)
    )

    return OrbitRepBasis(
        N=n_atoms,
        N_d=n_d,
        N_p=n_p,
        N_mu=n_mu,
        stoichiometry=counts,
        species=species,
        rule=_rule_tag(prefer),
        d_max_by_k=_schedule_dict(n_atoms, resolved_d, resolved_k),
        rep_offsets=rep_offsets,
        rep_edges=rep_edges,
        rep_exps=rep_exps,
        orbit_lens=orbit_lens,
        poly_of_orbit=np.arange(n_p, dtype=np.int32),
        coeff_of_orbit=np.ones(n_p, dtype=np.float64),
        poly_degree=poly_degree,
        poly_body_order=poly_body_order,
        canon_keys=tuple(canon_keys),
    )


def build_nrpip(
    spec: Spec,
    d_max: Optional[int] = None,
    *,
    k_max: Optional[int] = None,
    prefer: str = "elementary",
    max_rows: Optional[int] = 50_000_000,
) -> GlobalSCPIPBasis:
    """Build the flat ``(B, s)`` Non-Redundant single-orbit PIP basis."""
    counts, species = normalize_spec(spec)
    resolved_d, resolved_k, _ = _resolve_nrpip_params(
        counts, d_max, k_max, prefer
    )
    surviving, _, _, _ = _solve_nrpip_symbolic(
        counts, resolved_d, resolved_k, prefer
    )

    n_atoms = sum(counts)
    n_d = n_atoms * (n_atoms - 1) // 2
    n_p = 1 + len(surviving)
    n_mu = 1 + sum(rec.global_len for rec in surviving)

    if n_p > _INT32_MAX:
        raise OverflowError(f"N_p = {n_p} exceeds the int32 segment-id range")
    for rec in surviving:
        if rec.global_len > _INT32_MAX:
            raise OverflowError(
                f"per-orbit row count {rec.global_len} exceeds the int32 "
                "poly_n_monomials range"
            )
    if max_rows is not None and n_mu > max_rows:
        raise ValueError(
            f"N_mu = {n_mu} exceeds max_rows = {max_rows}; "
            "use build_nrpip_reps for zero-materialization or raise max_rows"
        )

    B = np.zeros((n_mu, n_d), dtype=np.uint8)
    s = np.zeros(n_mu, dtype=np.int32)
    poly_degree = np.zeros(n_p, dtype=np.uint8)
    poly_body_order = np.zeros(n_p, dtype=np.uint8)
    poly_n_monomials = np.zeros(n_p, dtype=np.int32)
    poly_n_monomials[0] = 1

    iu, ju = np.triu_indices(n_atoms, k=1)
    pair_ids = np.arange(n_d, dtype=np.int64)
    tri = np.zeros((n_atoms, n_atoms), dtype=np.int64)
    tri[iu, ju] = pair_ids
    tri[ju, iu] = pair_ids

    offsets = [sum(counts[:a]) for a in range(len(counts))]
    cols_cache: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], np.ndarray] = {}

    row = 1
    for pid, rec in enumerate(surviving, start=1):
        orbit_size = rec.loc_size
        r0 = int(rec.tmpl.orbit_row_starts[rec.oi])
        sub_rows = rec.tmpl.B_sub[r0 : r0 + orbit_size]
        total_rows = rec.global_len
        n_comb = total_rows // orbit_size

        key = (rec.k, rec.active)
        cols = cols_cache.get(key)
        if cols is None:
            cols = _cols_table(rec.k, rec.active, offsets, counts, tri)
            cols_cache[key] = cols

        s[row : row + total_rows] = pid
        block = np.arange(row, row + total_rows, dtype=np.int64).reshape(
            n_comb, orbit_size
        )
        per_chunk = max(1, _SCATTER_CHUNK // max(1, orbit_size * cols.shape[1]))
        for a in range(0, n_comb, per_chunk):
            b = min(a + per_chunk, n_comb)
            B[block[a:b, :, None], cols[a:b, None, :]] = sub_rows[None, :, :]
        row += total_rows

        poly_degree[pid] = rec.degree
        poly_body_order[pid] = rec.k
        poly_n_monomials[pid] = total_rows

    if row != n_mu:
        raise RuntimeError(f"NR-PIP scatter mismatch: wrote {row}/{n_mu} rows")

    return GlobalSCPIPBasis(
        B=B,
        s=s,
        N=n_atoms,
        N_d=n_d,
        N_p=n_p,
        N_mu=n_mu,
        stoichiometry=counts,
        species=species,
        rule=_rule_tag(prefer),
        d_max_by_k=_schedule_dict(n_atoms, resolved_d, resolved_k),
        poly_degree=poly_degree,
        poly_body_order=poly_body_order,
        poly_n_monomials=poly_n_monomials,
    )
