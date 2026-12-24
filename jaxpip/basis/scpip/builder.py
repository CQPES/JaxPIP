"""Stage 2 (exact dry-run planner) and Stage 3 (zero-duplicate scatter).

Stage 2 accumulates exact ``N_p`` / ``N_mu`` from cached templates without
allocating anything (cost is O(#stoichiometries)).  Stage 3 flattens all
(task, orbit) pairs, sorts them ONCE by the global polynomial order
``(degree, body_order, stoich_key, canon)``, and scatters orbit-by-orbit so
that ``s`` is non-decreasing, every polynomial's rows are physically
contiguous in ``B``, ``poly_degree`` is globally non-decreasing, and
``poly_body_order`` is non-decreasing WITHIN each degree block (it resets
at degree boundaries; ``s = 0`` is the constant orbit).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from math import comb
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .filters import RULES, triu_pairs
from .schema import Template, _check_strict_int, compile_template

__all__ = [
    "BuildPlan",
    "GlobalSCPIPBasis",
    "OrbitRepBasis",
    "bounded_compositions",
    "build_global_sc_pip",
    "build_orbit_reps",
    "normalize_spec",
    "plan_global_sc_pip",
]

Spec = Union[Tuple[int, ...], List[int], List[str], str]

_INT32_MAX = 2**31 - 1

_LP_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


@dataclass(frozen=True)
class BuildPlan:
    """Exact dry-run plan (nothing allocated)."""

    N: int
    N_d: int
    N_p: int  # includes the constant orbit
    N_mu: int
    rule: str
    d_max_by_k: Dict[int, int]
    estimated_B_bytes: int
    breakdown: List[dict]  # per-(k, stoich, partition): n_p, n_comb, n_rows

    def __repr__(self) -> str:
        return (
            f"BuildPlan(N={self.N}, N_d={self.N_d}, N_p={self.N_p}, "
            f"N_mu={self.N_mu}, rule={self.rule!r}, "
            f"d_max_by_k={self.d_max_by_k}, "
            f"estimated_B_bytes={self.estimated_B_bytes})"
        )


@dataclass(frozen=True)
class GlobalSCPIPBasis:
    """Flat (B, s) basis with metadata, ready for the JaxPIP pipeline.

    ``B`` is ``(N_mu, N_d)`` uint8 with row 0 the all-zero constant orbit;
    ``s`` is ``(N_mu,)`` int32, non-decreasing ``0 .. N_p - 1``.
    """

    B: np.ndarray
    s: np.ndarray
    N: int
    N_d: int
    N_p: int
    N_mu: int
    stoichiometry: Tuple[int, ...]
    species: Optional[Tuple[str, ...]]
    rule: str
    d_max_by_k: Dict[int, int]
    poly_degree: np.ndarray  # (N_p,) uint8, non-decreasing; poly_degree[0] == 0
    poly_body_order: np.ndarray  # (N_p,) uint8, non-decreasing within each degree block; [0] == 0
    poly_n_monomials: np.ndarray  # (N_p,) int32; [0] == 1


@dataclass(frozen=True)
class OrbitRepBasis:
    """Compact zero-materialization representative basis for direct Star-Chord compilation.

    Stores exactly ONE canonical sparse representative per G-orbit in CSR form
    (``rep_offsets``, ``rep_edges``, ``rep_exps``) plus exact analytical orbit
    lengths (``orbit_lens``, int64), avoiding allocation of the flat ``(N_mu, N_d)``
    matrix ``B``.  Orbit 0 is the all-zero constant orbit (empty CSR slice,
    ``orbit_lens[0] == 1``), and polynomial ordering ``0 .. N_p - 1`` is identical
    to :func:`build_global_sc_pip`.
    """

    N: int
    N_d: int
    N_p: int
    N_mu: int
    stoichiometry: Tuple[int, ...]
    species: Optional[Tuple[str, ...]]
    rule: str
    d_max_by_k: Dict[int, int]
    rep_offsets: np.ndarray  # (n_orbits + 1,) int32
    rep_edges: np.ndarray  # (nnz,) int32, global upper-triangular edge ids in [0, N_d)
    rep_exps: np.ndarray  # (nnz,) uint8, positive integer exponents >= 1
    orbit_lens: np.ndarray  # (n_orbits,) int64; [0] == 1
    poly_of_orbit: np.ndarray  # (n_orbits,) int32, maps each orbit to output poly id
    coeff_of_orbit: np.ndarray  # (n_orbits,) float64, linear weight per orbit
    poly_degree: np.ndarray  # (N_p,) uint8; [0] == 0
    poly_body_order: np.ndarray  # (N_p,) uint8; [0] == 0
    canon_keys: Tuple[Tuple, ...]  # (N_p,) canonical cross-molecule keys

    @property
    def n_orbits(self) -> int:
        return int(self.orbit_lens.shape[0])

    @property
    def counts(self) -> Tuple[int, ...]:
        return self.stoichiometry


def normalize_spec(
    spec: Spec,
) -> Tuple[Tuple[int, ...], Optional[Tuple[str, ...]]]:
    """Normalize user input to ``(stoichiometry, species)``.

    Accepted forms:
      * counts tuple/list: ``(2, 1, 1)`` -- blocks are the contiguous ranges
        ``[0, M0), [M0, M0+M1), ...`` (identical to ``jaxpip.basis.msa``);
      * element symbols: ``["H", "H", "O", "F"]`` or ``"H H O F"`` (also
        ``","`` / ``"_"`` separated) -- consecutive equal symbols form one
        block; symbols are opaque labels.

    Same-element atoms MUST be contiguous; violations raise ``ValueError``.
    Atoms are NEVER reordered -- ``B`` columns bind 1:1 to the user's order.
    """
    if isinstance(spec, str):
        tokens = spec.replace(",", " ").replace("_", " ").split()
        if not tokens:
            raise ValueError("empty stoichiometry spec")
        if all(t.lstrip("+-").isdigit() for t in tokens):
            return _check_counts(tuple(int(t) for t in tokens)), None
        return _check_species(tokens)
    if isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            raise ValueError("empty stoichiometry spec")
        if all(isinstance(x, int) and not isinstance(x, bool) for x in spec):
            return _check_counts(tuple(int(x) for x in spec)), None
        if all(isinstance(x, str) for x in spec):
            return _check_species(list(spec))
        raise ValueError("mixed spec: pass all element counts or all symbols")
    raise TypeError(f"unsupported spec type: {type(spec)!r}")


def _check_counts(counts: Tuple[int, ...]) -> Tuple[int, ...]:
    if any(c < 1 for c in counts):
        raise ValueError(f"element counts must be >= 1, got {counts}")
    if sum(counts) < 2:
        raise ValueError("need at least 2 atoms (one internuclear pair)")
    return counts


def _check_species(tokens: List[str]) -> Tuple[Tuple[int, ...], Tuple[str, ...]]:
    blocks: List[str] = []
    counts: List[int] = []
    seen = set()
    current = None
    for t in tokens:
        if t != current:
            if t in seen:
                raise ValueError(
                    f"non-contiguous element block: {t!r} "
                    "(same-element atoms must stay contiguous)"
                )
            seen.add(t)
            blocks.append(t)
            counts.append(1)
            current = t
        else:
            counts[-1] += 1
    return _check_counts(tuple(counts)), tuple(blocks)


def _check_degree(d_max: int) -> int:
    d_max = _check_strict_int(d_max, "d_max")
    if d_max < 0:
        raise ValueError(f"d_max must be >= 0, got {d_max}")
    if d_max > 255:
        raise ValueError(
            f"d_max = {d_max} > 255 does not fit the uint8 exponent matrix"
        )
    return d_max


def _check_body_order(k: int) -> int:
    """Body order must fit the uint8 ``poly_body_order`` metadata array."""
    if k > 255:
        raise ValueError(
            f"body order k = {k} > 255 does not fit the uint8 poly_body_order"
        )
    return k


def _resolve_schedule(
    counts: Tuple[int, ...],
    d_max: Optional[int],
    k_max: Optional[int],
    d_max_by_k: Optional[Dict[int, int]],
    rule: str,
) -> Dict[int, int]:
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")

    n_atoms = sum(counts)

    if d_max_by_k is not None:
        if d_max is not None or k_max is not None:
            raise ValueError("pass either d_max_by_k or (d_max, k_max), not both")
        schedule: Dict[int, int] = {}
        for kk, vv in d_max_by_k.items():
            kk, vv = _check_strict_int(kk, "body order k"), _check_degree(vv)
            if kk < 2:
                raise ValueError(f"body orders k must be >= 2, got {kk}")
            _check_body_order(kk)
            schedule[kk] = vv
        return schedule

    if d_max is None:
        raise ValueError("require d_max (optionally k_max) or d_max_by_k")
    d_max = _check_degree(d_max)

    if k_max is None:
        kk_max = (
            min(n_atoms, d_max + 1)
            if rule in ("hub_sc", "connected")
            else min(n_atoms, 2 * d_max)
        )
    else:
        kk_max = min(_check_strict_int(k_max, "k_max"), n_atoms)
        if kk_max < 2:
            kk_max = 1  # empty range(2, 2): constant orbit only
    _check_body_order(kk_max)

    return {kk: d_max for kk in range(2, kk_max + 1)}


def bounded_compositions(
    capacities: Sequence[int], total: int
) -> List[Tuple[int, ...]]:
    """All tuples ``0 <= c_a <= capacities[a]`` with ``sum(c) == total``.

    Uses suffix-capacity pruning so large multi-element stoichiometries avoid
    Cartesian-product blowup while preserving exact lexicographic order
    identical to ``[s for s in itertools.product(*(range(c + 1) for c in
    capacities)) if sum(s) == total]``.
    """
    caps = tuple(int(c) for c in capacities)
    if any(c < 0 for c in caps):
        raise ValueError(f"capacities must be >= 0, got {caps}")
    total = int(total)
    if total < 0 or total > sum(caps):
        return []

    n = len(caps)
    suffix = [0] * (n + 1)
    for a in range(n - 1, -1, -1):
        suffix[a] = suffix[a + 1] + caps[a]

    out: List[Tuple[int, ...]] = []

    def walk(a: int, remaining: int, prefix: Tuple[int, ...]) -> None:
        if a == n:
            out.append(prefix)
            return
        lo = max(0, remaining - suffix[a + 1])
        hi = min(caps[a], remaining)
        for c in range(lo, hi + 1):
            walk(a + 1, remaining - c, prefix + (c,))

    walk(0, total, ())
    return out


def _iter_tasks(
    counts: Tuple[int, ...],
    schedule: Dict[int, int],
    rule: str,
):
    """Yield ``(k, stoich, active, template, n_comb)`` in deterministic order."""
    for k in sorted(schedule):
        dmax_k = schedule[k]
        for stoich in bounded_compositions(counts, k):
            active = tuple(
                sorted(
                    ((c, a) for a, c in enumerate(stoich) if c > 0),
                    key=lambda ca: (-ca[0], ca[1]),
                )
            )
            partition = tuple(c for c, _ in active)
            n_comb = 1
            for c, a in active:
                n_comb *= comb(counts[a], c)
            tmpl = compile_template(partition, dmax_k, rule)
            yield k, stoich, active, tmpl, n_comb


def _collect(
    counts: Tuple[int, ...],
    schedule: Dict[int, int],
    rule: str,
):
    n_atoms = sum(counts)
    n_d = n_atoms * (n_atoms - 1) // 2

    n_p, n_mu = 1, 1  # constant orbit
    breakdown: List[dict] = []
    tasks: List[Tuple[int, Tuple[int, ...], tuple, Template, int]] = []

    for k, stoich, active, tmpl, n_comb in _iter_tasks(counts, schedule, rule):
        n_sub_p, n_sub_mu = tmpl.n_poly, tmpl.n_mu
        rows = n_comb * n_sub_mu
        n_p += n_sub_p
        n_mu += rows
        tasks.append((k, stoich, active, tmpl, n_comb))
        breakdown.append(
            {
                "k": k,
                "stoichiometry": stoich,
                "partition": tuple(c for c, _ in active),
                "n_p": n_sub_p,
                "n_comb": n_comb,
                "n_rows": rows,
            }
        )

    return n_atoms, n_d, tasks, n_p, n_mu, breakdown


def plan_global_sc_pip(
    spec: Spec,
    d_max: Optional[int] = None,
    k_max: Optional[int] = None,
    d_max_by_k: Optional[Dict[int, int]] = None,
    rule: str = "hub_sc",
) -> BuildPlan:
    """Exact O(#stoichiometries) dry-run: reports N_p, N_mu, memory of B."""
    counts, _ = normalize_spec(spec)
    schedule = _resolve_schedule(counts, d_max, k_max, d_max_by_k, rule)
    n_atoms, n_d, _, n_p, n_mu, breakdown = _collect(counts, schedule, rule)

    return BuildPlan(
        N=n_atoms,
        N_d=n_d,
        N_p=n_p,
        N_mu=n_mu,
        rule=rule,
        d_max_by_k=dict(schedule),
        estimated_B_bytes=n_mu * n_d,
        breakdown=breakdown,
    )


def _local_pair_arrays(k: int) -> Tuple[np.ndarray, np.ndarray]:
    arr = _LP_CACHE.get(k)
    if arr is None:
        pairs = triu_pairs(k)
        lp_i = np.array([u for u, _ in pairs], dtype=np.int64)
        lp_j = np.array([v for _, v in pairs], dtype=np.int64)
        arr = (lp_i, lp_j)
        _LP_CACHE[k] = arr
    return arr


@functools.lru_cache(maxsize=256)
def _combination_table(n: int, c: int) -> np.ndarray:
    """All ``c``-subsets of ``range(n)`` as ``(comb(n, c), c)`` int64 rows.

    Row order is EXACTLY that of ``itertools.combinations(range(n), c)``: the
    first index runs from 0 upwards and each value is followed by the
    ``(c - 1)``-subsets of the indices after it.  Cached tables are read-only;
    callers must never mutate them in place (additions create fresh arrays).
    """
    if c == 0:
        tab = np.zeros((1, 0), dtype=np.int64)
    else:
        parts = []
        for i in range(n - c + 1):
            tail = _combination_table(n - i - 1, c - 1) + (i + 1)
            first = np.full((tail.shape[0], 1), i, dtype=np.int64)
            parts.append(np.concatenate([first, tail], axis=1))
        tab = np.concatenate(parts) if parts else np.zeros((0, c), dtype=np.int64)
    tab.setflags(write=False)
    return tab


def _subset_table(
    active: tuple, offsets: List[int], counts: Tuple[int, ...]
) -> np.ndarray:
    """Atom subsets of one stoichiometry as ``(n_comb, k)`` int64 rows.

    Same rows in the same order as ``itertools.product`` of the per-block
    ``itertools.combinations`` (the blocks follow the order of ``active``).
    """
    table = np.zeros((1, 0), dtype=np.int64)
    for c, a in active:
        block = _combination_table(counts[a], c) + offsets[a]
        table = np.concatenate(
            [
                np.repeat(table, block.shape[0], axis=0),
                np.tile(block, (table.shape[0], 1)),
            ],
            axis=1,
        )
    return table


def _cols_table(
    k: int,
    active: tuple,
    offsets: List[int],
    counts: Tuple[int, ...],
    tri: np.ndarray,
) -> np.ndarray:
    """Global ``B`` columns of the local pairs for every atom subset.

    ``(n_comb, m)`` int64, one table per ``(k, active)`` task: the subsets
    are enumerated once and the table is reused by every orbit of the task.
    """
    atoms = _subset_table(active, offsets, counts)
    lp_i, lp_j = _local_pair_arrays(k)
    return tri[atoms[:, lp_i], atoms[:, lp_j]]


# Cap on the temporary index array used when one orbit is scattered over all
# of its atom subsets (``n_comb * orbit_size * m`` int64 entries).
_SCATTER_CHUNK = 1 << 20


def build_global_sc_pip(
    spec: Spec,
    d_max: Optional[int] = None,
    k_max: Optional[int] = None,
    d_max_by_k: Optional[Dict[int, int]] = None,
    rule: str = "hub_sc",
    max_rows: Optional[int] = 50_000_000,
) -> GlobalSCPIPBasis:
    """Build the flat ``(B, s)`` Global SC-PIP basis (Stage 3 scatter)."""
    counts, species = normalize_spec(spec)
    schedule = _resolve_schedule(counts, d_max, k_max, d_max_by_k, rule)
    n_atoms, n_d, tasks, n_p, n_mu, _ = _collect(counts, schedule, rule)

    # Overflow guards run BEFORE the max_rows budget check: an int32 metadata
    # overflow is a hard structural limit, not a tunable budget.
    if n_p > _INT32_MAX:
        raise OverflowError(f"N_p = {n_p} exceeds the int32 segment-id range")
    for _k, _stoich, _active, tmpl, n_comb in tasks:
        if tmpl.n_poly:
            max_orbit_rows = n_comb * int(tmpl.orbit_sizes.max())
            if max_orbit_rows > _INT32_MAX:
                raise OverflowError(
                    f"per-orbit row count {max_orbit_rows} exceeds the int32 "
                    "poly_n_monomials range"
                )
    if max_rows is not None and n_mu > max_rows:
        raise ValueError(
            f"N_mu = {n_mu} exceeds max_rows = {max_rows}; "
            "tighten rule/degrees or raise max_rows"
        )

    B = np.zeros((n_mu, n_d), dtype=np.uint8)
    s = np.zeros(n_mu, dtype=np.int32)
    poly_degree = np.zeros(n_p, dtype=np.uint8)
    poly_body_order = np.zeros(n_p, dtype=np.uint8)
    poly_n_monomials = np.zeros(n_p, dtype=np.int32)
    poly_n_monomials[0] = 1  # constant orbit: B[0] all-zero, degree/body 0

    # triu row-major pair -> column lookup (np.triu_indices(N, k=1) order).
    # Symmetric: a local pair (u, v) may map to global atoms in either
    # order when blocks are re-ordered by the (degree, stoich) schedule.
    iu, ju = np.triu_indices(n_atoms, k=1)
    pair_ids = np.arange(n_d)
    tri = np.zeros((n_atoms, n_atoms), dtype=np.int64)
    tri[iu, ju] = pair_ids
    tri[ju, iu] = pair_ids

    offsets = [sum(counts[:a]) for a in range(len(counts))]

    # Flatten all (task, orbit) pairs and sort ONCE by the global polynomial
    # order (degree, body_order, stoich_key, canon).  canon is only ever
    # compared within one template (same k and stoich_key), so tuple lengths
    # always match.
    records = []
    for ti, (k, stoich, active, tmpl, n_comb) in enumerate(tasks):
        for oi, canon in enumerate(tmpl.orbit_canons):
            records.append((int(tmpl.poly_degrees[oi]), k, active, canon, ti, oi))
    records.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

    row = 1
    pid = 1
    cols_cache: Dict[Tuple[int, tuple], np.ndarray] = {}
    for degree, k, active, canon, ti, oi in records:
        _, _, _, tmpl, n_comb = tasks[ti]
        orbit_size = int(tmpl.orbit_sizes[oi])
        r0 = int(tmpl.orbit_row_starts[oi])
        sub_rows = tmpl.B_sub[r0 : r0 + orbit_size]
        total_rows = n_comb * orbit_size

        # One column table per (k, active) task, shared by all of its orbits:
        # row block j holds the orbit members lifted onto subset j.
        key = (k, active)
        cols = cols_cache.get(key)
        if cols is None:
            cols = _cols_table(k, active, offsets, counts, tri)
            cols_cache[key] = cols

        s[row : row + total_rows] = pid
        block = np.arange(row, row + total_rows, dtype=np.int64).reshape(
            n_comb, orbit_size
        )
        # Scatter in slices of subsets so the temporary index array stays
        # bounded (_SCATTER_CHUNK entries); the write order is unchanged.
        per_chunk = max(1, _SCATTER_CHUNK // max(1, orbit_size * cols.shape[1]))
        for a in range(0, n_comb, per_chunk):
            b = min(a + per_chunk, n_comb)
            B[block[a:b, :, None], cols[a:b, None, :]] = sub_rows[None, :, :]
        row += total_rows

        poly_degree[pid] = degree
        poly_body_order[pid] = k
        poly_n_monomials[pid] = total_rows
        pid += 1

    if row != n_mu or pid != n_p:
        raise RuntimeError(
            f"scatter mismatch: wrote {row}/{n_mu} rows, {pid}/{n_p} polynomials"
        )

    return GlobalSCPIPBasis(
        B=B,
        s=s,
        N=n_atoms,
        N_d=n_d,
        N_p=n_p,
        N_mu=n_mu,
        stoichiometry=counts,
        species=species,
        rule=rule,
        d_max_by_k=dict(schedule),
        poly_degree=poly_degree,
        poly_body_order=poly_body_order,
        poly_n_monomials=poly_n_monomials,
    )


def build_orbit_reps(
    spec: Spec,
    d_max: Optional[int] = None,
    k_max: Optional[int] = None,
    d_max_by_k: Optional[Dict[int, int]] = None,
    rule: str = "hub_sc",
) -> OrbitRepBasis:
    """Build compact CSR orbit representatives without allocating the flat ``B`` matrix.

    Emits the exact same deterministic polynomial order ``0 .. N_p - 1`` as
    :func:`build_global_sc_pip` (constant orbit at index 0), with each orbit
    represented by its first canonical member mapped onto the first ascending
    atom subset of each active element block.  Memory scales as O(N_p) instead
    of O(N_mu * N_d), enabling 40-100+ atom molecules at arbitrary degrees.
    """
    counts, species = normalize_spec(spec)
    schedule = _resolve_schedule(counts, d_max, k_max, d_max_by_k, rule)
    n_atoms, n_d, tasks, n_p, n_mu, _ = _collect(counts, schedule, rule)

    if n_p > _INT32_MAX:
        raise OverflowError(f"N_p = {n_p} exceeds the int32 polynomial-id range")

    iu, ju = np.triu_indices(n_atoms, k=1)
    tri = np.zeros((n_atoms, n_atoms), dtype=np.int32)
    pair_ids = np.arange(n_d, dtype=np.int32)
    tri[iu, ju] = pair_ids
    tri[ju, iu] = pair_ids

    offsets = [sum(counts[:a]) for a in range(len(counts))]

    records = []
    for ti, (k, stoich, active, tmpl, n_comb) in enumerate(tasks):
        for oi, canon in enumerate(tmpl.orbit_canons):
            records.append((int(tmpl.poly_degrees[oi]), k, active, canon, ti, oi))
    records.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

    rep_offsets = np.zeros(n_p + 1, dtype=np.int32)
    orbit_lens = np.zeros(n_p, dtype=np.int64)
    poly_degree = np.zeros(n_p, dtype=np.uint8)
    poly_body_order = np.zeros(n_p, dtype=np.uint8)
    orbit_lens[0] = 1

    edge_chunks: List[np.ndarray] = []
    exp_chunks: List[np.ndarray] = []
    canon_keys: List[Tuple] = [(0, 0, (), ())]

    # First ascending atom subset per (k, active) task: [offsets[a] + 0 .. c - 1]
    first_cols_cache: Dict[Tuple[int, tuple], np.ndarray] = {}
    nnz_cursor = 0
    pid = 1
    for degree, k, active, canon, ti, oi in records:
        _, stoich, _, tmpl, n_comb = tasks[ti]
        orbit_size = int(tmpl.orbit_sizes[oi])
        r0 = int(tmpl.orbit_row_starts[oi])
        sub_row = tmpl.B_sub[r0]

        key = (k, active)
        g_cols = first_cols_cache.get(key)
        if g_cols is None:
            atoms0 = np.concatenate(
                [np.arange(offsets[a], offsets[a] + c, dtype=np.int64) for c, a in active]
            )
            lp_i, lp_j = _local_pair_arrays(k)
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

        orbit_lens[pid] = int(n_comb) * orbit_size
        poly_degree[pid] = degree
        poly_body_order[pid] = k
        canon_keys.append((degree, k, stoich, canon))
        pid += 1

    if pid != n_p or int(orbit_lens.sum()) != n_mu:
        raise RuntimeError(
            f"orbit-rep mismatch: built {pid}/{n_p} orbits, "
            f"sum(orbit_lens)={int(orbit_lens.sum())}/{n_mu}"
        )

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
        rule=rule,
        d_max_by_k=dict(schedule),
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
