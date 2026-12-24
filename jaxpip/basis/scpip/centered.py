"""Local centered-cluster SC-PIP basis engine (JaxPIPEMP compatible).

Builds local permutation-invariant polynomial bases for a distinguished center
atom (index ``0``, singleton block, never permuted with neighbors) surrounded
by contiguous neighbor element blocks ``cluster_counts[1:]``.  Outputs the
compact expansion arrays ``(edge_idx, orbit_ids, orbit_sizes)`` directly
consumable by ``JaxPIPEMP`` without ever materializing dense exponent matrices.

Supports:
* flexible per-body-order degree schedules ``d_max_by_k`` (where body order
  ``k = 1 + k_neighbors >= 2`` counts the center plus active neighbors),
* three structural pruning rules ``CENTERED_RULES = ("connected", "hub_sc",
  "center_hub")`` plus optional rim-chord cap ``max_chords``,
* exact dry-run planning (:func:`plan_centered_sc_pip`) prior to allocation,
* large neighbor blocks (``|G_part| > 720``) via adjacent-transposition BFS,
* bit-identical MSA orbit & member ordering with
  ``jaxpipemp.descriptor.basis.cluster_orbits_arrays`` under uniform ``d_max``
  and ``rule="connected"``.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from dataclasses import dataclass
from operator import itemgetter
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .builder import _check_body_order, _check_degree, bounded_compositions
from .filters import edge_atom_masks, pair_index, triu_pairs
from .schema import (
    _adjacent_sigma_generators,
    _check_strict_int,
    _group_sigma_tables,
    positive_compositions,
)

__all__ = [
    "CENTERED_RULES",
    "CenteredBuildPlan",
    "CenteredOrbitRepBasis",
    "CenteredSCPIPBasis",
    "normalize_centered_spec",
    "plan_centered_sc_pip",
    "build_centered_sc_pip",
    "build_centered_orbit_reps",
]

CENTERED_RULES = ("connected", "hub_sc", "center_hub")

CenteredSpec = Union[Sequence[int], str]

_INT32_MAX = 2**31 - 1
_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")

# Cap on the temporary row block used when one centered orbit is expanded and
# scattered over all of its atom subsets (bounds int32 expansion / gather RAM).
_CENTERED_CHUNK = 1 << 18  # 262_144 rows


@dataclass(frozen=True)
class CenteredBuildPlan:
    """Exact dry-run plan for a centered cluster basis (nothing allocated)."""

    n_cluster: int
    n_pairs: int
    N_p: int
    N_mu: int
    eff_degree: int
    rule: str
    max_chords: Optional[int]
    d_max_by_k: Dict[int, int]
    estimated_edge_idx_bytes: int
    breakdown: List[dict]

    def __repr__(self) -> str:
        return (
            f"CenteredBuildPlan(n_cluster={self.n_cluster}, "
            f"n_pairs={self.n_pairs}, N_p={self.N_p}, N_mu={self.N_mu}, "
            f"eff_degree={self.eff_degree}, rule={self.rule!r}, "
            f"max_chords={self.max_chords!r}, d_max_by_k={self.d_max_by_k}, "
            f"estimated_edge_idx_bytes={self.estimated_edge_idx_bytes})"
        )


@dataclass(frozen=True)
class CenteredSCPIPBasis:
    """Centered local cluster basis in compact expansion-table form.

    Attributes:
        edge_idx: ``(N_mu, eff_degree)`` int32 pair-slot table, each pair slot
            repeated by its exponent and padded with ``n_pairs``.
        orbit_ids: ``(N_mu,)`` int32 non-decreasing segment ids ``0 .. N_p-1``.
        orbit_sizes: ``(N_p,)`` int32 number of monomials per orbit.
        n_pairs: Number of cluster upper-triangular pairs ``C(n_cluster, 2)``.
        n_cluster: Total cluster atom count (center + all neighbor slots).
        N_p: Number of invariant orbits.
        N_mu: Total number of expanded monomials.
        eff_degree: Width of ``edge_idx`` (max realized monomial degree).
        cluster_counts: Normalized counts ``(1, n_1, n_2, ...)``.
        rule: Structural rule (one of :data:`CENTERED_RULES`).
        max_chords: Optional cap on rim chords (edges with neither end at 0).
        d_max_by_k: Resolved degree schedule keyed by body order ``k >= 2``.
        poly_degree: ``(N_p,)`` uint8 total degree per orbit.
        poly_body_order: ``(N_p,)`` uint8 body order ``k`` per orbit.
    """

    edge_idx: np.ndarray
    orbit_ids: np.ndarray
    orbit_sizes: np.ndarray
    n_pairs: int
    n_cluster: int
    N_p: int
    N_mu: int
    eff_degree: int
    cluster_counts: Tuple[int, ...]
    rule: str
    max_chords: Optional[int]
    d_max_by_k: Dict[int, int]
    poly_degree: np.ndarray
    poly_body_order: np.ndarray


@dataclass(frozen=True)
class CenteredOrbitRepBasis:
    """Zero-materialization CSR orbit representatives for a centered local cluster.

    Stores one canonical sparse representative per centered orbit in exact
    :func:`build_centered_sc_pip` / ``JaxPIPEMP`` MSA orbit order, without ever
    allocating the ``(N_mu, eff_degree)`` ``edge_idx`` expansion table.

    Attributes:
        rep_offsets: ``(N_p + 1,)`` int32 CSR offsets into ``rep_edges`` / ``rep_exps``.
        rep_edges: ``(nnz,)`` int32 upper-triangular cluster pair-slot indices in
            ``[0, n_pairs)`` (spokes ``(0, 1..M)`` first, then chords).
        rep_exps: ``(nnz,)`` uint8 positive exponents in ``[1, 255]``.
        orbit_sizes: ``(N_p,)`` int64 exact number of monomials per orbit.
        n_pairs: Number of cluster upper-triangular pairs ``C(n_cluster, 2)``.
        n_cluster: Total cluster atom count (center + all neighbor slots).
        N_p: Number of invariant orbits.
        N_mu: Exact total expanded monomial count ``sum(orbit_sizes)``.
        eff_degree: Maximum realized monomial degree across all orbits.
        cluster_counts: Normalized counts ``(1, n_1, n_2, ...)``.
        rule: Structural rule (one of :data:`CENTERED_RULES`).
        max_chords: Optional cap on rim chords (edges with neither end at 0).
        d_max_by_k: Resolved degree schedule keyed by body order ``k >= 2``.
        poly_degree: ``(N_p,)`` uint8 total degree per orbit.
        poly_body_order: ``(N_p,)`` uint8 body order ``k`` per orbit.
    """

    rep_offsets: np.ndarray
    rep_edges: np.ndarray
    rep_exps: np.ndarray
    orbit_sizes: np.ndarray
    n_pairs: int
    n_cluster: int
    N_p: int
    N_mu: int
    eff_degree: int
    cluster_counts: Tuple[int, ...]
    rule: str
    max_chords: Optional[int]
    d_max_by_k: Dict[int, int]
    poly_degree: np.ndarray
    poly_body_order: np.ndarray


def normalize_centered_spec(spec: CenteredSpec) -> Tuple[int, ...]:
    """Normalize a centered cluster specification to ``(1, n_1, n_2, ...)``.

    Accepts integer sequences such as ``(1, 4)`` or ``[1, 3, 0, 2]``, or
    delimited count strings such as ``"1 35 18"`` or ``"1_3_1"``.  Enforces
    that atom 0 is a singleton fixed center block (``counts[0] == 1``), all
    neighbor blocks are non-negative, and at least one neighbor is present.
    """
    if isinstance(spec, str):
        tokens = spec.replace(",", " ").replace("_", " ").split()
        if not tokens:
            raise ValueError("empty centered cluster spec")
        if not all(_INT_TOKEN_RE.match(t) for t in tokens):
            raise ValueError(
                f"centered cluster spec string must contain integers, got {spec!r}"
            )
        counts = tuple(int(t) for t in tokens)
    elif isinstance(spec, np.ndarray):
        if (
            spec.ndim != 1
            or spec.dtype == np.bool_
            or not np.issubdtype(spec.dtype, np.integer)
        ):
            raise ValueError(
                f"centered cluster array must be 1D integer, got shape={spec.shape}, dtype={spec.dtype}"
            )
        counts = tuple(int(x) for x in spec.tolist())
    elif isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            raise ValueError("empty centered cluster spec")
        if not all(
            isinstance(x, (int, np.integer)) and not isinstance(x, bool)
            for x in spec
        ):
            raise ValueError(
                f"centered cluster counts must be integers, got {spec!r}"
            )
        counts = tuple(int(x) for x in spec)
    else:
        raise TypeError(f"unsupported centered spec type: {type(spec)!r}")

    if len(counts) < 2:
        raise ValueError(
            f"centered cluster needs center plus at least one neighbor block, got {counts}"
        )
    if counts[0] != 1:
        raise ValueError(
            f"atom 0 must be a singleton center block (counts[0] == 1), got {counts}"
        )
    if any(c < 0 for c in counts[1:]):
        raise ValueError(
            f"neighbor block counts must be >= 0, got {counts}"
        )
    if sum(counts[1:]) < 1:
        raise ValueError(
            f"centered cluster needs at least one neighbor (sum(counts[1:]) >= 1), got {counts}"
        )
    return counts


def _check_max_chords(max_chords: Optional[int]) -> Optional[int]:
    if max_chords is None:
        return None
    mc = _check_strict_int(max_chords, "max_chords")
    if mc < 0:
        raise ValueError(f"max_chords must be None or >= 0, got {mc}")
    return mc


def _resolve_centered_schedule(
    counts: Tuple[int, ...],
    d_max: Optional[int],
    k_max: Optional[int],
    d_max_by_k: Optional[Dict[int, int]],
    rule: str,
) -> Dict[int, int]:
    if rule not in CENTERED_RULES:
        raise ValueError(
            f"unknown centered rule {rule!r}; expected one of {CENTERED_RULES}"
        )

    n_cluster = sum(counts)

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
        kk_max = min(n_cluster, d_max + 1)
    else:
        kk_max = min(_check_strict_int(k_max, "k_max"), n_cluster)
        if kk_max < 2:
            kk_max = 1  # empty range(2, 2)
    _check_body_order(kk_max)

    return {kk: d_max for kk in range(2, kk_max + 1)}


def _centered_supports(
    partition: Tuple[int, ...],
    k: int,
    d_max_k: int,
    rule: str,
    max_chords: Optional[int],
    pairs: List[Tuple[int, int]],
    pidx: Dict[Tuple[int, int], int],
    emasks: List[int],
) -> List[Tuple[int, ...]]:
    """Enumerate valid local edge supports on vertices ``0 .. k - 1``.

    Vertex ``0`` is the fixed center, so in row-major ``triu_pairs(k)`` order
    indices ``0 .. k - 2`` are spokes ``(0, v)`` and indices ``k - 1 .. m - 1``
    are rim chords ``(u, v)`` with ``1 <= u < v``.
    """
    m = len(pairs)
    budget = d_max_k - (k - 1)
    if budget < 0:
        return []

    if rule == "center_hub":
        # Center vertex 0 has simple degree k - 1: all k - 1 spokes are
        # mandatory, and remaining edges are strictly rim chords.
        spokes = tuple(range(k - 1))
        chords = tuple(range(k - 1, m))
        max_nc = min(len(chords), budget)
        if max_chords is not None:
            max_nc = min(max_nc, max_chords)
        supports: List[Tuple[int, ...]] = []
        for nc in range(max_nc + 1):
            for combo in itertools.combinations(chords, nc):
                supports.append(spokes + combo)
        return supports

    if rule == "hub_sc":
        # Some vertex h in {0, ..., k - 1} has simple degree k - 1.  Within
        # each neighbor block, vertices are equivalent under G_part (which
        # fixes vertex 0 and preserves chord counts), so checking vertex 0
        # plus the first vertex of each neighbor block reaches every orbit.
        hub_starts: List[int] = [0]
        start = 1
        for c in partition:
            hub_starts.append(start)
            start += c

        seen = set()
        supports = []
        for h in hub_starts:
            hub_chords = 0 if h == 0 else k - 2
            if max_chords is not None and hub_chords > max_chords:
                continue
            hub_edges = tuple(
                sorted(
                    pidx[(h, v) if h < v else (v, h)]
                    for v in range(k)
                    if v != h
                )
            )
            hub_set = set(hub_edges)
            rest = tuple(e for e in range(m) if e not in hub_set)
            for nr in range(min(len(rest), budget) + 1):
                for combo in itertools.combinations(rest, nr):
                    if max_chords is not None:
                        extra_chords = sum(1 for e in combo if e >= k - 1)
                        if hub_chords + extra_chords > max_chords:
                            continue
                    sup = tuple(sorted(hub_edges + combo))
                    if sup not in seen:
                        seen.add(sup)
                        supports.append(sup)
        return supports

    # rule == "connected": every vertex covered and reachable from center 0.
    # The exact connected-component count n_comp is maintained incrementally
    # with an undoable union-find; a subtree is pruned as soon as
    # n_comp - 1 > rem (connecting n_comp components needs >= n_comp - 1 more
    # edges).  At full coverage n_comp == 1 is exactly the connectivity
    # predicate, so no separate BFS is needed at the leaf.  Emitted supports
    # are identical (same tuples, same order) to the BFS-at-leaf reference.
    full = (1 << k) - 1
    supports = []
    chosen: List[int] = []
    parent = list(range(k))

    def search(start: int, covered: int, chords_used: int, n_comp: int) -> None:
        if covered == full and n_comp == 1:
            supports.append(tuple(chosen))
        rem = d_max_k - len(chosen)
        if rem == 0:
            return
        # Merging all components (at least 1 if chosen is non-empty, plus every
        # uncovered isolated vertex) into 1 connected graph takes at least
        # `uncovered - 1` edges from empty and `uncovered` edges once non-empty.
        uncovered = (full & ~covered).bit_count()
        need = uncovered - 1 if not chosen else uncovered
        if need > rem or n_comp - 1 > rem:
            return
        for edge in range(start, m):
            is_chord = edge >= k - 1
            if is_chord and max_chords is not None and chords_used >= max_chords:
                break  # all indices >= k - 1 are chords
            u, v = pairs[edge]
            ru = u
            while parent[ru] != ru:
                ru = parent[ru]
            rv = v
            while parent[rv] != rv:
                rv = parent[rv]
            merged = ru != rv
            if merged:
                parent[rv] = ru
            chosen.append(edge)
            search(
                edge + 1,
                covered | emasks[edge],
                chords_used + (1 if is_chord else 0),
                n_comp - (1 if merged else 0),
            )
            chosen.pop()
            if merged:
                parent[rv] = rv

    search(0, 0, 0, k)
    return supports


@functools.lru_cache(maxsize=None)
def _centered_template_orbits(
    partition: Tuple[int, ...],
    d_max_k: int,
    rule: str,
    max_chords: Optional[int],
) -> Tuple[Tuple[np.ndarray, int, int], ...]:
    """Compile and cache local orbits for one centered neighbor partition.

    Vertex ``0`` is the fixed center and vertices ``1 .. k - 1`` are grouped
    into neighbor blocks of sizes ``partition`` (``k = 1 + sum(partition)``).
    Returns ``((exponents, degree, k), ...)`` where ``exponents`` is a
    read-only ``(orbit_size, m)`` int64 array sorted in ascending local
    dense-lexicographic order.
    """
    k = 1 + sum(partition)
    if k < 2 or d_max_k < k - 1:
        return ()

    pairs = triu_pairs(k)
    pidx = pair_index(k)
    m = len(pairs)
    emasks = edge_atom_masks(k, pairs)
    supports = _centered_supports(
        partition, k, d_max_k, rule, max_chords, pairs, pidx, emasks
    )
    if not supports:
        return ()

    # Vertex 0 is its own singleton block (never permuted); neighbor blocks
    # are permuted within themselves only.
    full_partition = (1,) + partition
    group_order = math.prod(math.factorial(c) for c in partition)
    use_full_group = group_order <= 720
    if use_full_group:
        sigmas = _group_sigma_tables(full_partition, k, pairs, pidx)
    else:
        gens = _adjacent_sigma_generators(full_partition, k, pairs, pidx)
        gen_fns = [
            (lambda idx: (lambda x: (x[idx],)))(gen[0])
            if m == 1
            else itemgetter(*gen)
            for gen in gens
        ]

    orbits: List[Tuple[np.ndarray, int, int]] = []
    visited = set()
    for support in supports:
        s_len = len(support)
        for degree in range(max(k - 1, s_len), d_max_k + 1):
            for comp in positive_compositions(degree, s_len):
                mono = [0] * m
                for edge, mult in zip(support, comp):
                    mono[edge] = mult
                mono_t = tuple(mono)
                if mono_t in visited:
                    continue
                if use_full_group:
                    members = {tuple(mono_t[t] for t in sig) for sig in sigmas}
                else:
                    members = {mono_t}
                    frontier = [mono_t]
                    while frontier:
                        cur = frontier.pop()
                        for fn in gen_fns:
                            nxt = fn(cur)
                            if nxt not in members:
                                members.add(nxt)
                                frontier.append(nxt)
                visited.update(members)
                exp_arr = np.asarray(sorted(members), dtype=np.int64)
                exp_arr.setflags(write=False)
                orbits.append((exp_arr, degree, k))
    return tuple(orbits)


def _combinations(size: int, block_size: int) -> np.ndarray:
    """Every ``size``-subset of ``range(block_size)`` as ``(comb, size)`` int64."""
    if size == 1:
        return np.arange(block_size, dtype=np.int64).reshape(-1, 1)
    if size == 2:
        a, b = np.triu_indices(block_size, k=1)
        return np.stack([a, b], axis=1).astype(np.int64)
    count = math.comb(block_size, size)
    table = np.fromiter(
        itertools.chain.from_iterable(
            itertools.combinations(range(block_size), size)
        ),
        dtype=np.int64,
        count=count * size,
    )
    return table.reshape(count, size)


def _expand(
    exponents: np.ndarray, cols: np.ndarray, width: int, pad: int
) -> np.ndarray:
    """Expand one template orbit over all atom combinations into pair-slot rows.

    Returns an ``(n_comb * orbit_size, width)`` int32 array (pair indices and
    the ``pad`` sentinel are verified to fit int32 before allocation), halving
    the expansion RAM versus int64.
    """
    n_comb, m = cols.shape
    size = exponents.shape[0]
    degree = int(exponents[0].sum())
    cols = cols.astype(np.int32, copy=False)
    slots = np.broadcast_to(cols[:, None, :], (n_comb, size, m))
    counts = np.broadcast_to(exponents[None, :, :], (n_comb, size, m))
    real = np.repeat(slots.reshape(-1), counts.reshape(-1)).reshape(-1, degree)
    if width == degree:
        return real
    out = np.full((real.shape[0], width), pad, dtype=np.int32)
    out[:, :degree] = real
    return out


def _collect_centered(
    counts: Tuple[int, ...],
    schedule: Dict[int, int],
    rule: str,
    max_chords: Optional[int],
):
    n_cluster = sum(counts)
    n_pairs = n_cluster * (n_cluster - 1) // 2
    neighbor_counts = counts[1:]

    n_p = 0
    n_mu = 0
    eff_degree = 0
    tasks = []
    breakdown: List[dict] = []

    for k in sorted(schedule):
        d_max_k = schedule[k]
        k_nb = k - 1
        for stoich in bounded_compositions(neighbor_counts, k_nb):
            # Keep neighbor block index `a` strictly increasing (never reorder
            # by `-c`): this keeps `lowest` strictly increasing so the template
            # dense-lex maximum lifts directly to the global MSA orbit key.
            active = tuple((c, a) for a, c in enumerate(stoich) if c > 0)
            partition = tuple(c for c, _ in active)
            n_comb = math.prod(
                math.comb(neighbor_counts[a], c) for c, a in active
            )
            orbits = _centered_template_orbits(
                partition, d_max_k, rule, max_chords
            )
            n_sub_p = len(orbits)
            n_sub_mu = sum(int(exp.shape[0]) for exp, _, _ in orbits)
            rows = n_comb * n_sub_mu
            n_p += n_sub_p
            n_mu += rows
            if orbits:
                max_deg = max(deg for _, deg, _ in orbits)
                if max_deg > eff_degree:
                    eff_degree = max_deg
            tasks.append((k, stoich, active, n_comb, orbits))
            breakdown.append(
                {
                    "k": k,
                    "stoichiometry": stoich,
                    "partition": partition,
                    "n_p": n_sub_p,
                    "n_comb": n_comb,
                    "n_rows": rows,
                }
            )

    return n_cluster, n_pairs, tasks, n_p, n_mu, eff_degree, breakdown


def plan_centered_sc_pip(
    spec: CenteredSpec,
    *,
    d_max: Optional[int] = None,
    k_max: Optional[int] = None,
    d_max_by_k: Optional[Dict[int, int]] = None,
    rule: str = "connected",
    max_chords: Optional[int] = None,
) -> CenteredBuildPlan:
    """Exact dry-run planner for a centered local cluster basis (no allocation)."""
    counts = normalize_centered_spec(spec)
    mc = _check_max_chords(max_chords)
    schedule = _resolve_centered_schedule(counts, d_max, k_max, d_max_by_k, rule)
    n_cluster, n_pairs, _, n_p, n_mu, eff_degree, breakdown = _collect_centered(
        counts, schedule, rule, mc
    )
    return CenteredBuildPlan(
        n_cluster=n_cluster,
        n_pairs=n_pairs,
        N_p=n_p,
        N_mu=n_mu,
        eff_degree=eff_degree,
        rule=rule,
        max_chords=mc,
        d_max_by_k=dict(schedule),
        estimated_edge_idx_bytes=n_mu * eff_degree * 4,
        breakdown=breakdown,
    )


def build_centered_sc_pip(
    spec: CenteredSpec,
    *,
    d_max: Optional[int] = None,
    k_max: Optional[int] = None,
    d_max_by_k: Optional[Dict[int, int]] = None,
    rule: str = "connected",
    max_chords: Optional[int] = None,
    budget: Optional[int] = 500_000,
) -> CenteredSCPIPBasis:
    """Build compact centered-cluster expansion arrays ``(edge_idx, orbit_ids, orbit_sizes)``."""
    counts = normalize_centered_spec(spec)
    mc = _check_max_chords(max_chords)
    schedule = _resolve_centered_schedule(counts, d_max, k_max, d_max_by_k, rule)
    n_cluster, n_pairs, tasks, n_p, n_mu, eff_degree, _ = _collect_centered(
        counts, schedule, rule, mc
    )

    if n_mu == 0:
        raise ValueError(
            "centered basis is empty (N_mu == 0); increase degree or relax pruning"
        )
    # Overflow guards run BEFORE the budget check: int32 metadata / sentinel
    # overflows are hard structural limits, not a tunable budget.
    if n_p > _INT32_MAX:
        raise OverflowError(f"N_p = {n_p} exceeds the int32 orbit-id range")
    if n_pairs > _INT32_MAX:
        raise OverflowError(
            f"n_pairs = {n_pairs} exceeds the int32 padding-sentinel range"
        )
    for _k, _stoich, _active, n_comb, orbits in tasks:
        if orbits:
            max_orbit_rows = n_comb * max(int(exp.shape[0]) for exp, _, _ in orbits)
            if max_orbit_rows > _INT32_MAX:
                raise OverflowError(
                    f"per-orbit row count {max_orbit_rows} exceeds the int32 "
                    "orbit_sizes range"
                )
    if budget is not None and n_mu > budget:
        raise ValueError(
            f"N_mu = {n_mu} exceeds budget = {budget}; "
            "tighten rule/degrees/max_chords or raise budget"
        )

    neighbor_counts = counts[1:]
    iu, ju = np.triu_indices(n_cluster, k=1)
    tri = np.zeros((n_cluster, n_cluster), dtype=np.int64)
    tri[iu, ju] = np.arange(n_pairs, dtype=np.int64)
    tri[ju, iu] = tri[iu, ju]
    offsets = np.concatenate([[0], np.cumsum(neighbor_counts, dtype=np.int64)])

    # 1. Collect all (task, template orbit) records with exact MSA sort keys.
    lp_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    records = []
    for k, _stoich, active, n_comb, orbits in tasks:
        if not orbits:
            continue
        uv = lp_cache.get(k)
        if uv is None:
            u_arr, v_arr = np.triu_indices(k, k=1)
            uv = (u_arr.astype(np.int64), v_arr.astype(np.int64))
            lp_cache[k] = uv
        u, v = uv
        lowest = np.concatenate(
            [[0]]
            + [1 + offsets[a] + np.arange(c, dtype=np.int64) for c, a in active]
        )
        key_slots = tri[lowest[u], lowest[v]]
        for exponents, degree, body_k in orbits:
            last = exponents[-1]
            key_vector = np.sort(np.repeat(key_slots, last))
            records.append(
                (
                    int(degree),
                    -int(np.count_nonzero(last)),
                    tuple(-int(s) for s in key_vector),
                    body_k,
                    active,
                    n_comb,
                    exponents,
                )
            )
    records.sort(key=lambda rec: rec[:3])

    # 2. Allocate and scatter one orbit at a time in MSA order.
    edge_idx = np.full((n_mu, eff_degree), n_pairs, dtype=np.int32)
    orbit_ids = np.empty(n_mu, dtype=np.int32)
    orbit_sizes = np.empty(n_p, dtype=np.int32)
    poly_degree = np.empty(n_p, dtype=np.uint8)
    poly_body_order = np.empty(n_p, dtype=np.uint8)

    cols_cache: Dict[tuple, np.ndarray] = {}
    row = 0
    for pid, (degree, _, _, body_k, active, n_comb, exponents) in enumerate(
        records
    ):
        cols = cols_cache.get(active)
        if cols is None:
            u, v = lp_cache[body_k]
            tables = [_combinations(c, neighbor_counts[a]) for c, a in active]
            atoms = tables[0]
            for table in tables[1:]:
                atoms = np.concatenate(
                    [
                        np.repeat(atoms, table.shape[0], axis=0),
                        np.tile(table, (atoms.shape[0], 1)),
                    ],
                    axis=1,
                )
            col_offsets = np.concatenate(
                [np.full(c, 1 + offsets[a], dtype=np.int64) for c, a in active]
            )
            atoms_global = np.concatenate(
                [
                    np.zeros((atoms.shape[0], 1), dtype=np.int64),
                    col_offsets + atoms,
                ],
                axis=1,
            )
            cols = tri[atoms_global[:, u], atoms_global[:, v]]
            cols_cache[active] = cols

        size = int(exponents.shape[0])
        total = n_comb * size
        # Fill the row-sorted pair-slot table in bounded chunks so the int32
        # expansion temporary never exceeds _CENTERED_CHUNK rows (at minimum
        # one subset's orbit members).  Row j*size + t is member t of subset j,
        # exactly the order of the unchunked _expand over all subsets.
        ordered = np.empty((total, eff_degree), dtype=np.int32)
        per_chunk = max(1, _CENTERED_CHUNK // max(1, size))
        for a in range(0, n_comb, per_chunk):
            b = min(a + per_chunk, n_comb)
            block = _expand(exponents, cols[a:b], eff_degree, n_pairs)
            block.sort(axis=1)
            ordered[a * size : b * size] = block
        # Global descending lexicographic row order via int32 negated keys
        # (last key is primary): descending column 0, then column 1, ...
        # Matches the int64-key reference; equal rows are interchangeable.
        keys = [-ordered[:, col] for col in range(eff_degree - 1, -1, -1)]
        order = np.lexsort(tuple(keys))
        del keys
        for a in range(0, total, _CENTERED_CHUNK):
            b = min(a + _CENTERED_CHUNK, total)
            edge_idx[row + a : row + b] = ordered[order[a:b]]
        orbit_ids[row : row + total] = pid
        orbit_sizes[pid] = total
        poly_degree[pid] = degree
        poly_body_order[pid] = body_k
        row += total

    if row != n_mu or len(records) != n_p:
        raise RuntimeError(
            f"centered scatter mismatch: wrote {row}/{n_mu} rows, "
            f"{len(records)}/{n_p} orbits"
        )

    return CenteredSCPIPBasis(
        edge_idx=edge_idx,
        orbit_ids=orbit_ids,
        orbit_sizes=orbit_sizes,
        n_pairs=n_pairs,
        n_cluster=n_cluster,
        N_p=n_p,
        N_mu=n_mu,
        eff_degree=eff_degree,
        cluster_counts=counts,
        rule=rule,
        max_chords=mc,
        d_max_by_k=dict(schedule),
        poly_degree=poly_degree,
        poly_body_order=poly_body_order,
    )


def build_centered_orbit_reps(
    spec: CenteredSpec,
    *,
    d_max: Optional[int] = None,
    k_max: Optional[int] = None,
    d_max_by_k: Optional[Dict[int, int]] = None,
    rule: str = "connected",
    max_chords: Optional[int] = None,
) -> CenteredOrbitRepBasis:
    """Build zero-materialization CSR orbit representatives for a centered cluster.

    Bypasses ``edge_idx`` expansion completely (no monomial budget limit) while
    preserving exact :func:`build_centered_sc_pip` / ``JaxPIPEMP`` orbit order
    and exact ``int64`` orbit sizes.
    """
    counts = normalize_centered_spec(spec)
    mc = _check_max_chords(max_chords)
    schedule = _resolve_centered_schedule(counts, d_max, k_max, d_max_by_k, rule)
    n_cluster, n_pairs, tasks, n_p, n_mu, eff_degree, _ = _collect_centered(
        counts, schedule, rule, mc
    )

    if n_mu == 0:
        raise ValueError(
            "centered basis is empty (N_mu == 0); increase degree or relax pruning"
        )
    if n_p > _INT32_MAX:
        raise OverflowError(f"N_p = {n_p} exceeds the int32 orbit-id range")
    if n_pairs > _INT32_MAX:
        raise OverflowError(
            f"n_pairs = {n_pairs} exceeds the int32 pair-slot range"
        )

    neighbor_counts = counts[1:]
    iu, ju = np.triu_indices(n_cluster, k=1)
    tri = np.zeros((n_cluster, n_cluster), dtype=np.int64)
    tri[iu, ju] = np.arange(n_pairs, dtype=np.int64)
    tri[ju, iu] = tri[iu, ju]
    offsets = np.concatenate([[0], np.cumsum(neighbor_counts, dtype=np.int64)])

    lp_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    records = []
    for k, _stoich, active, n_comb, orbits in tasks:
        if not orbits:
            continue
        uv = lp_cache.get(k)
        if uv is None:
            u_arr, v_arr = np.triu_indices(k, k=1)
            uv = (u_arr.astype(np.int64), v_arr.astype(np.int64))
            lp_cache[k] = uv
        u, v = uv
        lowest = np.concatenate(
            [[0]]
            + [1 + offsets[a] + np.arange(c, dtype=np.int64) for c, a in active]
        )
        key_slots = tri[lowest[u], lowest[v]]
        for exponents, degree, body_k in orbits:
            last = exponents[-1]
            key_vector = np.sort(np.repeat(key_slots, last))
            nz = np.flatnonzero(last)
            e_slots = key_slots[nz]
            e_vals = last[nz]
            ord_e = np.argsort(e_slots)
            records.append(
                (
                    int(degree),
                    -int(nz.size),
                    tuple(-int(s) for s in key_vector),
                    int(body_k),
                    int(n_comb) * int(exponents.shape[0]),
                    e_slots[ord_e].astype(np.int32),
                    e_vals[ord_e].astype(np.uint8),
                )
            )
    records.sort(key=lambda rec: rec[:3])

    rep_offsets = np.empty(n_p + 1, dtype=np.int32)
    rep_offsets[0] = 0
    orbit_sizes = np.empty(n_p, dtype=np.int64)
    poly_degree = np.empty(n_p, dtype=np.uint8)
    poly_body_order = np.empty(n_p, dtype=np.uint8)
    edges_parts: List[np.ndarray] = []
    exps_parts: List[np.ndarray] = []

    cursor = 0
    for pid, (degree, _, _, body_k, orb_size, e_slots, e_vals) in enumerate(records):
        nnz_i = int(e_slots.size)
        cursor += nnz_i
        rep_offsets[pid + 1] = cursor
        orbit_sizes[pid] = orb_size
        poly_degree[pid] = degree
        poly_body_order[pid] = body_k
        edges_parts.append(e_slots)
        exps_parts.append(e_vals)

    rep_edges = (
        np.concatenate(edges_parts) if edges_parts else np.zeros(0, dtype=np.int32)
    )
    rep_exps = (
        np.concatenate(exps_parts) if exps_parts else np.zeros(0, dtype=np.uint8)
    )

    return CenteredOrbitRepBasis(
        rep_offsets=rep_offsets,
        rep_edges=rep_edges,
        rep_exps=rep_exps,
        orbit_sizes=orbit_sizes,
        n_pairs=n_pairs,
        n_cluster=n_cluster,
        N_p=n_p,
        N_mu=n_mu,
        eff_degree=eff_degree,
        cluster_counts=counts,
        rule=rule,
        max_chords=mc,
        d_max_by_k=dict(schedule),
        poly_degree=poly_degree,
        poly_body_order=poly_body_order,
    )
