"""Stage 1: integer-partition micro-cluster template compiler (SPEC 3).

A k-atom sub-cluster's local permutation group G_part = prod_r S_{n_r} depends
only on the sorted nonzero element counts -- an integer ``partition``.
Templates are keyed by ``(partition, d_max, rule)`` and cached; each template
stores the deduplicated G_part-orbits of all structurally valid monomials as
flat ``(B_sub, s_sub)`` arrays ready for the Stage-3 scatter.

Enumeration is **support-first**: legal nonzero-support edge sets are
enumerated before any degree is distributed, then positive integer
compositions are assigned onto the support.  Orbit discovery uses a
``visited`` set so each orbit costs exactly one group action.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from operator import itemgetter
from typing import Dict, Iterator, List, Tuple

import numpy as np

from .filters import (
    RULES,
    edge_atom_masks,
    pair_index,
    triu_pairs,
)

__all__ = [
    "Template",
    "compile_template",
    "min_degree",
    "positive_compositions",
]

_TEMPLATE_CACHE: Dict[Tuple[Tuple[int, ...], int, str], "Template"] = {}


@dataclass(frozen=True)
class Template:
    """Compiled micro-cluster template for one ``(partition, d_max, rule)``.

    Attributes:
        B_sub: ``(n_mu, m)`` uint8 exponent rows, sorted by orbit id then
            lexicographically within each orbit.
        s_sub: ``(n_mu,)`` int32 orbit ids ``0 .. n_p - 1`` (non-decreasing).
        poly_degrees: ``(n_p,)`` uint8 total degree of each orbit.
        orbit_sizes: ``(n_p,)`` int64 number of members per orbit.
        orbit_row_starts: ``(n_p + 1,)`` int64 row offsets into ``B_sub``.
        orbit_canons: canonical key (lexicographic min image) per orbit.
    """

    partition: Tuple[int, ...]
    d_max: int
    rule: str
    k: int
    m: int
    B_sub: np.ndarray
    s_sub: np.ndarray
    poly_degrees: np.ndarray
    orbit_sizes: np.ndarray
    orbit_row_starts: np.ndarray
    orbit_canons: Tuple[Tuple[int, ...], ...]

    @property
    def n_poly(self) -> int:
        return int(self.poly_degrees.shape[0])

    @property
    def n_mu(self) -> int:
        return int(self.B_sub.shape[0])


def min_degree(k: int, rule: str) -> int:
    """Minimal total degree of a strictly-k-body monomial under ``rule``.

    ``hub_sc`` / ``connected``: every new atom needs its own edge, so
    ``d >= k - 1``.  ``full``: every edge touches at most 2 atoms, so
    ``d >= ceil(k / 2)``.
    """
    if rule in ("hub_sc", "connected"):
        return k - 1
    return (k + 1) // 2  # full


def positive_compositions(total: int, nparts: int) -> Iterator[Tuple[int, ...]]:
    """All tuples of ``nparts`` positive ints summing to ``total`` (lex order)."""
    if nparts == 1:
        yield (total,)
        return
    for divs in itertools.combinations(range(1, total), nparts - 1):
        parts = []
        prev = 0
        for dv in divs:
            parts.append(dv - prev)
            prev = dv
        parts.append(total - prev)
        yield tuple(parts)


def _check_strict_int(value, name: str) -> int:
    """Return ``value`` as a plain int, rejecting bools and non-integers.

    ``bool`` / ``np.bool_`` and floats (even integral ones like 3.0) are
    rejected with ``ValueError`` so degrees, body orders, and partition
    counts are never silently coerced or truncated.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def compile_template(partition, d_max: int, rule: str) -> Template:
    """Compile (or fetch from cache) the template for one partition.

    ``partition`` must be a non-empty sequence of positive strict ints with
    ``sum(partition) <= 255``; ``d_max`` must be a strict int in ``[0, 255]``.
    Violations raise ``ValueError`` before any cache lookup or compilation.
    """
    if isinstance(partition, (str, bytes)) or not hasattr(partition, "__iter__"):
        raise ValueError(
            f"partition must be a sequence of positive ints, got {partition!r}"
        )
    part = tuple(_check_strict_int(n, "partition count") for n in partition)
    if not part:
        raise ValueError("partition must be a non-empty sequence of positive ints")
    if any(n < 1 for n in part):
        raise ValueError(f"partition counts must be >= 1, got {part}")
    if sum(part) > 255:
        raise ValueError(
            f"partition sum k = {sum(part)} > 255 does not fit the uint8 body order"
        )
    d_max = _check_strict_int(d_max, "d_max")
    if d_max < 0 or d_max > 255:
        raise ValueError(f"d_max must be in [0, 255], got {d_max}")
    key = (part, d_max, str(rule))
    tmpl = _TEMPLATE_CACHE.get(key)
    if tmpl is None:
        tmpl = _compile(*key)
        _TEMPLATE_CACHE[key] = tmpl
    return tmpl


def _group_sigma_tables(
    partition: Tuple[int, ...],
    k: int,
    pairs: List[Tuple[int, int]],
    pidx: Dict[Tuple[int, int], int],
) -> List[Tuple[int, ...]]:
    """Edge-scatter tables for G_part = prod_r S_{n_r} (within blocks only).

    Local atoms are assigned contiguously to partition blocks; permutations
    are taken WITHIN each block and combined as a Cartesian product (never
    across blocks, even when two blocks have equal size -- distinct blocks
    represent distinct chemical elements).

    ``sigma`` maps image positions to source positions:
    ``e_image[sigma[j]] = e[j]``.
    """
    m = len(pairs)
    blocks = []
    start = 0
    for n in partition:
        blocks.append(range(start, start + n))
        start += n

    sigmas = []
    for combo in itertools.product(*(itertools.permutations(blk) for blk in blocks)):
        g = [0] * k
        for blk, perm in zip(blocks, combo):
            for atom, new in zip(blk, perm):
                g[atom] = new
        sigma = [0] * m
        for j, (u, v) in enumerate(pairs):
            gu, gv = g[u], g[v]
            a, b = (gu, gv) if gu < gv else (gv, gu)
            sigma[pidx[(a, b)]] = j
        sigmas.append(tuple(sigma))
    return sigmas


def _adjacent_sigma_generators(
    partition: Tuple[int, ...],
    k: int,
    pairs: List[Tuple[int, int]],
    pidx: Dict[Tuple[int, int], int],
) -> List[Tuple[int, ...]]:
    """Edge-scatter tables for within-block adjacent transpositions.

    For each partition block ``[start, start + n)`` with ``n >= 2``, builds
    the ``n - 1`` adjacent transpositions ``(a, a + 1)``, which generate
    ``G_part = prod_r S_{n_r}``.  Follows the exact index convention of
    :func:`_group_sigma_tables` (``sigma[pidx[(a, b)]] = j``), so
    ``tuple(cur[t] for t in gen)`` maps an exponent vector to its image.
    """
    m = len(pairs)
    gens: List[Tuple[int, ...]] = []
    start = 0
    for n in partition:
        for pos in range(start, start + n - 1):
            g = list(range(k))
            g[pos], g[pos + 1] = g[pos + 1], g[pos]
            sigma = [0] * m
            for j, (u, v) in enumerate(pairs):
                gu, gv = g[u], g[v]
                a, b = (gu, gv) if gu < gv else (gv, gu)
                sigma[pidx[(a, b)]] = j
            gens.append(tuple(sigma))
        start += n
    return gens


def _embed(
    support: Tuple[int, ...],
    comp: Tuple[int, ...],
    m: int,
) -> Tuple[int, ...]:
    """Distribute positive composition ``comp`` onto the sorted ``support``."""
    e = [0] * m
    for edge, mult in zip(support, comp):
        e[edge] = mult
    return tuple(e)


def _candidate_monomials(
    partition: Tuple[int, ...],
    m: int,
    pidx: Dict[Tuple[int, int], int],
    emasks: List[int],
    d_min: int,
    d_max: int,
    rule: str,
    pairs: List[Tuple[int, int]],
) -> Iterator[Tuple[int, ...]]:
    """Yield every rule-passing exponent vector (deterministic order).

    hub_sc: enumerate the hub atom (spokes are mandatory support edges),
    then chord-support subsets within the remaining degree budget, then
    positive compositions onto the whole support (spokes may take
    multiplicity > 1).  Atoms of one element block are equivalent under
    G_part, so only the FIRST atom of each partition block is used as hub:
    orbit grouping in ``_compile`` then rebuilds every orbit complete, with
    the hub on any atom of that block (verified exhaustively for all
    partitions of k <= 7).

    connected / full: DFS over edge subsets with coverage pruning
    (``full``) plus a connectivity check at record time (``connected``).
    """
    k = sum(partition)
    if rule == "hub_sc":
        hub_starts: List[int] = []
        start = 0
        for n in partition:
            hub_starts.append(start)
            start += n
        for h in hub_starts:
            spokes = tuple(sorted(
                pidx[(h, u) if h < u else (u, h)] for u in range(k) if u != h
            ))
            chords = tuple(sorted(set(range(m)) - set(spokes)))
            budget = d_max - (k - 1)
            if budget < 0:
                continue
            for nc in range(min(len(chords), budget) + 1):
                for combo in itertools.combinations(chords, nc):
                    support = tuple(sorted(spokes + combo))
                    s = len(support)
                    for d in range(max(d_min, s), d_max + 1):
                        for comp in positive_compositions(d, s):
                            yield _embed(support, comp, m)
    else:
        need_conn = rule == "connected"
        for support in _covering_supports(m, k, emasks, d_max, need_conn, pairs):
            s = len(support)
            for d in range(max(d_min, s), d_max + 1):
                for comp in positive_compositions(d, s):
                    yield _embed(support, comp, m)


def _covering_supports(
    m: int,
    k: int,
    emasks: List[int],
    max_edges: int,
    need_connected: bool,
    pairs: List[Tuple[int, int]],
) -> List[Tuple[int, ...]]:
    """All edge subsets (size <= max_edges) touching every one of the k atoms.

    DFS with the prune ``uncovered_atoms > 2 * remaining_edge_budget``
    (each additional edge covers at most 2 new atoms).  When
    ``need_connected`` is True, the exact connected-component count
    ``n_comp`` is maintained incrementally with an undoable union-find:
    each added edge merges at most two components, so a subtree is pruned
    as soon as ``n_comp - 1 > remaining_edge_budget`` (connecting ``n_comp``
    components needs at least ``n_comp - 1`` more edges).  At full coverage
    ``n_comp == 1`` is exactly the connectivity predicate, so no separate
    BFS is needed at the leaf.  The emitted supports are identical (same
    tuples, same order) to the BFS-at-leaf reference: pruning only removes
    subtrees that cannot yield a connected, fully covering support.
    """
    full = (1 << k) - 1
    out: List[Tuple[int, ...]] = []
    chosen: List[int] = []

    if not need_connected:
        def rec(start: int, covered: int) -> None:
            if covered == full:
                out.append(tuple(chosen))
            if len(chosen) == max_edges:
                return
            uncovered = (full & ~covered).bit_count()
            if uncovered > 2 * (max_edges - len(chosen)):
                return
            for j in range(start, m):
                chosen.append(j)
                rec(j + 1, covered | emasks[j])
                chosen.pop()

        rec(0, 0)
        return out

    parent = list(range(k))

    def rec_conn(start: int, covered: int, n_comp: int) -> None:
        if covered == full and n_comp == 1:
            out.append(tuple(chosen))
        if len(chosen) == max_edges:
            return
        remaining = max_edges - len(chosen)
        uncovered = (full & ~covered).bit_count()
        if uncovered > 2 * remaining or n_comp - 1 > remaining:
            return
        for j in range(start, m):
            u, v = pairs[j]
            ru = u
            while parent[ru] != ru:
                ru = parent[ru]
            rv = v
            while parent[rv] != rv:
                rv = parent[rv]
            merged = ru != rv
            if merged:
                parent[rv] = ru
            chosen.append(j)
            rec_conn(j + 1, covered | emasks[j], n_comp - (1 if merged else 0))
            chosen.pop()
            if merged:
                parent[rv] = rv

    rec_conn(0, 0, k)
    return out


def _compile(partition: Tuple[int, ...], d_max: int, rule: str) -> Template:
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")

    k = sum(partition)
    pairs = triu_pairs(k)
    pidx = pair_index(k)
    m = len(pairs)
    emasks = edge_atom_masks(k, pairs)
    d_min = min_degree(k, rule)

    rows: List[Tuple[int, ...]] = []
    seg: List[int] = []
    degrees: List[int] = []
    sizes: List[int] = []
    canons: List[Tuple[int, ...]] = []

    if k >= 2 and d_max >= d_min:
        group_order = math.prod(math.factorial(n) for n in partition)

        # Orbit discovery with a visited set: candidates already inside a
        # known orbit are skipped, so each orbit costs exactly ONE group
        # action instead of one per monomial.  For large blocks
        # (|G_part| > 720), BFS over adjacent-transposition generators avoids
        # materializing the full permutation group.
        visited = set()
        orbits: List[Tuple[Tuple[int, ...], List[Tuple[int, ...]]]] = []
        if group_order <= 720:
            sigmas = _group_sigma_tables(partition, k, pairs, pidx)
            for e in _candidate_monomials(
                partition, m, pidx, emasks, d_min, d_max, rule, pairs
            ):
                if e in visited:
                    continue
                orb = {tuple(e[t] for t in sig) for sig in sigmas}
                visited.update(orb)
                orbits.append((min(orb), sorted(orb)))
        else:
            gens = _adjacent_sigma_generators(partition, k, pairs, pidx)
            gen_fns = [
                (lambda idx: (lambda x: (x[idx],)))(gen[0])
                if m == 1
                else itemgetter(*gen)
                for gen in gens
            ]
            for e in _candidate_monomials(
                partition, m, pidx, emasks, d_min, d_max, rule, pairs
            ):
                if e in visited:
                    continue
                orb = {e}
                frontier = [e]
                while frontier:
                    cur = frontier.pop()
                    for fn in gen_fns:
                        nxt = fn(cur)
                        if nxt not in orb:
                            orb.add(nxt)
                            frontier.append(nxt)
                visited.update(orb)
                orbits.append((min(orb), sorted(orb)))

        # Deterministic order: (degree, canon); members lexicographic.
        orbits.sort(key=lambda item: (sum(item[0]), item[0]))
        for pid, (canon, members) in enumerate(orbits):
            for member in members:
                rows.append(member)
                seg.append(pid)
            degrees.append(sum(canon))
            sizes.append(len(members))
            canons.append(canon)

    n_mu = len(rows)
    if n_mu:
        B_sub = np.array(rows, dtype=np.uint8).reshape(n_mu, m)
    else:
        B_sub = np.zeros((0, m), dtype=np.uint8)

    return Template(
        partition=partition,
        d_max=d_max,
        rule=rule,
        k=k,
        m=m,
        B_sub=B_sub,
        s_sub=np.array(seg, dtype=np.int32),
        poly_degrees=np.array(degrees, dtype=np.uint8),
        orbit_sizes=np.array(sizes, dtype=np.int64),
        orbit_row_starts=np.concatenate(
            ([0], np.cumsum(sizes, dtype=np.int64))
        ).astype(np.int64),
        orbit_canons=tuple(canons),
    )
