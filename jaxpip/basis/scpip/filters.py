"""Bitmask structural rules for Global SC-PIP monomial supports (SPEC 2.2).

All predicates operate on the *support* of a monomial -- the set of local
edges carrying a nonzero exponent -- and depend only on unlabeled incidence
degrees / connectivity.  They are therefore invariant under any relabeling
of the local atoms, which is what makes support-first filtering BEFORE orbit
grouping 100% exact.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

__all__ = [
    "RULES",
    "triu_pairs",
    "pair_index",
    "edge_atom_masks",
    "support_used_mask",
    "is_strict_k_body",
    "is_connected_support",
    "max_simple_degree",
    "passes_rule_support",
    "passes_rule",
]

RULES = ("hub_sc", "connected", "full")


def triu_pairs(k: int) -> List[Tuple[int, int]]:
    """Local upper-triangular pairs in row-major order (``np.triu_indices(k, k=1)``)."""
    return [(u, v) for u in range(k) for v in range(u + 1, k)]


def pair_index(k: int) -> Dict[Tuple[int, int], int]:
    """Map a local pair ``(u, v), u < v`` to its row-major edge index."""
    return {p: i for i, p in enumerate(triu_pairs(k))}


def edge_atom_masks(k: int, pairs: Sequence[Tuple[int, int]]) -> List[int]:
    """Bitmask of incident atoms for every local edge."""
    return [(1 << u) | (1 << v) for (u, v) in pairs]


def support_used_mask(support: Sequence[int], edge_masks: Sequence[int]) -> int:
    """Bitmask of atoms incident to at least one support edge."""
    mask = 0
    for e in support:
        mask |= edge_masks[e]
    return mask


def is_strict_k_body(used_mask: int, k: int) -> bool:
    """Strictly k-body: every one of the k local atoms carries a nonzero edge."""
    return used_mask == (1 << k) - 1


def _support_adjacency(
    support: Sequence[int],
    k: int,
    pairs: Sequence[Tuple[int, int]],
) -> List[int]:
    adj = [0] * k
    for e in support:
        u, v = pairs[e]
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return adj


def is_connected_support(
    support: Sequence[int],
    k: int,
    pairs: Sequence[Tuple[int, int]],
) -> bool:
    """Bitmask BFS from local atom 0 reaches all k atoms."""
    if k <= 1:
        return True
    adj = _support_adjacency(support, k, pairs)
    seen = 1
    stack = [0]
    while stack:
        u = stack.pop()
        rest = adj[u] & ~seen
        while rest:
            lsb = rest & -rest
            v = lsb.bit_length() - 1
            rest ^= lsb
            seen |= 1 << v
            stack.append(v)
    return seen == (1 << k) - 1


def max_simple_degree(
    support: Sequence[int],
    k: int,
    pairs: Sequence[Tuple[int, int]],
) -> int:
    """Largest number of distinct nonzero neighbors over all local atoms.

    Ignores edge multiplicity by construction (simple degree).
    """
    return max(d.bit_count() for d in _support_adjacency(support, k, pairs))


def passes_rule_support(
    support: Sequence[int],
    rule: str,
    k: int,
    pairs: Sequence[Tuple[int, int]],
    edge_masks: Sequence[int],
) -> bool:
    """Support-level structural predicate (SPEC 2.2 rule table)."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    if not is_strict_k_body(support_used_mask(support, edge_masks), k):
        return False
    if rule == "full":
        return True
    if rule == "connected":
        return is_connected_support(support, k, pairs)
    # hub_sc: a hub with simple degree k-1 exists; implies strict k-body and
    # connectivity by itself.
    return max_simple_degree(support, k, pairs) == k - 1


def passes_rule(e: Sequence[int], k: int, rule: str) -> bool:
    """Monomial-level predicate.

    Arguments:
        e: Exponent vector on the m = C(k, 2) local upper-triangular pairs.
        k: Number of local (active) atoms.
        rule: One of ``"hub_sc"``, ``"connected"``, ``"full"``.
    """
    pairs = triu_pairs(k)
    emasks = edge_atom_masks(k, pairs)
    support = [j for j, x in enumerate(e) if x > 0]
    return passes_rule_support(support, rule, k, pairs, emasks)
