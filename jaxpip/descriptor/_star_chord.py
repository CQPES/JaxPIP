"""Hub-Spoke-Chord O(N^3) algebraic contraction compiler for irreducible orbits.

Irreducible orbits are rewritten from generic ``(B, s)`` into exact closed-form
batched tensor contractions over atom equivalence blocks using three composable
mechanisms:

1. **Hub-Spoke Stars**: arbitrary-arity 1-hub stars over spoke power sums
   ``S[p, c, h] = sum_{u in B_c} Yp[h, u]`` via exact same-block leaf
   recurrences.
2. **Directed Cavity Bridges, Two-Hop Arms, and Chord Cores**: non-backtracking
   directed cavity stars ``E^(L)_{u -> v}`` (excluding the neighbor ``v`` and
   enforcing distinctness among leaves locally) paired with two-path chord
   matrices ``T[p, q, c][i, l] = sum_{j in B_c} Yp[i, j] * Yq[l, j]`` and
   recursive wing-leaf cycle corrections.
3. **Incremental Ring-Product Closure**: multi-component orbits are expressed
   through sequential exact injective ring products ``p_A * p_B - overlaps``
   anchored on the connected contractions above.

Every candidate orbit is verified against its exact flat monomial sum on two
independent FP64 points (``rtol <= 1e-13``) plus a dtype-aware cancellation
guard before acceptance; anything unsupported or rejected falls back seamlessly
via ``rem_slots`` and ``stitch_perm``.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Classic 6 connected <=4-atom families (preserved for fast path & reporting)
FAMILY_NAMES = {
    (2, 1, (1, 1)): "k2_e1",
    (3, 2, (1, 1, 2)): "k3_e2",
    (3, 3, (2, 2, 2)): "k3_e3",
    (4, 3, (1, 1, 1, 3)): "k4_e3",
    (4, 4, (1, 2, 2, 3)): "k4_e4",
    (4, 5, (2, 2, 3, 3)): "k4_e5",
}

# Relative tolerance of the mandatory compile-time FP64 identity check.
VERIFY_RTOL = 1e-13
_MAX_SAMPLE_ROWS = 1024
_MAX_EXT_VERTS = 8
_MAX_RING_COMPS = 4
_FP32_MAX_COND = 64.0
_FP64_MAX_COND = 2000.0
# Tiny permutation orbits cannot amortize contraction setup and a dense readout.
_STAR_CHORD_MIN_AVG_ORBIT = 32
_STAR_CHORD_MAX_READOUT_FACTOR = 8


def _star_chord_compression_is_profitable(m_irr: int, n_irr: int) -> bool:
    """Cheap pre-compile rejection based on average permutation compression."""
    return n_irr > 0 and m_irr >= _STAR_CHORD_MIN_AVG_ORBIT * n_irr


def _star_chord_readout_is_profitable(
    n_feat: int, n_out: int, saved_monos: int, max_irr_deg: int
) -> bool:
    """Bound dense readout work against the saved flat monomial-factor work."""
    if n_out <= 0 or saved_monos <= 0 or max_irr_deg <= 0:
        return False
    return n_feat * n_out <= _STAR_CHORD_MAX_READOUT_FACTOR * saved_monos * max_irr_deg



def _pair_layout(n_atoms: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(tri, pair_idx)``.

    ``tri[u, v]`` is the flat column of the pair ``(u, v)`` (-1 on the
    diagonal).  ``pair_idx`` is ``tri + 1`` with an exact 0 on the diagonal,
    so indexing a leading-zero-padded ``y`` gives an exact 0.0 there.
    """
    iu, ju = np.triu_indices(n_atoms, k=1)
    tri = np.full((n_atoms, n_atoms), -1, dtype=np.int32)
    tri[iu, ju] = np.arange(iu.size, dtype=np.int32)
    tri[ju, iu] = tri[iu, ju]
    pair_idx = tri + 1
    np.fill_diagonal(pair_idx, 0)
    return tri, pair_idx


def _column_swap(tri: np.ndarray, u: int, v: int) -> np.ndarray:
    """Column permutation ``sigma`` such that ``e[sigma]`` is ``e`` with ``u <-> v``."""
    n_atoms = int(tri.shape[0])
    others = np.flatnonzero((np.arange(n_atoms) != u) & (np.arange(n_atoms) != v))
    cu = tri[u, others]
    cv = tri[v, others]
    sigma = np.arange(tri.max() + 1, dtype=np.int32)
    sigma[cu] = cv
    sigma[cv] = cu
    return sigma


def _infer_atom_blocks(
    flat_u8: np.ndarray, orbit_len: np.ndarray, tri: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition the atoms into equivalence blocks ``B_0, ..., B_{E-1}``.

    Swapping ``u <-> v`` induces an involution ``sigma`` on the pair columns.
    ``u`` and ``v`` share a block only if ``sigma`` preserves the exact column
    classes of ``(C1; C2)`` -- the per-orbit sums of ``e`` and ``e**2`` -- and
    maps every sampled orbit into itself.  All arithmetic is integer, so the
    test is exact.  It is only a filter: a block that is too coarse cannot
    yield a wrong value, because every compiled orbit is verified numerically
    against its flat monomial sum afterwards (it would simply be rejected).
    """
    n_orbits = int(orbit_len.size)
    n_atoms = int(tri.shape[0])
    num_dist = int(flat_u8.shape[1])
    offsets = np.zeros(n_orbits + 1, dtype=np.int64)
    np.cumsum(orbit_len, out=offsets[1:])
    starts = offsets[:-1]

    # C1 over the complete basis: (P, D) column exponent sums per orbit.
    c1 = np.add.reduceat(flat_u8, starts, axis=0, dtype=np.int64)
    stack = c1.T  # (D, P)

    # A bounded sample of small orbits adds the squared-exponent moments.
    picked: List[int] = []
    used = 0
    for k in np.argsort(orbit_len, kind="stable").tolist():
        length = int(offsets[k + 1] - offsets[k])
        if length <= _MAX_SAMPLE_ROWS and used + length <= _MAX_SAMPLE_ROWS:
            picked.append(k)
            used += length
    rows = None
    if picked:
        rows = np.concatenate([flat_u8[offsets[k] : offsets[k + 1]] for k in picked])
        row_orb = np.concatenate(
            [
                np.full(int(offsets[k + 1] - offsets[k]), i, dtype=np.int64)
                for i, k in enumerate(picked)
            ]
        )
        seg_starts = np.flatnonzero(
            np.concatenate([[True], row_orb[1:] != row_orb[:-1]])
        )
        exps = rows.astype(np.int64)
        stack = np.concatenate(
            [
                stack,
                np.add.reduceat(exps, seg_starts, axis=0).T,
                np.add.reduceat(exps * exps, seg_starts, axis=0).T,
            ],
            axis=1,
        )

    # Exact equivalence classes of the stacked columns.
    _, col_cls = np.unique(stack, axis=0, return_inverse=True)
    col_cls = np.ascontiguousarray(col_cls)

    rows_i64 = rows.astype(np.int64) if rows is not None else None
    if rows is not None:
        max_row_deg = int(rows.sum(axis=1).max()) if rows.size else 1
        hv = np.random.default_rng(0x5C12C0D).integers(
            1, max(2, (1 << 61) // max(1, max_row_deg + 1)), size=num_dist, dtype=np.int64
        )
        row_hashes = rows_i64 @ hv
        gather_ord = np.argsort(row_hashes, kind="stable")
        hash_sorted = row_hashes[gather_ord]
        rows_sorted = rows[gather_ord]
        orb_sorted = row_orb[gather_ord]

    def swap_keeps_orbits(u: int, v: int) -> bool:
        sigma = _column_swap(tri, u, v)
        if not np.array_equal(col_cls[sigma], col_cls):
            return False
        if rows is None:
            return True
        perm_hash = rows_i64 @ hv[sigma]
        pos = np.clip(np.searchsorted(hash_sorted, perm_hash), 0, hash_sorted.size - 1)
        hit = hash_sorted[pos] == perm_hash
        if not np.all(hit):
            return False
        return bool(
            np.all(orb_sorted[pos] == row_orb)
            and np.array_equal(rows_sorted[pos], rows[:, sigma])
        )

    block_of = np.empty(n_atoms, dtype=np.int32)
    reps: List[int] = []
    for v in range(n_atoms):
        for u in reps:
            if swap_keeps_orbits(u, v):
                block_of[v] = block_of[u]
                break
        else:
            block_of[v] = len(reps)
            reps.append(v)
    block_sizes = np.bincount(block_of, minlength=len(reps)).astype(np.int64)
    return block_of, block_sizes


def _classify_orbit(
    e0: np.ndarray,
    orb_len: int,
    iu: np.ndarray,
    ju: np.ndarray,
    block_of: np.ndarray,
    block_sizes: np.ndarray,
) -> Optional[Tuple[str, Any, Any, float, int]]:
    """Classify the orbit whose first monomial is ``e0`` into one of the six
    classic <=4-atom Hub-Spoke-Chord families.

    Returns ``(family, hub_spec_or_None, pair_spec_or_None, 1 / |Aut|, max_power)``
    or ``None`` when the orbit is not one of the six classic families or fails
    the necessary completeness check ``orbit_len * |Aut| == number of tuples``.
    """
    nz = np.flatnonzero(e0)
    i_nz = iu[nz]
    j_nz = ju[nz]
    verts = sorted(set(i_nz.tolist()) | set(j_nz.tolist()))
    k = len(verts)
    if k < 2 or k > 4:
        return None
    pos = {v: i for i, v in enumerate(verts)}
    a_mat = [[0] * k for _ in range(k)]
    for t, i, j in zip(nz.tolist(), i_nz.tolist(), j_nz.tolist()):
        a_mat[pos[i]][pos[j]] = a_mat[pos[j]][pos[i]] = int(e0[t])
    blocks = [int(block_of[v]) for v in verts]
    key = (k, int(nz.size), tuple(sorted(sum(1 for x in row if x) for row in a_mat)))
    if key not in FAMILY_NAMES:
        return None

    n_aut = 0
    for perm in itertools.permutations(range(k)):
        if all(blocks[perm[i]] == blocks[i] for i in range(k)) and all(
            a_mat[perm[i]][perm[j]] == a_mat[i][j] for i in range(k) for j in range(k)
        ):
            n_aut += 1

    n_tuples = 1
    for c in sorted(set(blocks)):
        m_c = blocks.count(c)
        n_tuples *= int(np.prod(np.arange(block_sizes[c] - m_c + 1, block_sizes[c] + 1)))
    if orb_len * n_aut != n_tuples:
        return None

    def spoke(v: int, w: int) -> Tuple[int, int]:
        return (a_mat[pos[v]][pos[w]], blocks[pos[w]])

    def wing(u0: int, u1: int, w: int) -> Tuple[int, int, int]:
        return (a_mat[pos[u0]][pos[w]], a_mat[pos[u1]][pos[w]], blocks[pos[w]])

    def by_deg(d: int) -> List[int]:
        return [v for v in verts if sum(1 for x in a_mat[pos[v]] if x) == d]

    hub_spec = None
    pair_spec = None
    if key == (2, 1, (1, 1)):
        v0, v1 = verts
        hub_spec = (blocks[0], [(1, (spoke(v0, v1),))])
    elif key == (3, 2, (1, 1, 2)):
        (h,) = by_deg(2)
        l1, l2 = by_deg(1)
        s1, s2 = spoke(h, l1), spoke(h, l2)
        terms = [(1, (s1, s2))]
        if s1[1] == s2[1]:
            terms.append((-1, ((s1[0] + s2[0], s1[1]),)))
        hub_spec = (blocks[pos[h]], terms)
    elif key == (4, 3, (1, 1, 1, 3)):
        (h,) = by_deg(3)
        l1, l2, l3 = by_deg(1)
        s1, s2, s3 = spoke(h, l1), spoke(h, l2), spoke(h, l3)
        terms = [(1, (s1, s2, s3))]
        if s1[1] == s2[1]:
            terms.append((-1, ((s1[0] + s2[0], s1[1]), s3)))
        if s1[1] == s3[1]:
            terms.append((-1, ((s1[0] + s3[0], s1[1]), s2)))
        if s2[1] == s3[1]:
            terms.append((-1, (s1, (s2[0] + s3[0], s2[1]))))
        if s1[1] == s2[1] == s3[1]:
            terms.append((2, ((s1[0] + s2[0] + s3[0], s1[1]),)))
        hub_spec = (blocks[pos[h]], terms)
    elif key == (3, 3, (2, 2, 2)):
        best = None
        for w in verts:
            rest = [v for v in verts if v != w]
            for u0, u1 in (rest, rest[::-1]):
                cand = (
                    a_mat[pos[u0]][pos[u1]],
                    blocks[pos[w]],
                    wing(u0, u1, w),
                    blocks[pos[u0]],
                    blocks[pos[u1]],
                    u0,
                    u1,
                )
                if best is None or cand < best:
                    best = cand
        a_e, _, wg, c0, c1, _, _ = best
        pair_spec = (c0, c1, [(1, (a_e, wg, None, None))])
    elif key == (4, 4, (1, 2, 2, 3)):
        (h,) = by_deg(3)
        (leaf,) = by_deg(1)
        x, y = by_deg(2)
        cands = []
        for v1, v2 in ((x, y), (y, x)):
            cands.append((spoke(h, v1), spoke(h, v2), spoke(v1, v2), v1, v2))
        _, _, _, v1, v2 = min(cands)
        (a, _), (b, _), (c, _) = spoke(h, v1), spoke(h, v2), spoke(v1, v2)
        (d, c_leaf) = spoke(h, leaf)
        wg = wing(h, v1, v2)
        c1, c2 = blocks[pos[v1]], blocks[pos[v2]]
        terms = [(1, (a, wg, (d, c_leaf), None))]
        if c_leaf == c1:
            terms.append((-1, (a + d, wg, None, None)))
        if c_leaf == c2:
            terms.append((-1, (a, (b + d, c, c2), None, None)))
        pair_spec = (blocks[pos[h]], c1, terms)
    else:  # (4, 5, (2, 2, 3, 3))
        b0, b1 = by_deg(3)
        w0, w1 = by_deg(2)
        cands = []
        for u0, u1 in ((b0, b1), (b1, b0)):
            cands.append((wing(u0, u1, w0), wing(u0, u1, w1), u0, u1))
        wg0, wg1, u0, u1 = min(cands)
        a_e = a_mat[pos[u0]][pos[u1]]
        terms = [(1, (a_e, wg0, None, wg1))]
        if wg0[2] == wg1[2]:
            terms.append(
                (-1, (a_e, (wg0[0] + wg1[0], wg0[1] + wg1[1], wg0[2]), None, None))
            )
        pair_spec = (blocks[pos[u0]], blocks[pos[u1]], terms)

    max_power = 0
    if hub_spec is not None:
        for _, factors in hub_spec[1]:
            for f in factors:
                max_power = max(max_power, f[0])
    if pair_spec is not None:
        for _, factors in pair_spec[2]:
            max_power = max(max_power, factors[0])
            for w in (factors[1], factors[3]):
                if w is not None:
                    max_power = max(max_power, w[0], w[1])
            if factors[2] is not None:
                max_power = max(max_power, factors[2][0])
    return FAMILY_NAMES[key], hub_spec, pair_spec, 1.0 / n_aut, max_power


# ---------------------------------------------------------------------------
# Extended Cavity Hub-Spoke-Chord + Incremental Ring Symbolic Compiler
# ---------------------------------------------------------------------------


def _aut_count(adj: List[Dict[int, int]], blocks: Tuple[int, ...]) -> int:
    k = len(blocks)
    a_mat = [[0] * k for _ in range(k)]
    for u in range(k):
        for v, w in adj[u].items():
            a_mat[u][v] = w
    sigs = [(blocks[u], len(adj[u]), tuple(sorted(adj[u].values()))) for u in range(k)]
    by_sig: Dict[tuple, List[int]] = defaultdict(list)
    for u, s in enumerate(sigs):
        by_sig[s].append(u)
    order = sorted(range(k), key=lambda u: len(by_sig[sigs[u]]))
    mapped = [-1] * k
    used = [False] * k
    n_aut = 0

    def bt(idx: int) -> None:
        nonlocal n_aut
        if idx == k:
            n_aut += 1
            return
        v = order[idx]
        for u in by_sig[sigs[v]]:
            if used[u]:
                continue
            ok = True
            for pi in range(idx):
                pv = order[pi]
                if a_mat[v][pv] != a_mat[u][mapped[pv]]:
                    ok = False
                    break
            if ok:
                mapped[v] = u
                used[u] = True
                bt(idx + 1)
                used[u] = False

    bt(0)
    return n_aut


def _canon_pattern(adj: List[Dict[int, int]], blocks: Tuple[int, ...]) -> tuple:
    """Canonical key for a small atom-pair adjacency pattern (k <= 8)."""
    k = len(blocks)
    a_mat = [[0] * k for _ in range(k)]
    for u in range(k):
        for v, w in adj[u].items():
            a_mat[u][v] = w
    sig: List[Any] = [
        (blocks[u], len(adj[u]), tuple(sorted(adj[u].values()))) for u in range(k)
    ]
    for _ in range(2):
        sig = [
            (sig[u], tuple(sorted((w, sig[v]) for v, w in adj[u].items())))
            for u in range(k)
        ]
    classes: Dict[Any, List[int]] = defaultdict(list)
    for u, s in enumerate(sig):
        classes[s].append(u)
    ordered_classes = [classes[s] for s in sorted(classes)]

    best = None
    perm: List[int] = []

    def bt(ci: int) -> None:
        nonlocal best
        if ci == len(ordered_classes):
            blks = tuple(blocks[u] for u in perm)
            edges = tuple(
                a_mat[perm[i]][perm[j]] for i in range(k) for j in range(i + 1, k)
            )
            cand = (k, blks, edges)
            if best is None or cand < best:
                best = cand
            return
        cls = ordered_classes[ci]
        if len(cls) == 1:
            perm.append(cls[0])
            bt(ci + 1)
            perm.pop()
            return
        for p in itertools.permutations(cls):
            perm.extend(p)
            bt(ci + 1)
            del perm[-len(cls) :]

    bt(0)
    return best


def _split_components(
    adj: List[Dict[int, int]], blocks: Tuple[int, ...]
) -> List[Tuple[List[Dict[int, int]], Tuple[int, ...]]]:
    k = len(blocks)
    seen = [False] * k
    comps = []
    for s in range(k):
        if seen[s]:
            continue
        st = [s]
        seen[s] = True
        nodes = []
        while st:
            x = st.pop()
            nodes.append(x)
            for y in adj[x]:
                if not seen[y]:
                    seen[y] = True
                    st.append(y)
        pos = {x: i for i, x in enumerate(nodes)}
        cadj = [{pos[y]: w for y, w in adj[x].items()} for x in nodes]
        cblk = tuple(blocks[x] for x in nodes)
        comps.append((cadj, cblk))
    return comps


def _match_1hub_star(
    adj: List[Dict[int, int]], blocks: Tuple[int, ...]
) -> Optional[Tuple[int, Tuple[Tuple[int, int], ...]]]:
    k = len(blocks)
    if k == 2 and len(adj[0]) == 1:
        c0, c1, w = blocks[0], blocks[1], adj[0][1]
        if c0 <= c1:
            return (c0, ((w, c1),))
        return (c1, ((w, c0),))
    degs = [len(adj[u]) for u in range(k)]
    if degs.count(k - 1) == 1 and degs.count(1) == k - 1:
        h = degs.index(k - 1)
        leaves = tuple(sorted((adj[h][v], blocks[v]) for v in adj[h]))
        return (blocks[h], leaves)
    return None


def _match_2hub_cavity(
    adj: List[Dict[int, int]], blocks: Tuple[int, ...]
) -> Optional[Tuple[int, int, int, tuple, tuple, tuple]]:
    """Match a connected pair of hubs ``(u, v)`` whose remaining atoms split into
    leaves on ``u``, leaves on ``v``, and degree-2 chord wings joining ``u`` & ``v``.
    """
    k = len(blocks)
    if k < 3:
        return None
    best = None
    for u in range(k):
        for v in range(u + 1, k):
            w_uv = adj[u].get(v, 0)
            ok = True
            L: List[Tuple[int, int]] = []
            R: List[Tuple[int, int]] = []
            W: List[Tuple[int, int, int]] = []
            for x in range(k):
                if x == u or x == v:
                    continue
                nbs = adj[x]
                if not all(nb == u or nb == v for nb in nbs):
                    ok = False
                    break
                in_u = u in nbs
                in_v = v in nbs
                if in_u and in_v:
                    W.append((nbs[u], nbs[v], blocks[x]))
                elif in_u:
                    L.append((nbs[u], blocks[x]))
                elif in_v:
                    R.append((nbs[v], blocks[x]))
                else:
                    ok = False
                    break
            if not ok or (w_uv == 0 and not W):
                continue
            # Limit single-side cavity arity to <= 3 for lean E1/E2/E3 layers.
            if len(L) > 3 or len(R) > 3:
                continue
            for c_u, c_v, LL, RR, WW in (
                (
                    blocks[u],
                    blocks[v],
                    tuple(sorted(L)),
                    tuple(sorted(R)),
                    tuple(sorted(W)),
                ),
                (
                    blocks[v],
                    blocks[u],
                    tuple(sorted(R)),
                    tuple(sorted(L)),
                    tuple(sorted((q, p, c) for p, q, c in W)),
                ),
            ):
                cand = (len(WW), 0 if w_uv > 0 else 1, c_u, c_v, w_uv, WW, LL, RR)
                if best is None or cand < best:
                    best = cand
    if best is None:
        return None
    _, _, c_u, c_v, w_uv, WW, LL, RR = best
    return (c_u, c_v, w_uv, WW, LL, RR)


def _match_2hop_hub(
    adj: List[Dict[int, int]], blocks: Tuple[int, ...]
) -> Optional[Tuple[int, tuple, tuple, tuple]]:
    """Match a central hub ``r`` carrying 2 two-hop non-backtracking arms plus <=2 leaves."""
    k = len(blocks)
    n_e = sum(len(nb) for nb in adj) // 2
    if n_e != k - 1 or k < 5:
        return None
    best = None
    for r in range(k):
        arms = []
        L0 = []
        ok = True
        for u, w_ru in adj[r].items():
            if len(adj[u]) == 1:
                L0.append((w_ru, blocks[u]))
            else:
                Lu = []
                for x, w_ux in adj[u].items():
                    if x == r:
                        continue
                    if len(adj[x]) != 1:
                        ok = False
                        break
                    Lu.append((w_ux, blocks[x]))
                if not ok:
                    break
                arms.append((w_ru, blocks[u], tuple(sorted(Lu))))
        if not ok or len(arms) != 2:
            continue
        if len(L0) > 2 or any(len(a[2]) > 3 for a in arms):
            continue
        arms.sort()
        cand = (len(L0), blocks[r], tuple(sorted(L0)), arms[0], arms[1])
        if best is None or cand < best:
            best = cand
    if best is None:
        return None
    _, c_r, L0, arm1, arm2 = best
    return (c_r, L0, arm1, arm2)


def _match_c5(
    adj: List[Dict[int, int]], blocks: Tuple[int, ...]
) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    k = len(blocks)
    n_e = sum(len(nb) for nb in adj) // 2
    if k == 5 and n_e == 5 and all(len(adj[u]) == 2 for u in range(5)):
        cyc = [0]
        while len(cyc) < 5:
            cur = cyc[-1]
            nxt = next(v for v in adj[cur] if len(cyc) < 2 or v != cyc[-2])
            cyc.append(nxt)
        best = None
        for rev in (False, True):
            c = cyc[::-1] if rev else cyc
            for sh in range(5):
                rot = c[sh:] + c[:sh]
                blks = tuple(blocks[v] for v in rot)
                ws = tuple(adj[rot[i]][rot[(i + 1) % 5]] for i in range(5))
                cand = (blks, ws)
                if best is None or cand < best:
                    best = cand
        return best
    return None


def _expand_star_terms(leaves: Tuple[Tuple[int, int], ...]) -> List[Tuple[int, tuple]]:
    """Expand an exact injective 1-hub leaf star into ``[(coef, sorted_spokes), ...]``."""
    by_blk: Dict[int, List[int]] = defaultdict(list)
    for p, c in leaves:
        by_blk[c].append(p)

    # Combine exact block-wise leaf expansions by Cartesian product.
    acc: Dict[tuple, int] = {(): 1}
    for c, plist in sorted(by_blk.items()):
        def rec(ps: Tuple[int, ...]) -> Dict[tuple, int]:
            if len(ps) == 1:
                return {((ps[0], c),): 1}
            p_last = ps[-1]
            rest = ps[:-1]
            out: Dict[tuple, int] = defaultdict(int)
            for k_r, v_r in rec(rest).items():
                k_new = tuple(sorted(k_r + ((p_last, c),)))
                out[k_new] += v_r
            for i in range(len(rest)):
                merged = rest[:i] + (rest[i] + p_last,) + rest[i + 1 :]
                for k_m, v_m in rec(merged).items():
                    out[k_m] -= v_m
            return {k: v for k, v in out.items() if v != 0}

        blk_terms = rec(tuple(plist))
        next_acc: Dict[tuple, int] = defaultdict(int)
        for ka, va in acc.items():
            for kb, vb in blk_terms.items():
                next_acc[tuple(sorted(ka + kb))] += va * vb
        acc = {k: v for k, v in next_acc.items() if v != 0}
    return [(coef, factors) for factors, coef in acc.items()]


def _canon_2hub_key(
    c_u: int, c_v: int, w_uv: int, W: tuple, L: tuple, R: tuple
) -> Tuple[int, int, int, tuple, tuple, tuple]:
    """Canonical orientation of a 2-hub cavity symbol.

    One-sided cavities always orient with the non-empty cavity on ``L`` (so
    ``R == ()``), keeping them on the single-mask path.  Two-sided cavities
    always orient with ``len(L) <= len(R)``, placing the simpler cavity on the
    ``w_uv``/wing side ``Q`` and the richer cavity on the independent side ``R``.
    """
    k1 = (c_u, c_v, w_uv, W, L, R)
    k2 = (c_v, c_u, w_uv, tuple(sorted((q, p, c) for p, q, c in W)), R, L)

    def _pri(k: Tuple[int, int, int, tuple, tuple, tuple]) -> tuple:
        c_u_, c_v_, w_, W_, L_, R_ = k
        return (0 if not R_ else 1, len(L_), len(R_), c_u_, c_v_, w_, W_, L_, R_)

    return k1 if _pri(k1) <= _pri(k2) else k2


class _SymbolicOrbitCompiler:
    """Compiles arbitrary connected and multi-component orbits into exact linear
    combinations over:
      - hub scalar features ``("H", c_hub, sorted_hub_factors)`` where each factor
        is either a 1-hop spoke ``("S", p, c)`` or a 2-hop non-backtracking arm
        ``("A", w, c_u, cav_leaves)``;
      - pair scalar features ``("P", c_u, c_v, w_uv, wings, cav_L, cav_R)`` where
        each wing is ``("T", p, q, c_w)`` or ``("C5", (w40, w34, c4), c3, w23)``;
      - incremental ring products ``("R", layer, g1_ckey, g2_ckey)`` over exact
        lower-layer orbits.
    """

    def __init__(self) -> None:
        self.memo_conn: Dict[tuple, Optional[Dict[tuple, float]]] = {}
        self.memo_2hub: Dict[tuple, Dict[tuple, float]] = {}
        # Ring-layer definitions: ckey -> (layer, g1_ckey, g2_ckey, {sub_ckey: coef}, inv_m0_not_used)
        # Stores exact expansion of inj(ckey) in terms of ("H"/ "P"/ "R") basis symbols!
        self.memo_inj: Dict[tuple, Optional[Tuple[int, Dict[tuple, float]]]] = {}
        self.ring_prods: Dict[tuple, Tuple[int, tuple, tuple]] = {}

    def _compile_2hub(
        self, c_u: int, c_v: int, w_uv: int, W: tuple, L: tuple, R: tuple
    ) -> Dict[tuple, float]:
        ck = _canon_2hub_key(c_u, c_v, w_uv, W, L, R)
        if ck in self.memo_2hub:
            return self.memo_2hub[ck]
        c_u, c_v, w_uv, W, L, R = ck

        wings_tag = tuple(("T", p, q, cw) for p, q, cw in W)
        base_sym = ("P", c_u, c_v, w_uv, wings_tag, L, R)
        acc: Dict[tuple, float] = defaultdict(float)
        acc[base_sym] += 1.0

        nW, nL, nR = len(W), len(L), len(R)
        items = (
            [("W", W[i][2], W[i][0], W[i][1]) for i in range(nW)]
            + [("L", L[i][1], L[i][0], 0) for i in range(nL)]
            + [("R", R[i][1], 0, R[i][0]) for i in range(nR)]
        )
        m_tot = len(items)
        if m_tot >= 2:
            groups: List[Tuple[int, bool, bool, int, int]] = []

            def bt(idx: int, merged_any: bool) -> None:
                if idx == m_tot:
                    if not merged_any:
                        return
                    new_W, new_L, new_R = [], [], []
                    for col, _, _, sp, sq in groups:
                        if sp > 0 and sq > 0:
                            new_W.append((sp, sq, col))
                        elif sp > 0:
                            new_L.append((sp, col))
                        else:
                            new_R.append((sq, col))
                    sub = self._compile_2hub(
                        c_u,
                        c_v,
                        w_uv,
                        tuple(sorted(new_W)),
                        tuple(sorted(new_L)),
                        tuple(sorted(new_R)),
                    )
                    for sk, sv in sub.items():
                        acc[sk] -= sv
                    return
                kind, col, p, q = items[idx]
                is_L = kind == "L"
                is_R = kind == "R"
                for gi in range(len(groups)):
                    gcol, gL, gR, gp, gq = groups[gi]
                    if gcol == col and not (is_L and gL) and not (is_R and gR):
                        groups[gi] = (gcol, gL or is_L, gR or is_R, gp + p, gq + q)
                        bt(idx + 1, True)
                        groups[gi] = (gcol, gL, gR, gp, gq)
                groups.append((col, is_L, is_R, p, q))
                bt(idx + 1, merged_any)
                groups.pop()

            bt(0, False)

        out = {k: v for k, v in acc.items() if v != 0.0}
        self.memo_2hub[ck] = out
        return out

    def compile_inj(
        self, adj: List[Dict[int, int]], blocks: Tuple[int, ...]
    ) -> Optional[Tuple[int, Dict[tuple, float]]]:
        """Compile ``inj(G)`` -> ``(layer, {symbol: coef})`` or ``None``.

        ``layer == 1`` for connected patterns, ``layer == C >= 2`` for ``C``-component
        composite patterns built via sequential exact injective ring products.
        """
        ckey = _canon_pattern(adj, blocks)
        if ckey in self.memo_inj:
            return self.memo_inj[ckey]

        comps = _split_components(adj, blocks)
        if len(comps) > _MAX_RING_COMPS:
            self.memo_inj[ckey] = None
            return None

        if len(comps) > 1:
            # Incremental Ring Product: peel smallest connected component G1 from G_rest.
            comps.sort(key=lambda cp: (len(cp[1]), sum(len(nb) for nb in cp[0])))
            adj1, blk1 = comps[0]
            adj2: List[Dict[int, int]] = []
            blk2_l: List[int] = []
            off = 0
            for ca, cb in comps[1:]:
                for nb in ca:
                    adj2.append({v + off: w for v, w in nb.items()})
                blk2_l.extend(cb)
                off += len(cb)
            blk2 = tuple(blk2_l)

            r1 = self.compile_inj(adj1, blk1)
            r2 = self.compile_inj(adj2, blk2)
            if r1 is None or r2 is None:
                self.memo_inj[ckey] = None
                return None

            ck1 = _canon_pattern(adj1, blk1)
            ck2 = _canon_pattern(adj2, blk2)
            layer = len(comps)
            prod_sym = ("R", layer, ck1, ck2) if (layer > 2 or ck1 <= ck2) else ("R", layer, ck2, ck1)
            if layer == 2 and ck1 > ck2:
                self.ring_prods[prod_sym] = (layer, ck2, ck1)
            else:
                self.ring_prods[prod_sym] = (layer, ck1, ck2)

            acc: Dict[tuple, float] = defaultdict(float)
            acc[prod_sym] += 1.0

            # Subtract all non-empty exact vertex-overlap matchings between G1 and G_rest.
            k1, k2 = len(blk1), len(blk2)
            match = [-1] * k1
            used2 = [False] * k2
            ok = True

            def bt_m(i: int, n_m: int) -> None:
                nonlocal ok
                if not ok:
                    return
                if i == k1:
                    if n_m == 0:
                        return
                    v2_to_new: Dict[int, int] = {}
                    new_blks = list(blk1)
                    for j in range(k2):
                        if not used2[j]:
                            v2_to_new[j] = len(new_blks)
                            new_blks.append(blk2[j])
                    for ii in range(k1):
                        if match[ii] >= 0:
                            v2_to_new[match[ii]] = ii
                    new_adj = [dict(nb) for nb in adj1] + [
                        {} for _ in range(len(new_blks) - k1)
                    ]
                    for u2 in range(k2):
                        nu = v2_to_new[u2]
                        for v2_, w in adj2[u2].items():
                            if u2 < v2_:
                                nv = v2_to_new[v2_]
                                new_adj[nu][nv] = new_adj[nu].get(nv, 0) + w
                                new_adj[nv][nu] = new_adj[nv].get(nu, 0) + w
                    sub = self.compile_inj(new_adj, tuple(new_blks))
                    if sub is None:
                        ok = False
                        return
                    for sk, sv in sub[1].items():
                        acc[sk] -= sv
                    return
                match[i] = -1
                bt_m(i + 1, n_m)
                for j in range(k2):
                    if not used2[j] and blk2[j] == blk1[i]:
                        match[i] = j
                        used2[j] = True
                        bt_m(i + 1, n_m + 1)
                        used2[j] = False
                        match[i] = -1

            bt_m(0, 0)
            if not ok:
                self.memo_inj[ckey] = None
                return None
            out = {k: v for k, v in acc.items() if v != 0.0}
            res = (layer, out)
            self.memo_inj[ckey] = res
            return res

        # Connected pattern (layer == 1)
        st = _match_1hub_star(adj, blocks)
        if st is not None:
            c_h, leaves = st
            acc_s: Dict[tuple, float] = defaultdict(float)
            for coef, spokes in _expand_star_terms(leaves):
                facs = tuple(("S", p, c) for p, c in spokes)
                acc_s[("H", c_h, facs)] += float(coef)
            out = {k: v for k, v in acc_s.items() if v != 0.0}
            res = (1, out)
            self.memo_inj[ckey] = res
            return res

        h2h = _match_2hop_hub(adj, blocks)
        if h2h is not None:
            c_r, L0, arm1, arm2 = h2h
            w1, cu1, L1 = arm1
            w2, cu2, L2 = arm2
            acc_h: Dict[tuple, float] = defaultdict(float)
            base_facs: List[tuple] = [
                ("A", w1, cu1, L1),
                ("A", w2, cu2, L2),
            ]
            if L0:
                for coef0, sp0 in _expand_star_terms(L0):
                    facs = tuple(sorted(base_facs + [("S", p, c) for p, c in sp0]))
                    acc_h[("H", c_r, facs)] += float(coef0)
            else:
                acc_h[("H", c_r, tuple(sorted(base_facs)))] += 1.0

            # Subtract non-empty cross-group overlaps among arm1, arm2, L0 (hub r is fixed).
            orig_blks = [c_r]
            orig_edges: List[Tuple[int, int, int]] = []
            group_of = [0]
            u1_id = len(orig_blks)
            orig_blks.append(cu1)
            group_of.append(1)
            orig_edges.append((0, u1_id, w1))
            for p, c in L1:
                lid = len(orig_blks)
                orig_blks.append(c)
                group_of.append(1)
                orig_edges.append((u1_id, lid, p))
            u2_id = len(orig_blks)
            orig_blks.append(cu2)
            group_of.append(2)
            orig_edges.append((0, u2_id, w2))
            for p, c in L2:
                lid = len(orig_blks)
                orig_blks.append(c)
                group_of.append(2)
                orig_edges.append((u2_id, lid, p))
            for p, c in L0:
                lid = len(orig_blks)
                orig_blks.append(c)
                group_of.append(3)
                orig_edges.append((0, lid, p))

            nv = len(orig_blks)
            parts: List[Tuple[int, int, List[int]]] = []
            ok = True

            def bt_arm(vi: int, merged: bool) -> None:
                nonlocal ok
                if not ok:
                    return
                if vi == nv:
                    if not merged:
                        return
                    vmap = {0: 0}
                    m_blks = [c_r]
                    for col, _, vs in parts:
                        nid = len(m_blks)
                        m_blks.append(col)
                        for x in vs:
                            vmap[x] = nid
                    m_adj: List[Dict[int, int]] = [{} for _ in range(len(m_blks))]
                    for a, b, w in orig_edges:
                        na, nb = vmap[a], vmap[b]
                        m_adj[na][nb] = m_adj[na].get(nb, 0) + w
                        m_adj[nb][na] = m_adj[nb].get(na, 0) + w
                    sub = self.compile_inj(m_adj, tuple(m_blks))
                    if sub is None:
                        ok = False
                        return
                    for sk, sv in sub[1].items():
                        acc_h[sk] -= sv
                    return
                col = orig_blks[vi]
                gbit = 1 << group_of[vi]
                for bi in range(len(parts)):
                    bcol, gmask, vs = parts[bi]
                    if bcol == col and (gmask & gbit) == 0:
                        vs.append(vi)
                        parts[bi] = (bcol, gmask | gbit, vs)
                        bt_arm(vi + 1, True)
                        vs.pop()
                        parts[bi] = (bcol, gmask, vs)
                        if not ok:
                            return
                parts.append((col, gbit, [vi]))
                bt_arm(vi + 1, merged)
                parts.pop()

            bt_arm(1, False)
            if not ok:
                self.memo_inj[ckey] = None
                return None
            out = {k: v for k, v in acc_h.items() if v != 0.0}
            res = (1, out)
            self.memo_inj[ckey] = res
            return res

        h2 = _match_2hub_cavity(adj, blocks)
        if h2 is not None:
            out = self._compile_2hub(*h2)
            res = (1, out)
            self.memo_inj[ckey] = res
            return res

        c5 = _match_c5(adj, blocks)
        if c5 is not None:
            blks5, ws5 = c5
            c0, c1, c2, c3, c4 = blks5
            w01, w12, w23, w34, w40 = ws5
            wings5 = (("T", w01, w12, c1), ("C5", (w40, w34, c4), c3, w23))
            acc5: Dict[tuple, float] = defaultdict(float)
            acc5[("P", c0, c2, 0, wings5, (), ())] += 1.0
            forb = [{1, 4, 2}, {0, 2}, {1, 3, 0}, {2, 4}, {3, 0}]
            parts5: List[Tuple[int, List[int]]] = []
            ok5 = True

            def bt5(vi: int, merged: bool) -> None:
                nonlocal ok5
                if not ok5:
                    return
                if vi == 5:
                    if not merged:
                        return
                    vmap: Dict[int, int] = {}
                    m_blks: List[int] = []
                    for col, vs in parts5:
                        nid = len(m_blks)
                        m_blks.append(col)
                        for x in vs:
                            vmap[x] = nid
                    m_adj: List[Dict[int, int]] = [{} for _ in range(len(m_blks))]
                    for i in range(5):
                        a, b, w = i, (i + 1) % 5, ws5[i]
                        na, nb = vmap[a], vmap[b]
                        m_adj[na][nb] = m_adj[na].get(nb, 0) + w
                        m_adj[nb][na] = m_adj[nb].get(na, 0) + w
                    sub = self.compile_inj(m_adj, tuple(m_blks))
                    if sub is None:
                        ok5 = False
                        return
                    for sk, sv in sub[1].items():
                        acc5[sk] -= sv
                    return
                for pi in range(len(parts5)):
                    pcol, vs = parts5[pi]
                    if pcol == blks5[vi] and all(x not in forb[vi] for x in vs):
                        vs.append(vi)
                        bt5(vi + 1, True)
                        vs.pop()
                        if not ok5:
                            return
                parts5.append((blks5[vi], [vi]))
                bt5(vi + 1, merged)
                parts5.pop()

            bt5(0, False)
            if not ok5:
                self.memo_inj[ckey] = None
                return None
            out = {k: v for k, v in acc5.items() if v != 0.0}
            res = (1, out)
            self.memo_inj[ckey] = res
            return res

        self.memo_inj[ckey] = None
        return None


def _classify_extended_orbit(
    e0: np.ndarray,
    orb_len: int,
    iu: np.ndarray,
    ju: np.ndarray,
    block_of: np.ndarray,
    block_sizes: np.ndarray,
    compiler: _SymbolicOrbitCompiler,
) -> Optional[Tuple[str, Dict[tuple, float], float]]:
    """Try compiling a non-classic orbit via Directed Cavity + Incremental Ring."""
    nz = np.flatnonzero(e0)
    if nz.size == 0:
        return None
    i_nz = iu[nz]
    j_nz = ju[nz]
    verts = sorted(set(i_nz.tolist()) | set(j_nz.tolist()))
    k = len(verts)
    if k < 2 or k > _MAX_EXT_VERTS:
        return None
    pos = {v: i for i, v in enumerate(verts)}
    adj: List[Dict[int, int]] = [{} for _ in range(k)]
    for t, i, j in zip(nz.tolist(), i_nz.tolist(), j_nz.tolist()):
        u, v = pos[i], pos[j]
        w = int(e0[t])
        adj[u][v] = w
        adj[v][u] = w
    blks = tuple(int(block_of[v]) for v in verts)

    # Exact completeness check before symbolic compilation.
    n_aut = _aut_count(adj, blks)
    n_tuples = 1
    for c in set(blks):
        mc = blks.count(c)
        if mc > int(block_sizes[c]):
            return None
        for r in range(mc):
            n_tuples *= int(block_sizes[c]) - r
    if orb_len * n_aut != n_tuples:
        return None

    res = compiler.compile_inj(adj, blks)
    if res is None:
        return None
    layer, sym_terms = res
    n_e = int(nz.size)
    if layer > 1:
        fam = f"ring_c{layer}_k{k}"
    elif _match_1hub_star(adj, blks) is not None:
        fam = f"k{k}_e{n_e}_star"
    elif _match_2hop_hub(adj, blks) is not None:
        fam = f"k{k}_e{n_e}_2hop"
    elif (h2 := _match_2hub_cavity(adj, blks)) is not None:
        fam = f"k{k}_e{n_e}_bridge" if (h2[2] > 0 and len(h2[3]) == 0) else f"k{k}_e{n_e}_chord"
    else:
        fam = f"k{k}_e{n_e}_cycle"
    return fam, sym_terms, 1.0 / n_aut


# ---------------------------------------------------------------------------
# Vectorized Compiled Program Constants & Forward Evaluator
# ---------------------------------------------------------------------------


class _Consts:
    """Static arrays of one compiled Hub-Spoke-Chord program (backend agnostic)."""

    __slots__ = (
        "pair_idx", "p_max", "n_blocks", "m_blk", "m_blk_t", "offdiag",
        "has_extended",
        # Cavity layers E1, E2, E3 -> E_pool
        "c1_s", "c1_p", "c1_blk",
        "c2_cross_a", "c2_cross_b", "c2_same_a", "c2_same_b", "c2_same_sub",
        "c3_g0", "c3_g1", "c3_g2",
        "n_cav_pool",
        # 2-hop non-backtracking arm vectors H_arm (appended onto S_ext)
        "arm_w", "arm_e", "arm_cu",
        # Hub products (classic + arbitrary stars + 2-hop arms)
        "n_hub", "hub_cols", "h_used", "h_all_used",
        # Pair / chord matrices T (bare + optional C5 extensions)
        "n_pair", "k_t", "k_t_base", "t_plan", "t_export_plan", "t_c5_plan",
        "fa_a", "fa_t1",
        "fb_a", "fb_t1", "fb_sp",
        "fc_a", "fc_t1", "fc_t2",
        "cav_pair_groups",
        "pmask_t", "n_mask", "p_used", "p_all_used",
        # Two-sided cavity Bilinear GEMM Q_dyn @ R_dyn^T
        "n_bi_L", "n_bi_R", "bi_L_groups", "bi_r_eR", "bi_r_cv",
        "bi_used", "bi_all_used",
        # Incremental ring product layers: list of (w_fac_for_prev, pa, pb, is_p1_for_b)
        "ring_layers",
        # Final linear readout
        "w", "n_out", "n_feat_all",
    )


def _compact_selector(indices: List[int], full_len: int) -> Any:
    """Return ``None`` (full range), ``slice`` (contiguous), or ``int32`` array."""
    if len(indices) == full_len and indices == list(range(full_len)):
        return None
    if indices == list(range(indices[0], indices[-1] + 1)):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return np.asarray(indices, dtype=np.int32)


def _build_consts(
    classic_cands: Dict[int, Tuple[str, Any, Any, float, int]],
    ext_cands: Dict[int, Tuple[str, Dict[tuple, float], float]],
    compiler: _SymbolicOrbitCompiler,
    block_of: np.ndarray,
    pair_idx: np.ndarray,
    saved_monos: int = 0,
    max_irr_deg: int = 0,
) -> Optional[_Consts]:
    n_blocks = int(block_of.max()) + 1
    n_atoms = int(pair_idx.shape[0])
    c = _Consts()
    c.pair_idx = pair_idx
    c.n_blocks = n_blocks
    m_blk = np.zeros((n_blocks, n_atoms), dtype=np.float64)
    m_blk[block_of, np.arange(n_atoms)] = 1.0
    c.m_blk = np.ascontiguousarray(m_blk)
    c.m_blk_t = np.ascontiguousarray(m_blk.T)
    c.has_extended = bool(ext_cands)

    slots = sorted(set(classic_cands) | set(ext_cands))
    col_of = {s: i for i, s in enumerate(slots)}
    c.n_out = len(slots)

    # 1. Discover all reachable symbols (including intermediate ring factor orbits!)
    #    For every ring product ("R", layer, ck1, ck2) referenced by any accepted orbit,
    #    we must also materialize the exact injective scalar for ck1 (layer 1) and ck2 (layer-1).
    used_ring_prods: Dict[tuple, Tuple[int, tuple, tuple]] = {}
    needed_factor_ckeys: Dict[int, set] = defaultdict(set)  # layer -> set of ckeys

    def _visit_syms(sym_dict: Dict[tuple, float]) -> None:
        for sym in sym_dict:
            if sym[0] == "R" and sym not in used_ring_prods:
                layer, ck1, ck2 = compiler.ring_prods[sym]
                used_ring_prods[sym] = (layer, ck1, ck2)
                needed_factor_ckeys[1].add(ck1)
                l2, d2 = compiler.memo_inj[ck2]
                needed_factor_ckeys[l2].add(ck2)
                _, d1 = compiler.memo_inj[ck1]
                _visit_syms(d1)
                _visit_syms(d2)

    for slot in sorted(ext_cands):
        _visit_syms(ext_cands[slot][1])

    # Collect all connected symbols ("H", ...) and ("P", ...) referenced by ext_cands
    # OR by needed ring factors!
    all_ext_sym_dicts: List[Dict[tuple, float]] = [ext_cands[s][1] for s in sorted(ext_cands)]
    for lyr in sorted(needed_factor_ckeys):
        for ck in sorted(needed_factor_ckeys[lyr]):
            all_ext_sym_dicts.append(compiler.memo_inj[ck][1])

    # 2. Register all required cavity matrices E1, E2, E3, 2-hop arms, T, T_c5, hubs, pairs.
    p_max = 1
    c1_set: set[Tuple[int, int]] = set()
    c2_set: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    c3_set: set[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = set()
    arm_set: set[Tuple[int, int, tuple]] = set()
    t_base_set: set[Tuple[int, int, int]] = set()
    t_c5_set: set[Tuple[Tuple[int, int, int], int, int]] = set()
    need_offdiag = False

    def _reg_cav(leaves: tuple) -> None:
        nonlocal p_max
        if not leaves:
            return
        k = len(leaves)
        if k == 1:
            (p, blk) = leaves[0]
            c1_set.add((p, blk))
            p_max = max(p_max, p)
        elif k == 2:
            a, b = leaves
            c2_set.add((a, b))
            _reg_cav((a,))
            _reg_cav((b,))
            if a[1] == b[1]:
                _reg_cav(((a[0] + b[0], a[1]),))
        elif k == 3:
            a, b, d = leaves
            c3_set.add((a, b, d))
            _reg_cav((a, b))
            _reg_cav((d,))
            if a[1] == d[1]:
                _reg_cav(tuple(sorted(((a[0] + d[0], a[1]), b))))
            if b[1] == d[1]:
                _reg_cav(tuple(sorted((a, (b[0] + d[0], b[1])))))
        else:
            raise AssertionError(f"Unsupported cavity arity {k}")

    # Scan classic candidates
    for slot in sorted(classic_cands):
        _, hub_spec, pair_spec, _, mp = classic_cands[slot]
        p_max = max(p_max, mp)
        if pair_spec is not None:
            for _, factors in pair_spec[2]:
                for wg in (factors[1], factors[3]):
                    if wg is not None:
                        t_base_set.add(wg)

    # Scan extended symbols
    for sd in all_ext_sym_dicts:
        for sym in sd:
            tag = sym[0]
            if tag == "H":
                _, _, facs = sym
                for f in facs:
                    if f[0] == "S":
                        p_max = max(p_max, f[1])
                    else:  # ("A", w, c_u, cav_L)
                        arm_set.add((f[1], f[2], f[3]))
                        p_max = max(p_max, f[1])
                        _reg_cav(f[3])
            elif tag == "P":
                _, _, _, w_uv, wings, L, R = sym
                if w_uv == 0:
                    need_offdiag = True
                else:
                    p_max = max(p_max, w_uv)
                for wg in wings:
                    if wg[0] == "T":
                        t_base_set.add((wg[1], wg[2], wg[3]))
                        p_max = max(p_max, wg[1], wg[2])
                    else:  # ("C5", (w40, w34, c4), c3, w23)
                        t_base_set.add(wg[1])
                        t_c5_set.add((wg[1], wg[2], wg[3]))
                        p_max = max(p_max, wg[1][0], wg[1][1], wg[3])
                _reg_cav(L)
                _reg_cav(R)

    c.p_max = p_max
    c.offdiag = (
        np.ascontiguousarray(1.0 - np.eye(n_atoms, dtype=np.float64))
        if need_offdiag
        else None
    )

    # Build cavity index tables: E_pool = [E1..., E2_cross..., E2_same..., E3_g0..., E3_g1..., E3_g2...]
    c1_list = sorted(c1_set)
    c1_map = {(k,): i for i, k in enumerate(c1_list)}
    if c1_list:
        c.c1_s = np.array([(p - 1) * n_blocks + blk for p, blk in c1_list], dtype=np.int32)
        c.c1_p = np.array([p - 1 for p, _ in c1_list], dtype=np.int32)
        c.c1_blk = np.array([blk for _, blk in c1_list], dtype=np.int32)
    else:
        c.c1_s = c.c1_p = c.c1_blk = None

    cav_map: Dict[tuple, int] = dict(c1_map)
    cur_cav = len(c1_list)

    c2_cross = sorted(k for k in c2_set if k[0][1] != k[1][1])
    c2_same = sorted(k for k in c2_set if k[0][1] == k[1][1])
    if c2_cross:
        c.c2_cross_a = np.array([cav_map[(k[0],)] for k in c2_cross], dtype=np.int32)
        c.c2_cross_b = np.array([cav_map[(k[1],)] for k in c2_cross], dtype=np.int32)
        for k in c2_cross:
            cav_map[k] = cur_cav
            cur_cav += 1
    else:
        c.c2_cross_a = c.c2_cross_b = None

    if c2_same:
        c.c2_same_a = np.array([cav_map[(k[0],)] for k in c2_same], dtype=np.int32)
        c.c2_same_b = np.array([cav_map[(k[1],)] for k in c2_same], dtype=np.int32)
        c.c2_same_sub = np.array(
            [cav_map[((k[0][0] + k[1][0], k[0][1]),)] for k in c2_same], dtype=np.int32
        )
        for k in c2_same:
            cav_map[k] = cur_cav
            cur_cav += 1
    else:
        c.c2_same_a = c.c2_same_b = c.c2_same_sub = None

    # E3 grouped by how many collisions d has with (a, b): 0, 1, or 2
    c3_0, c3_1, c3_2 = [], [], []
    for k in sorted(c3_set):
        a, b, d = k
        subs = []
        if a[1] == d[1]:
            subs.append(cav_map[tuple(sorted(((a[0] + d[0], a[1]), b)))])
        if b[1] == d[1]:
            subs.append(cav_map[tuple(sorted((a, (b[0] + d[0], b[1]))))])
        entry = (k, cav_map[(a, b)], cav_map[(d,)], subs)
        if len(subs) == 0:
            c3_0.append(entry)
        elif len(subs) == 1:
            c3_1.append(entry)
        else:
            c3_2.append(entry)

    if c3_0:
        c.c3_g0 = (
            np.array([e[1] for e in c3_0], dtype=np.int32),
            np.array([e[2] for e in c3_0], dtype=np.int32),
        )
        for e in c3_0:
            cav_map[e[0]] = cur_cav
            cur_cav += 1
    else:
        c.c3_g0 = None

    if c3_1:
        c.c3_g1 = (
            np.array([e[1] for e in c3_1], dtype=np.int32),
            np.array([e[2] for e in c3_1], dtype=np.int32),
            np.array([e[3][0] for e in c3_1], dtype=np.int32),
        )
        for e in c3_1:
            cav_map[e[0]] = cur_cav
            cur_cav += 1
    else:
        c.c3_g1 = None

    if c3_2:
        c.c3_g2 = (
            np.array([e[1] for e in c3_2], dtype=np.int32),
            np.array([e[2] for e in c3_2], dtype=np.int32),
            np.array([e[3][0] for e in c3_2], dtype=np.int32),
            np.array([e[3][1] for e in c3_2], dtype=np.int32),
        )
        for e in c3_2:
            cav_map[e[0]] = cur_cav
            cur_cav += 1
    else:
        c.c3_g2 = None

    c.n_cav_pool = cur_cav

    # Build 2-hop non-backtracking arms (appended onto S_ext after S_flat!)
    arm_list = sorted(arm_set)
    arm_map: Dict[tuple, int] = {}
    s_ext_arm_offset = 1 + p_max * n_blocks
    if arm_list:
        c.arm_w = np.array([w - 1 for w, _, _ in arm_list], dtype=np.int32)
        c.arm_cu = np.array([cu for _, cu, _ in arm_list], dtype=np.int32)
        c.arm_e = np.array([cav_map[L] for _, _, L in arm_list], dtype=np.int32)
        for idx, ak in enumerate(arm_list):
            arm_map[ak] = s_ext_arm_offset + idx
    else:
        c.arm_w = c.arm_cu = c.arm_e = None

    def _s_ext_id(fac: tuple) -> int:
        if fac[0] == "S":
            return 1 + (fac[1] - 1) * n_blocks + fac[2]
        return arm_map[(fac[1], fac[2], fac[3])]

    # Build T_base and T_c5 maps
    t_keys = sorted(t_base_set, key=lambda k: (k[2], k[1], k[0]))
    t_map: Dict[tuple, int] = {("T", k[0], k[1], k[2]): i for i, k in enumerate(t_keys)}
    c.k_t_base = len(t_keys)

    # Order T_c5 grouped by w23 so each w23 executes in ONE batched GEMM
    c5_by_w: Dict[int, List[Tuple[Tuple[int, int, int], int, int]]] = defaultdict(list)
    for wg_t2, c3, w23 in sorted(t_c5_set):
        c5_by_w[w23].append((wg_t2, c3, w23))
    t_c5_plan = []
    cur_t = c.k_t_base
    for w23 in sorted(c5_by_w):
        grp = c5_by_w[w23]
        t_src = np.array([t_map[("T", g[0][0], g[0][1], g[0][2])] for g in grp], dtype=np.int32)
        c3_src = np.array([g[1] for g in grp], dtype=np.int32)
        t_c5_plan.append((w23 - 1, t_src, c3_src))
        for g in grp:
            t_map[("C5", g[0], g[1], g[2])] = cur_t
            cur_t += 1
    c.t_c5_plan = tuple(t_c5_plan)
    c.k_t = cur_t

    # 3. Collect all connected hub and pair features across classic + extended + ring factors.
    hub_map: Dict[tuple, int] = {}
    mask_map: Dict[tuple, int] = {}
    classic_pair_set: set[tuple] = set()
    cav_pair_set: set[tuple] = set()
    bi_pair_set: set[tuple] = set()  # (lkey, rkey) for two-sided cavity pairs

    # Track per-column contributions into unified feature rows:
    # We map each ("H", ...) and ("P", ...) symbol to a connected feature key first.
    hub_sym_to_row: Dict[tuple, int] = {}
    pair_sym_to_key: Dict[tuple, Tuple[bool, tuple, int]] = {}  # sym -> (is_classic, pkey, mid)

    # Classic candidates -> hub_entries & classic_pair_notes
    classic_hub_notes: List[Tuple[int, int, float]] = []
    classic_pair_notes: List[Tuple[tuple, int, int, float]] = []
    for slot in sorted(classic_cands):
        _, hub_spec, pair_spec, inv_aut, _ = classic_cands[slot]
        col = col_of[slot]
        if hub_spec is not None:
            c_hub, terms = hub_spec
            for coef, factors in terms:
                s_ids = tuple(sorted(1 + (f[0] - 1) * n_blocks + f[1] for f in factors))
                tid = hub_map.setdefault(s_ids, len(hub_map))
                classic_hub_notes.append((tid * n_blocks + c_hub, col, coef * inv_aut))
        else:
            c0, c1, terms = pair_spec
            mid = mask_map.setdefault((c0, c1), len(mask_map))
            for coef, factors in terms:
                a_e, wg, sp, wg2 = factors
                t1 = t_map[("T", wg[0], wg[1], wg[2])]
                t2 = t_map[("T", wg2[0], wg2[1], wg2[2])] if wg2 is not None else -1
                sid = 1 + (sp[0] - 1) * n_blocks + sp[1] if sp is not None else -1
                pkey = (a_e, t1, t2, sid)
                classic_pair_set.add(pkey)
                classic_pair_notes.append((pkey, mid, col, coef * inv_aut))

    # Extended symbols -> register into hub_map & cav_pair_set
    for sd in all_ext_sym_dicts:
        for sym in sd:
            tag = sym[0]
            if tag == "H":
                if sym not in hub_sym_to_row:
                    _, c_hub, facs = sym
                    s_ids = tuple(sorted(_s_ext_id(f) for f in facs))
                    tid = hub_map.setdefault(s_ids, len(hub_map))
                    hub_sym_to_row[sym] = tid * n_blocks + c_hub
            elif tag == "P":
                if sym not in pair_sym_to_key:
                    _, c_u, c_v, w_uv, wings, L, R = sym
                    t_ids = tuple(sorted(t_map[wg] for wg in wings))
                    eL = cav_map[L] if L else -1
                    eR = cav_map[R] if R else -1
                    # Reuse classic Form A / Form C when w_uv > 0, no cavity, 1-2 wings!
                    if w_uv > 0 and eL < 0 and eR < 0 and 1 <= len(t_ids) <= 2:
                        mid = mask_map.setdefault((c_u, c_v), len(mask_map))
                        pkey = (w_uv, t_ids[0], t_ids[1] if len(t_ids) == 2 else -1, -1)
                        classic_pair_set.add(pkey)
                        pair_sym_to_key[sym] = ("cls", pkey, mid)
                    elif eL >= 0 and eR >= 0:
                        # Two-sided cavity pair -> Bilinear GEMM Q_dyn @ R_dyn^T.
                        lkey = (c_u, w_uv, t_ids, eL)
                        rkey = (c_v, eR)
                        bi_pair_set.add((lkey, rkey))
                        pair_sym_to_key[sym] = ("bi", lkey, rkey)
                    else:
                        mid = mask_map.setdefault((c_u, c_v), len(mask_map))
                        cpkey = (w_uv, t_ids, eL, eR)
                        cav_pair_set.add(cpkey)
                        pair_sym_to_key[sym] = ("cav", cpkey, mid)

    # Order classic pair keys [Form A, Form B, Form C], followed by cav_pair_groups!
    keys_a = sorted(k for k in classic_pair_set if k[2] < 0 and k[3] < 0)
    keys_b = sorted(k for k in classic_pair_set if k[2] < 0 and k[3] >= 0)
    keys_c = sorted(k for k in classic_pair_set if k[2] >= 0 and k[3] < 0)
    classic_keys = keys_a + keys_b + keys_c
    classic_pair_map = {k: i for i, k in enumerate(classic_keys)}

    # Classic/1-sided cavity pairs stay on the single-mask path (eR < 0 always
    # after canonical 2-hub orientation), so has_eR is never set here.
    cav_by_sig: Dict[Tuple[bool, int, bool], List[tuple]] = defaultdict(list)
    for k in sorted(cav_pair_set):
        w_uv, t_ids, eL, eR = k
        assert eR < 0
        cav_by_sig[(w_uv > 0, len(t_ids), eL >= 0)].append(k)

    cav_pair_map: Dict[tuple, int] = {}
    cav_pair_groups = []
    cur_pair_idx = len(classic_keys)
    for sig in sorted(cav_by_sig):
        has_edge, n_wings, has_eL = sig
        grp = cav_by_sig[sig]
        g_a = np.array([k[0] - 1 for k in grp], dtype=np.int32) if has_edge else None
        g_ts = tuple(
            np.array([k[1][r] for k in grp], dtype=np.int32) for r in range(n_wings)
        )
        g_eL = np.array([k[2] for k in grp], dtype=np.int32) if has_eL else None
        cav_pair_groups.append((has_edge, n_wings, has_eL, g_a, g_ts, g_eL))
        for k in grp:
            cav_pair_map[k] = cur_pair_idx
            cur_pair_idx += 1

    # Two-sided cavity pairs: left rows Q_dyn grouped by (has_edge, n_wings),
    # right rows R_dyn keyed by (c_v, eR); contracted by one dense GEMM.
    bi_L_by_sig: Dict[Tuple[bool, int], set] = defaultdict(set)
    for lk, _ in bi_pair_set:
        bi_L_by_sig[(lk[1] > 0, len(lk[2]))].add(lk)
    bi_L_list: List[tuple] = []
    bi_L_groups = []
    for sig in sorted(bi_L_by_sig):
        has_edge, n_wings = sig
        grp = sorted(bi_L_by_sig[sig])
        g_a = np.array([k[1] - 1 for k in grp], dtype=np.int32) if has_edge else None
        g_ts = tuple(
            np.array([k[2][r] for k in grp], dtype=np.int32) for r in range(n_wings)
        )
        g_eL = np.array([k[3] for k in grp], dtype=np.int32)
        g_cu = np.array([k[0] for k in grp], dtype=np.int32)
        bi_L_groups.append((has_edge, n_wings, g_a, g_ts, g_eL, g_cu))
        bi_L_list.extend(grp)
    bi_L_map = {k: i for i, k in enumerate(bi_L_list)}
    bi_R_list = sorted({rk for _, rk in bi_pair_set})
    bi_R_map = {k: i for i, k in enumerate(bi_R_list)}
    n_bi_L = len(bi_L_list)
    n_bi_R = len(bi_R_list)
    bi_flat = sorted(bi_L_map[lk] * n_bi_R + bi_R_map[rk] for lk, rk in bi_pair_set)
    bi_used = np.asarray(bi_flat, dtype=np.int32)
    bi_compact = np.full(n_bi_L * n_bi_R, -1, dtype=np.int32)
    bi_compact[bi_used] = np.arange(bi_used.size, dtype=np.int32)
    n_bi_feat = int(bi_used.size)

    c.n_hub = len(hub_map)
    c.n_pair = cur_pair_idx
    c.n_mask = len(mask_map)
    n_hub_rows = c.n_hub * n_blocks
    n_pair_rows = c.n_pair * c.n_mask if c.n_pair else 0

    def _pair_row(sym: tuple) -> int:
        kind, pk, mid = pair_sym_to_key[sym]
        pidx = classic_pair_map[pk] if kind == "cls" else cav_pair_map[pk]
        return pidx * c.n_mask + mid

    # Determine which connected hub/pair rows are actually referenced anywhere
    # (either by outputs OR by incremental ring factor projections).
    used_h_mask = np.zeros(n_hub_rows, dtype=bool)
    used_p_mask = np.zeros(n_pair_rows, dtype=bool)
    for r, _, wt in classic_hub_notes:
        if wt != 0.0:
            used_h_mask[r] = True
    for pk, mid, _, wt in classic_pair_notes:
        if wt != 0.0:
            used_p_mask[classic_pair_map[pk] * c.n_mask + mid] = True
    for sd in all_ext_sym_dicts:
        for sym, wt in sd.items():
            if wt == 0.0:
                continue
            if sym[0] == "H":
                used_h_mask[hub_sym_to_row[sym]] = True
            elif sym[0] == "P":
                if pair_sym_to_key[sym][0] != "bi":
                    used_p_mask[_pair_row(sym)] = True

    # Compact hub_cols and pair arrays
    if c.n_hub:
        arity = max(len(k) for k in hub_map)
        hub_idx = np.zeros((c.n_hub, arity), dtype=np.int32)
        for s_ids, tid in hub_map.items():
            for r, sid in enumerate(s_ids):
                hub_idx[tid, r] = sid
        c.hub_cols = tuple(np.ascontiguousarray(hub_idx[:, r]) for r in range(arity))
        h_used = np.flatnonzero(used_h_mask).astype(np.int32)
        c.h_used = h_used
        c.h_all_used = bool(h_used.size == n_hub_rows)
        h_compact = np.full(n_hub_rows, -1, dtype=np.int32)
        h_compact[h_used] = np.arange(h_used.size, dtype=np.int32)
        n_h_feat = int(h_used.size)
    else:
        c.hub_cols = ()
        c.h_used = None
        c.h_all_used = True
        h_compact = np.zeros(0, dtype=np.int32)
        n_h_feat = 0

    if c.k_t_base > 0:
        # Build bare T plan (reused identically from classic Star-Chord).
        # Independent of c.n_pair: bilinear two-sided cavity pairs may need T
        # wings even when no classic/1-sided pair rows exist.
        by_blk: Dict[int, Dict[int, List[int]]] = {}
        for p_val, q_val, blk_c in t_keys:
            by_blk.setdefault(blk_c, {}).setdefault(q_val - 1, []).append(p_val - 1)
        t_plan = []
        t_export_plan = []
        for blk_c, q_dict in by_blk.items():
            atoms_c = np.flatnonzero(block_of == blk_c).tolist()
            sel_c = _compact_selector(atoms_c, n_atoms)
            col_idx = (
                None
                if len(atoms_c) == n_atoms and atoms_c == list(range(n_atoms))
                else np.asarray(atoms_c, dtype=np.int32)
            )
            n_c = len(atoms_c)
            blk_groups = []
            export_groups = []
            for q_idx, p_list in q_dict.items():
                g_len = len(p_list)
                p_sel = int(p_list[0]) if g_len == 1 else _compact_selector(p_list, p_max)
                blk_groups.append((int(q_idx), p_sel, g_len))
                export_groups.append((int(q_idx), tuple(int(p) for p in p_list)))
            t_plan.append((sel_c, n_c, tuple(blk_groups)))
            t_export_plan.append((col_idx, tuple(export_groups)))
        c.t_plan = tuple(t_plan)
        c.t_export_plan = tuple(t_export_plan)
    else:
        c.t_plan = ()
        c.t_export_plan = ()

    if c.n_pair:
        if keys_a:
            c.fa_a = np.array([k[0] - 1 for k in keys_a], dtype=np.int32)
            c.fa_t1 = np.array([k[1] for k in keys_a], dtype=np.int32)
        else:
            c.fa_a = c.fa_t1 = None
        if keys_b:
            c.fb_a = np.array([k[0] - 1 for k in keys_b], dtype=np.int32)
            c.fb_t1 = np.array([k[1] for k in keys_b], dtype=np.int32)
            c.fb_sp = np.array([k[3] for k in keys_b], dtype=np.int32)
        else:
            c.fb_a = c.fb_t1 = c.fb_sp = None
        if keys_c:
            c.fc_a = np.array([k[0] - 1 for k in keys_c], dtype=np.int32)
            c.fc_t1 = np.array([k[1] for k in keys_c], dtype=np.int32)
            c.fc_t2 = np.array([k[2] for k in keys_c], dtype=np.int32)
        else:
            c.fc_a = c.fc_t1 = c.fc_t2 = None
        c.cav_pair_groups = tuple(cav_pair_groups)

        masks = np.zeros((c.n_mask, n_atoms * n_atoms), dtype=np.float64)
        for (c0, c1), mid in mask_map.items():
            masks[mid] = (m_blk[c0][:, None] * m_blk[c1][None, :]).reshape(-1)
        c.pmask_t = np.ascontiguousarray(masks.T)
        p_used = np.flatnonzero(used_p_mask).astype(np.int32)
        c.p_used = p_used
        c.p_all_used = bool(p_used.size == n_pair_rows)
        p_compact = np.full(n_pair_rows, -1, dtype=np.int32)
        p_compact[p_used] = np.arange(p_used.size, dtype=np.int32)
        n_p_feat = int(p_used.size)
    else:
        c.fa_a = c.fa_t1 = None
        c.fb_a = c.fb_t1 = c.fb_sp = None
        c.fc_a = c.fc_t1 = c.fc_t2 = None
        c.cav_pair_groups = ()
        c.pmask_t = None
        c.p_used = None
        c.p_all_used = True
        p_compact = np.zeros(0, dtype=np.int32)
        n_p_feat = 0

    c.n_bi_L = n_bi_L
    c.n_bi_R = n_bi_R
    c.bi_L_groups = tuple(bi_L_groups)
    c.bi_r_eR = (
        np.array([k[1] for k in bi_R_list], dtype=np.int32) if bi_R_list else None
    )
    c.bi_r_cv = (
        np.array([k[0] for k in bi_R_list], dtype=np.int32) if bi_R_list else None
    )
    c.bi_used = bi_used if bi_used.size else None
    c.bi_all_used = bool(bi_used.size == n_bi_L * n_bi_R)

    n_conn_feat = n_h_feat + n_p_feat + n_bi_feat

    # 4. Build incremental ring layers (layer = 2, 3, ..., max_layer).
    #    Running feature vector grows as:
    #      feat_1 = [h_feat, p_feat]  (len n_conn_feat)
    #      feat_2 = [feat_1, prod_2]  (len n_conn_feat + n_prod_2)
    #      feat_3 = [feat_2, prod_3]  ...
    sym_to_feat_idx: Dict[tuple, int] = {}
    for sym, r in hub_sym_to_row.items():
        if used_h_mask[r]:
            sym_to_feat_idx[sym] = int(h_compact[r])
    for sym in pair_sym_to_key:
        kind, k1, k2 = pair_sym_to_key[sym]
        if kind == "bi":
            flat = bi_L_map[k1] * n_bi_R + bi_R_map[k2]
            if bi_compact[flat] >= 0:
                sym_to_feat_idx[sym] = n_h_feat + n_p_feat + int(bi_compact[flat])
        else:
            r = _pair_row(sym)
            if used_p_mask[r]:
                sym_to_feat_idx[sym] = n_h_feat + int(p_compact[r])

    prods_by_layer: Dict[int, List[tuple]] = defaultdict(list)
    for rsym, (lyr, _, _) in used_ring_prods.items():
        prods_by_layer[lyr].append(rsym)

    ring_layers = []
    cur_feat_len = n_conn_feat
    fac_idx_by_layer: Dict[int, Dict[tuple, int]] = {}
    if prods_by_layer:
        # Build factor projection for layer 1 (connected factors needed by layers >= 2)
        fac1_list = sorted(needed_factor_ckeys[1])
        fac1_map = {ck: i for i, ck in enumerate(fac1_list)}
        fac_idx_by_layer[1] = fac1_map
        w_fac1 = np.zeros((n_conn_feat, len(fac1_list)), dtype=np.float64)
        for fac_idx, ck in enumerate(fac1_list):
            _, sd = compiler.memo_inj[ck]
            for sym, wt in sd.items():
                w_fac1[sym_to_feat_idx[sym], fac_idx] += wt
        w_fac1 = np.ascontiguousarray(w_fac1)

        max_lyr = max(prods_by_layer)
        for lyr in range(2, max_lyr + 1):
            plist = sorted(prods_by_layer[lyr])
            if lyr == 2:
                w_prev = w_fac1
                pa = np.array([fac1_map[compiler.ring_prods[s][1]] for s in plist], dtype=np.int32)
                pb = np.array([fac1_map[compiler.ring_prods[s][2]] for s in plist], dtype=np.int32)
                ring_layers.append((lyr, w_prev, pa, pb))
            else:
                # Project layer (lyr - 1) factors from current accumulated feat_(lyr-1)
                fac_prev_list = sorted(needed_factor_ckeys[lyr - 1])
                fac_prev_map = {ck: i for i, ck in enumerate(fac_prev_list)}
                fac_idx_by_layer[lyr - 1] = fac_prev_map
                w_prev = np.zeros((cur_feat_len, len(fac_prev_list)), dtype=np.float64)
                for fac_idx, ck in enumerate(fac_prev_list):
                    _, sd = compiler.memo_inj[ck]
                    for sym, wt in sd.items():
                        w_prev[sym_to_feat_idx[sym], fac_idx] += wt
                w_prev = np.ascontiguousarray(w_prev)
                pa = np.array([fac1_map[compiler.ring_prods[s][1]] for s in plist], dtype=np.int32)
                pb = np.array([fac_prev_map[compiler.ring_prods[s][2]] for s in plist], dtype=np.int32)
                ring_layers.append((lyr, w_prev, pa, pb))
            for rsym in plist:
                sym_to_feat_idx[rsym] = cur_feat_len
                cur_feat_len += 1

    c.ring_layers = tuple(ring_layers)
    c.n_feat_all = cur_feat_len

    # 5. Assemble final unified linear readout W of shape (cur_feat_len, n_out).
    # Reject a blow-up before allocating the dense FP64 matrix or transferring it to JAX.
    if (
        saved_monos > 0
        and max_irr_deg > 0
        and not _star_chord_readout_is_profitable(
            cur_feat_len, c.n_out, saved_monos, max_irr_deg
        )
    ):
        return None
    w = np.zeros((cur_feat_len, c.n_out), dtype=np.float64)
    for r, col, wt in classic_hub_notes:
        w[int(h_compact[r]), col] += wt
    for pk, mid, col, wt in classic_pair_notes:
        w[n_h_feat + int(p_compact[classic_pair_map[pk] * c.n_mask + mid]), col] += wt
    for slot in sorted(ext_cands):
        _, sd, inv_aut = ext_cands[slot]
        col = col_of[slot]
        for sym, wt in sd.items():
            w[sym_to_feat_idx[sym], col] += wt * inv_aut

    c.w = np.ascontiguousarray(w)
    return c


def _mm(xp, a, b, prec, mm_fn=None):
    if mm_fn is not None:
        return mm_fn(a, b)
    if prec is not None:
        return xp.matmul(a, b, precision=prec)
    return xp.matmul(a, b)


def _forward_features(
    xp,
    y,
    c: _Consts,
    prec=None,
    mm_fn=None,
    active_mm_fn=None,
    avoid_slice: bool = False,
    track_bounds: bool = False,
):
    """Evaluate all compiled contraction features ``(..., n_feat_all)``.

    When ``track_bounds=True`` (NumPy compile-time verification only), also returns
    a conservative upper bound on intermediate cancellation magnitudes per feature.
    """
    dt = y.dtype
    shp = y.shape[:-1]
    n_atoms = int(c.pair_idx.shape[0])
    y_pad = xp.concatenate([xp.zeros(shp + (1,), dtype=dt), y], axis=-1)
    Y1 = y_pad[..., c.pair_idx]  # (..., N, N), exact 0 on diagonal
    powers = [Y1]
    for _ in range(1, c.p_max):
        powers.append(powers[-1] * Y1)
    Yp = xp.stack(powers, axis=-3)  # (..., P, N, N)

    m_blk_t = c.m_blk_t.astype(dt) if c.m_blk_t.dtype != dt else c.m_blk_t
    m_blk = c.m_blk.astype(dt) if c.m_blk.dtype != dt else c.m_blk
    t_mm = active_mm_fn if active_mm_fn is not None else mm_fn

    need_S = (
        bool(c.n_hub)
        or (c.fb_a is not None)
        or (c.c1_s is not None)
    )
    if need_S:
        S = _mm(xp, Yp.reshape((-1, n_atoms)), m_blk_t, prec, mm_fn).reshape(
            shp + (c.p_max, n_atoms, c.n_blocks)
        )
        S_flat = xp.moveaxis(S, -1, -2).reshape(shp + (c.p_max * c.n_blocks, n_atoms))

    # Build directed cavity star matrices E_pool = [E1, E2_cross, E2_same, E3...]
    E_pool = None
    E_pool_T = None
    if c.c1_s is not None:
        e_parts = []
        E1 = (
            S_flat[..., c.c1_s, :, None]
            - Yp[..., c.c1_p, :, :] * m_blk[c.c1_blk][:, None, :]
        )
        e_parts.append(E1)
        if c.c2_cross_a is not None:
            e_parts.append(E1[..., c.c2_cross_a, :, :] * E1[..., c.c2_cross_b, :, :])
        if c.c2_same_a is not None:
            e_parts.append(
                E1[..., c.c2_same_a, :, :] * E1[..., c.c2_same_b, :, :]
                - E1[..., c.c2_same_sub, :, :]
            )
        E12 = e_parts[0] if len(e_parts) == 1 else xp.concatenate(e_parts, axis=-3)
        e3_parts = []
        if c.c3_g0 is not None:
            a3, b3 = c.c3_g0
            e3_parts.append(E12[..., a3, :, :] * E1[..., b3, :, :])
        if c.c3_g1 is not None:
            a3, b3, s1 = c.c3_g1
            e3_parts.append(
                E12[..., a3, :, :] * E1[..., b3, :, :] - E12[..., s1, :, :]
            )
        if c.c3_g2 is not None:
            a3, b3, s1, s2 = c.c3_g2
            e3_parts.append(
                E12[..., a3, :, :] * E1[..., b3, :, :]
                - E12[..., s1, :, :]
                - E12[..., s2, :, :]
            )
        E_pool = E12 if not e3_parts else xp.concatenate([E12] + e3_parts, axis=-3)
        E_pool_T = xp.swapaxes(E_pool, -1, -2)

    # Build S_ext = [ones, S_flat, H_arm]
    if c.n_hub or c.fb_a is not None:
        s_parts = [xp.ones(shp + (1, n_atoms), dtype=dt), S_flat]
        if c.arm_w is not None:
            # H_arm[r] = sum_u m_blk[c_u, u] * Y^(w)[r, u] * E_pool[e, u, r]
            arm_mat = (
                Yp[..., c.arm_w, :, :]
                * E_pool_T[..., c.arm_e, :, :]
                * m_blk[c.arm_cu][:, None, :]
            )
            s_parts.append(xp.sum(arm_mat, axis=-1))
        S_ext = xp.concatenate(s_parts, axis=-2)

    feats = []
    if c.n_hub:
        H = S_ext[..., c.hub_cols[0], :]
        for col in c.hub_cols[1:]:
            H = H * S_ext[..., col, :]
        h_feat = _mm(xp, H.reshape((-1, n_atoms)), m_blk_t, prec, mm_fn).reshape(
            shp + (c.n_hub * c.n_blocks,)
        )
        feats.append(h_feat if c.h_all_used else h_feat[..., c.h_used])

    T = None
    if c.k_t_base > 0:
        t_parts = []
        if avoid_slice:
            for col_idx, export_groups in c.t_export_plan:
                powers_c = (
                    powers
                    if col_idx is None
                    else [p_mat[..., col_idx] for p_mat in powers]
                )
                for q_idx, p_tuple in export_groups:
                    R = xp.swapaxes(powers_c[q_idx], -1, -2)
                    g_len = len(p_tuple)
                    if g_len == 1:
                        L = powers_c[p_tuple[0]]
                        T_g = _mm(xp, L, R, prec, t_mm)[..., None, :, :]
                    else:
                        L = xp.concatenate([powers_c[p] for p in p_tuple], axis=-2)
                        T_g = _mm(xp, L, R, prec, t_mm).reshape(
                            shp + (g_len, n_atoms, n_atoms)
                        )
                    t_parts.append(T_g)
        else:
            for sel_c, n_c, blk_groups in c.t_plan:
                Yp_c = Yp if sel_c is None else Yp[..., sel_c]
                for q_idx, p_sel, g_len in blk_groups:
                    R = xp.swapaxes(Yp_c[..., q_idx, :, :], -1, -2)
                    if g_len == 1:
                        L = Yp_c[..., p_sel, :, :]
                        T_g = _mm(xp, L, R, prec, t_mm)[..., None, :, :]
                    else:
                        L = Yp_c if p_sel is None else Yp_c[..., p_sel, :, :]
                        L = L.reshape(shp + (g_len * n_atoms, n_c))
                        T_g = _mm(xp, L, R, prec, t_mm).reshape(
                            shp + (g_len, n_atoms, n_atoms)
                        )
                    t_parts.append(T_g)
        T_base = t_parts[0] if len(t_parts) == 1 else xp.concatenate(t_parts, axis=-3)
        if c.t_c5_plan:
            c5_parts = [T_base]
            for p_idx, t_src, c3_src in c.t_c5_plan:
                L_c5 = T_base[..., t_src, :, :] * m_blk[c3_src][:, None, :]
                g_len = int(t_src.shape[0])
                T_ext = _mm(
                    xp,
                    L_c5.reshape(shp + (g_len * n_atoms, n_atoms)),
                    powers[p_idx],
                    prec,
                    t_mm,
                ).reshape(shp + (g_len, n_atoms, n_atoms))
                c5_parts.append(T_ext)
            T = xp.concatenate(c5_parts, axis=-3)
        else:
            T = T_base

    if c.n_pair:
        p_parts = []
        if c.fa_a is not None:
            p_parts.append(Yp[..., c.fa_a, :, :] * T[..., c.fa_t1, :, :])
        if c.fb_a is not None:
            p_parts.append(
                Yp[..., c.fb_a, :, :]
                * T[..., c.fb_t1, :, :]
                * S_ext[..., c.fb_sp, :][..., :, None]
            )
        if c.fc_a is not None:
            p_parts.append(
                Yp[..., c.fc_a, :, :] * T[..., c.fc_t1, :, :] * T[..., c.fc_t2, :, :]
            )
        if c.cav_pair_groups:
            offdiag = (
                c.offdiag.astype(dt)
                if (c.offdiag is not None and c.offdiag.dtype != dt)
                else c.offdiag
            )
            for has_edge, n_wings, has_eL, g_a, g_ts, g_eL in c.cav_pair_groups:
                if has_edge:
                    M = Yp[..., g_a, :, :]
                    for ti in g_ts:
                        M = M * T[..., ti, :, :]
                else:
                    M = T[..., g_ts[0], :, :] * offdiag
                    for ti in g_ts[1:]:
                        M = M * T[..., ti, :, :]
                if has_eL:
                    M = M * E_pool[..., g_eL, :, :]
                p_parts.append(M)

        terms = p_parts[0] if len(p_parts) == 1 else xp.concatenate(p_parts, axis=-3)
        pmask_t = c.pmask_t.astype(dt) if c.pmask_t.dtype != dt else c.pmask_t
        G = _mm(
            xp, terms.reshape((-1, n_atoms * n_atoms)), pmask_t, prec, mm_fn
        ).reshape(shp + (c.n_pair * c.n_mask,))
        feats.append(G if c.p_all_used else G[..., c.p_used])

    if c.n_bi_L:
        # Two-sided cavity pairs: one dense bilinear GEMM Q_dyn @ R_dyn^T replaces
        # per-symbol (B, N, N) materialization.  Q rows carry the edge/wings and
        # the simpler cavity E_L (row mask on u); R rows carry the richer cavity
        # E_R transposed (column mask on v) and are independent of w_uv and T.
        offdiag = (
            c.offdiag.astype(dt)
            if (c.offdiag is not None and c.offdiag.dtype != dt)
            else c.offdiag
        )
        q_parts = []
        for has_edge, n_wings, g_a, g_ts, g_eL, g_cu in c.bi_L_groups:
            if has_edge:
                M = (
                    Yp[..., g_a, :, :]
                    * E_pool[..., g_eL, :, :]
                    * m_blk[g_cu][:, :, None]
                )
                for ti in g_ts:
                    M = M * T[..., ti, :, :]
            else:
                M = (
                    T[..., g_ts[0], :, :]
                    * offdiag
                    * E_pool[..., g_eL, :, :]
                    * m_blk[g_cu][:, :, None]
                )
                for ti in g_ts[1:]:
                    M = M * T[..., ti, :, :]
            q_parts.append(M)
        Q_dyn = q_parts[0] if len(q_parts) == 1 else xp.concatenate(q_parts, axis=-3)
        R_dyn = E_pool_T[..., c.bi_r_eR, :, :] * m_blk[c.bi_r_cv][:, None, :]
        Q_flat = Q_dyn.reshape(shp + (c.n_bi_L, n_atoms * n_atoms))
        R_flat_t = xp.swapaxes(
            R_dyn.reshape(shp + (c.n_bi_R, n_atoms * n_atoms)), -1, -2
        )
        # Both operands are dynamic traced tensors: t_mm resolves to the
        # export-safe HIGHEST-precision matmul during symbolic ONNX tracing.
        B_mat = _mm(xp, Q_flat, R_flat_t, prec, t_mm).reshape(
            shp + (c.n_bi_L * c.n_bi_R,)
        )
        feats.append(B_mat if c.bi_all_used else B_mat[..., c.bi_used])

    feat = feats[0] if len(feats) == 1 else xp.concatenate(feats, axis=-1)
    bounds = np.abs(feat) if track_bounds else None

    if c.ring_layers:
        f1 = None
        f1_abs = None
        for lyr, w_prev_raw, pa, pb in c.ring_layers:
            w_prev = w_prev_raw.astype(dt) if w_prev_raw.dtype != dt else w_prev_raw
            if lyr == 2:
                f1 = _mm(xp, feat.reshape((-1, feat.shape[-1])), w_prev, prec, mm_fn).reshape(
                    shp + (w_prev.shape[1],)
                )
                prod = f1[..., pa] * f1[..., pb]
                if track_bounds:
                    f1_abs = np.abs(bounds) @ np.abs(w_prev)
                    prod_abs = f1_abs[..., pa] * f1_abs[..., pb]
                    bounds = np.concatenate([bounds, prod_abs], axis=-1)
            else:
                fp = _mm(xp, feat.reshape((-1, feat.shape[-1])), w_prev, prec, mm_fn).reshape(
                    shp + (w_prev.shape[1],)
                )
                prod = f1[..., pa] * fp[..., pb]
                if track_bounds:
                    fp_abs = np.abs(bounds) @ np.abs(w_prev)
                    prod_abs = f1_abs[..., pa] * fp_abs[..., pb]
                    bounds = np.concatenate([bounds, prod_abs], axis=-1)
            feat = xp.concatenate([feat, prod], axis=-1)

    if track_bounds:
        return feat, bounds
    return feat


def _forward(
    xp,
    y,
    c: _Consts,
    prec=None,
    mm_fn=None,
    active_mm_fn=None,
    avoid_slice: bool = False,
):
    """Evaluate the compiled orbits for ``y`` of shape ``(..., D)`` -> ``(..., n_out)``."""
    feat = _forward_features(
        xp, y, c, prec=prec, mm_fn=mm_fn, active_mm_fn=active_mm_fn, avoid_slice=avoid_slice
    )
    dt = y.dtype
    shp = y.shape[:-1]
    w = c.w.astype(dt) if c.w.dtype != dt else c.w
    return _mm(xp, feat.reshape((-1, feat.shape[-1])), w, prec, mm_fn).reshape(
        shp + (c.n_out,)
    )


class StarChordPlan:
    """Compiled Hub-Spoke-Chord / Cavity / Incremental-Ring program plus the
    bookkeeping needed to stitch it with a fallback evaluator or fold readout weights."""

    __slots__ = (
        "eval_fn", "eval_features_fn", "readout_w", "max_abs_w",
        "sc_slots", "rem_slots", "rem_rows", "saved_monos",
        "stitch_perm", "k_t", "p_max", "n_hub_products", "n_pair_terms",
        "family_counts", "block_sizes", "max_verify_err",
    )

    def __init__(self, **kw: Any) -> None:
        for name in self.__slots__:
            setattr(self, name, kw[name])

    @property
    def n_sc(self) -> int:
        return int(self.sc_slots.size)

    @property
    def n_rem(self) -> int:
        return int(self.rem_slots.size)


def _chunked_orbit_ref(rows_u8: np.ndarray, logy: np.ndarray) -> float:
    m = rows_u8.shape[0]
    if m <= 65536:
        return float(np.exp(rows_u8.astype(np.float64) @ logy).sum())
    acc = 0.0
    for a in range(0, m, 65536):
        b = min(a + 65536, m)
        acc += float(np.exp(rows_u8[a:b].astype(np.float64) @ logy).sum())
    return acc


def compile_star_chord_irred(
    flat_u8: np.ndarray,
    orbit_len: np.ndarray,
    irr_exps_u8: np.ndarray,
    irr_orb_lens: np.ndarray,
    dtype: Any = None,
) -> Optional[StarChordPlan]:
    """Compile the irreducible orbits ``(irr_exps_u8, irr_orb_lens)``.

    ``flat_u8`` / ``orbit_len`` describe the complete (deduplicated) basis and
    are only used to infer the atom blocks.  Returns ``None`` when no orbit can
    be compiled; otherwise ``eval_fn`` maps ``(..., D)`` to ``(..., n_sc)`` in
    the order of ``sc_slots`` (indices into the irreducible orbit list).
    """
    import jax
    import jax.numpy as jnp

    if flat_u8.shape[1] == 0 or irr_orb_lens.size == 0 or irr_exps_u8.shape[0] == 0:
        return None

    tri, pair_idx = _pair_layout((1 + math.isqrt(1 + 8 * flat_u8.shape[1])) // 2)
    n_atoms = int(tri.shape[0])
    iu, ju = np.triu_indices(n_atoms, k=1)
    block_of, block_sizes = _infer_atom_blocks(flat_u8, orbit_len, tri)

    n_irr = int(irr_orb_lens.size)
    m_irr = int(irr_orb_lens.sum())
    if not _star_chord_compression_is_profitable(m_irr, n_irr):
        return None
    max_irr_deg = max(1, int(irr_exps_u8.sum(axis=1).max()))
    offsets = np.zeros(n_irr + 1, dtype=np.int64)
    np.cumsum(irr_orb_lens, out=offsets[1:])

    classic_cands: Dict[int, tuple] = {}
    ext_cands: Dict[int, tuple] = {}
    compiler = _SymbolicOrbitCompiler()

    for slot in range(n_irr):
        e0 = irr_exps_u8[offsets[slot]]
        olen = int(irr_orb_lens[slot])
        spec = _classify_orbit(e0, olen, iu, ju, block_of, block_sizes)
        if spec is not None:
            classic_cands[slot] = spec
            continue
        ext = _classify_extended_orbit(
            e0, olen, iu, ju, block_of, block_sizes, compiler
        )
        if ext is not None:
            ext_cands[slot] = ext

    if not classic_cands and not ext_cands:
        return None

    # Precompute exact FP64 references on two independent random points ONCE.
    rng = np.random.default_rng(0x57A2C40D)
    tests = [rng.uniform(0.25, 0.95, size=int(irr_exps_u8.shape[1])) for _ in range(2)]
    all_init_slots = sorted(set(classic_cands) | set(ext_cands))
    refs: List[Dict[int, float]] = [{}, {}]
    for ti, y in enumerate(tests):
        logy = np.log(y)
        for slot in all_init_slots:
            rows = irr_exps_u8[offsets[slot] : offsets[slot + 1]]
            refs[ti][slot] = _chunked_orbit_ref(rows, logy)

    is_fp32 = dtype is not None and jnp.dtype(dtype) == jnp.float32
    max_cond_limit = _FP32_MAX_COND if is_fp32 else _FP64_MAX_COND

    max_err = 0.0
    while True:
        candidate_saved = int(sum(irr_orb_lens[s] for s in set(classic_cands) | set(ext_cands)))
        consts = _build_consts(
            classic_cands,
            ext_cands,
            compiler,
            block_of,
            pair_idx,
            saved_monos=candidate_saved,
            max_irr_deg=max_irr_deg,
        )
        if consts is None:
            return None
        slots = sorted(set(classic_cands) | set(ext_cands))
        bad = []
        iter_max_err = 0.0
        w_abs = np.abs(consts.w)
        for ti, y in enumerate(tests):
            feat, feat_abs = _forward_features(np, y, consts, track_bounds=True)
            got = feat @ consts.w
            abs_got = feat_abs @ w_abs
            for col, slot in enumerate(slots):
                ref = refs[ti][slot]
                err = abs(float(got[col]) - ref) / max(1.0, abs(ref))
                cond = float(abs_got[col]) / max(1e-30, abs(ref))
                cond_ok = (slot in classic_cands) or (cond <= max_cond_limit)
                if not (err <= VERIFY_RTOL and cond_ok):
                    bad.append(slot)
                else:
                    iter_max_err = max(iter_max_err, err)
        if not bad:
            max_err = iter_max_err
            break
        for slot in sorted(set(bad)):
            classic_cands.pop(slot, None)
            ext_cands.pop(slot, None)
        if not classic_cands and not ext_cands:
            return None

    sc_slots = np.asarray(sorted(set(classic_cands) | set(ext_cands)), dtype=np.int32)
    rem_slots = np.setdiff1d(np.arange(n_irr, dtype=np.int32), sc_slots)
    rem_rows = (
        np.concatenate([np.arange(offsets[s], offsets[s + 1]) for s in rem_slots.tolist()]).astype(
            np.int64
        )
        if rem_slots.size
        else np.zeros(0, dtype=np.int64)
    )
    stitch = np.empty(n_irr, dtype=np.int32)
    stitch[sc_slots] = np.arange(sc_slots.size, dtype=np.int32)
    stitch[rem_slots] = sc_slots.size + np.arange(rem_slots.size, dtype=np.int32)

    family_counts: Dict[str, int] = {}
    for slot in sc_slots.tolist():
        name = classic_cands[slot][0] if slot in classic_cands else ext_cands[slot][0]
        family_counts[name] = family_counts.get(name, 0) + 1

    max_abs_w = float(np.max(np.abs(consts.w))) if consts.w.size else 0.0

    def _to_jnp(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.floating):
                return jnp.asarray(obj, dtype=dtype) if dtype is not None else jnp.asarray(obj)
            return jnp.asarray(obj)
        if isinstance(obj, tuple):
            return tuple(_to_jnp(x) for x in obj)
        return obj

    with jax.ensure_compile_time_eval():
        jconsts = _Consts()
        for name in _Consts.__slots__:
            val = getattr(consts, name) if hasattr(consts, name) else None
            setattr(jconsts, name, _to_jnp(val))
        readout_w = jconsts.w

    from jaxpip.descriptor._plan import (
        _mm_hi,
        _mm_hi_export_safe,
        has_jvp_tracer,
        is_export_or_symbolic_tracing,
    )

    def eval_features_fn(y: jax.Array) -> jax.Array:
        if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
            return _forward_features(
                jnp,
                y,
                jconsts,
                mm_fn=_mm_hi,
                active_mm_fn=_mm_hi_export_safe,
                avoid_slice=True,
            )
        return _forward_features(jnp, y, jconsts, mm_fn=_mm_hi)

    def eval_fn(y: jax.Array) -> jax.Array:
        feat = eval_features_fn(y)
        dt = y.dtype
        shp = y.shape[:-1]
        w = readout_w.astype(dt) if readout_w.dtype != dt else readout_w
        return _mm_hi(feat.reshape((-1, feat.shape[-1])), w).reshape(shp + (jconsts.n_out,))

    return StarChordPlan(
        eval_fn=eval_fn,
        eval_features_fn=eval_features_fn,
        readout_w=readout_w,
        max_abs_w=max_abs_w,
        sc_slots=sc_slots,
        rem_slots=rem_slots,
        rem_rows=rem_rows,
        saved_monos=int(irr_orb_lens[sc_slots].sum()),
        stitch_perm=stitch,
        k_t=int(consts.k_t),
        p_max=int(consts.p_max),
        n_hub_products=int(consts.n_hub),
        n_pair_terms=int(consts.n_pair + consts.n_bi_L),
        family_counts=family_counts,
        block_sizes=block_sizes,
        max_verify_err=max_err,
    )
