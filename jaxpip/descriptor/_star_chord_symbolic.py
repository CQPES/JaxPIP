"""Atom-block inference and exact symbolic orbit classification."""

from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Classic six connected <=4-atom families (fast path and reporting).
FAMILY_NAMES = {
    (2, 1, (1, 1)): "k2_e1",
    (3, 2, (1, 1, 2)): "k3_e2",
    (3, 3, (2, 2, 2)): "k3_e3",
    (4, 3, (1, 1, 1, 3)): "k4_e3",
    (4, 4, (1, 2, 2, 3)): "k4_e4",
    (4, 5, (2, 2, 3, 3)): "k4_e5",
}

VERIFY_RTOL = 1e-13
_MAX_SAMPLE_ROWS = 1024
_MAX_EXT_VERTS = 8
_MAX_RING_COMPS = 4
_MAX_K4_WORK = 50_000_000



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


def _classify_k4_clique(
    e0: np.ndarray,
    orb_len: int,
    iu: np.ndarray,
    ju: np.ndarray,
    block_of: np.ndarray,
    block_sizes: np.ndarray,
    *,
    max_work: int = _MAX_K4_WORK,
) -> Optional[Tuple[str, Tuple[int, ...], Tuple[int, int, int], float, int]]:
    """Classify a complete 6-edge 4-clique ``K_4`` orbit for zero-cancellation contraction.

    Because all six edge exponents are strictly positive and ``Y_uu = 0``, any
    vertex coincidence vanishes identically: the unrestricted sum over
    ``B_{b0} x B_{b1} x B_{b2} x B_{b3}`` equals ``|Aut(K_4)|`` times the exact
    distinct-vertex orbit sum with zero inclusion-exclusion subtraction (condition
    number identically ``1.0``).

    Returns ``("k4_e6", (b0, b1, b2, b3, s2, c12, c23), (s1, s3, c31), 1 / |Aut|, max_power)``
    or ``None`` if ``e0`` is not a complete ``K_4``, fails the completeness check,
    or exceeds the ``O(M0 * M1 * M2 * M3)`` work cap.
    """
    nz = np.flatnonzero(e0)
    if nz.size != 6:
        return None
    i_nz = iu[nz]
    j_nz = ju[nz]
    verts = sorted(set(i_nz.tolist()) | set(j_nz.tolist()))
    if len(verts) != 4:
        return None
    pos = {v: i for i, v in enumerate(verts)}
    a_mat = [[0] * 4 for _ in range(4)]
    for t, i, j in zip(nz.tolist(), i_nz.tolist(), j_nz.tolist()):
        a_mat[pos[i]][pos[j]] = a_mat[pos[j]][pos[i]] = int(e0[t])
    blocks = [int(block_of[v]) for v in verts]

    n_aut = 0
    for perm in itertools.permutations(range(4)):
        if all(blocks[perm[i]] == blocks[i] for i in range(4)) and all(
            a_mat[perm[i]][perm[j]] == a_mat[i][j] for i in range(4) for j in range(4)
        ):
            n_aut += 1

    n_tuples = 1
    for c in sorted(set(blocks)):
        m_c = blocks.count(c)
        n_tuples *= int(np.prod(np.arange(block_sizes[c] - m_c + 1, block_sizes[c] + 1)))
    if orb_len * n_aut != n_tuples:
        return None

    m_work = 1
    for c in blocks:
        m_work *= int(block_sizes[c])
    if max_work > 0 and m_work > max_work:
        return None

    # Orient (v0, v1, v2, v3) to minimize the outer-loop block size M0 and maximize
    # core-GEMM sharing on (b0, b1, b2, b3, s2, c12, c23) (preferring exponents == 1).
    best = None
    for v0, v1, v2, v3 in itertools.permutations(range(4)):
        b0, b1, b2, b3 = blocks[v0], blocks[v1], blocks[v2], blocks[v3]
        s1 = a_mat[v0][v1]
        s2 = a_mat[v0][v2]
        s3 = a_mat[v0][v3]
        c12 = a_mat[v1][v2]
        c23 = a_mat[v2][v3]
        c31 = a_mat[v3][v1]
        core = (b0, b1, b2, b3, s2, c12, c23)
        outer = (s1, s3, c31)
        rank = (
            int(block_sizes[b0]),
            max(s2, c12, c23),
            s2 + c12 + c23,
            int(block_sizes[b2]),
            core,
            outer,
        )
        if best is None or rank < best[0]:
            best = (rank, core, outer)

    _, core_key, outer_key = best
    max_power = max(core_key[4], core_key[5], core_key[6], outer_key[0], outer_key[1], outer_key[2])
    return "k4_e6", core_key, outer_key, 1.0 / n_aut, max_power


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
