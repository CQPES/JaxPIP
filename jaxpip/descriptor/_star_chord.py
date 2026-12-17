"""Hub-Spoke-Chord O(N^3) algebraic contraction compiler for irreducible orbits.

Irreducible orbits whose monomial support is a small graph of treewidth <= 2
(edge, 2-star, triangle, 3-star, paw, diamond) are rewritten as closed-form
sums over atom-block spoke power sums ``S`` and two-path matrices ``T``:

    S[p, c, h]       = sum_{u in B_c} Yp[h, u]
    T[p, q, c][i, l] = sum_{j in B_c} Yp[i, j] * Yq[l, j]

where ``Yp`` is the elementwise p-th power of the zero-diagonal symmetric pair
matrix, so vertices joined by an edge are automatically distinct.  Further
coincidences (two leaves of a star being the same atom, the two wings of a
diamond, ...) are removed by inclusion-exclusion rather than by masks.

Every candidate orbit is checked against its flat monomial sum on two random
float64 points before it is accepted; anything that fails, or that is not one
of the six families, is reported in ``rem_slots`` for the caller's fallback.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# (k, n_edges, sorted vertex degrees) -> family name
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
            [np.full(int(offsets[k + 1] - offsets[k]), i, dtype=np.int64) for i, k in enumerate(picked)]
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

    # Wraparound int64 hashes of the sampled rows.  Modular addition is
    # associative, so a row permuted by ``sigma`` hashes to ``rows @ hv[sigma]``
    # without any gather, and the hash is independent of summation order.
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
        # Exact: equal hashes must be equal rows of the same orbit.
        return bool(
            np.all(orb_sorted[pos] == row_orb) and np.array_equal(rows_sorted[pos], rows[:, sigma])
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
    """Classify the orbit whose first monomial is ``e0``.

    Returns ``(family, hub_spec_or_None, pair_spec_or_None, 1 / |Aut|, max_power)``
    or ``None`` when the orbit is not one of the six families or fails the
    necessary completeness check ``orbit_len * |Aut| == number of tuples``.

    ``hub_spec`` is ``(c_hub, [(coef, ((power, block), ...)), ...])`` and
    ``pair_spec`` is ``(c0, c1, [(coef, (edge_power, (p, q, c_wing) | None,
    (power, block) | None, (p, q, c_wing) | None)), ...])``.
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
        # Canonical choice of the wing vertex w (the one summed inside T) so
        # that orbits sharing exponents also share two-path matrices.
        best = None
        for w in verts:
            rest = [v for v in verts if v != w]
            for u0, u1 in (rest, rest[::-1]):
                cand = (
                    a_mat[pos[u0]][pos[u1]], blocks[pos[w]], wing(u0, u1, w),
                    blocks[pos[u0]], blocks[pos[u1]], u0, u1,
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
            terms.append((-1, (a_e, (wg0[0] + wg1[0], wg0[1] + wg1[1], wg0[2]), None, None)))
        pair_spec = (blocks[pos[u0]], blocks[pos[u1]], terms)

    max_power = 0
    if hub_spec is not None:
        # Hub factors are (power, block); one-factor terms are (factor,).
        for _, factors in hub_spec[1]:
            for f in factors:
                max_power = max(max_power, f[0])
    if pair_spec is not None:
        # Pair factors are (edge_power, wing|None, spoke|None, wing|None).
        for _, factors in pair_spec[2]:
            max_power = max(max_power, factors[0])
            for w in (factors[1], factors[3]):
                if w is not None:
                    max_power = max(max_power, w[0], w[1])
            if factors[2] is not None:
                max_power = max(max_power, factors[2][0])
    return FAMILY_NAMES[key], hub_spec, pair_spec, 1.0 / n_aut, max_power


class _Consts:
    """Static arrays of one compiled Star-Chord program (backend agnostic)."""

    __slots__ = (
        "pair_idx", "p_max", "n_blocks", "m_blk_t",
        "n_hub", "hub_cols", "h_used", "h_all_used",
        "n_pair", "k_t", "t_plan", "t_export_plan",
        "fa_a", "fa_t1",
        "fb_a", "fb_t1", "fb_sp",
        "fc_a", "fc_t1", "fc_t2",
        "pmask_t", "n_mask", "p_used", "p_all_used",
        "w", "n_out",
    )


def _compact_selector(indices: List[int], full_len: int) -> Any:
    """Return ``None`` (full range), ``slice`` (contiguous), or ``int32`` array."""
    if len(indices) == full_len and indices == list(range(full_len)):
        return None
    if indices == list(range(indices[0], indices[-1] + 1)):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return np.asarray(indices, dtype=np.int32)


def _build_consts(
    cands: Dict[int, Tuple[str, Any, Any, float, int]],
    block_of: np.ndarray,
    pair_idx: np.ndarray,
) -> _Consts:
    n_blocks = int(block_of.max()) + 1
    n_atoms = int(pair_idx.shape[0])
    c = _Consts()
    c.pair_idx = pair_idx
    c.n_blocks = n_blocks
    m_blk = np.zeros((n_blocks, n_atoms), dtype=np.float64)
    m_blk[block_of, np.arange(n_atoms)] = 1.0
    c.m_blk_t = np.ascontiguousarray(m_blk.T)

    hub_map: Dict[tuple, int] = {}
    t_set: set[tuple] = set()
    mask_map: Dict[tuple, int] = {}
    entries: List[Tuple[int, int, float]] = []  # (feature row, orbit column, weight)
    raw_pair_notes: List[Tuple[int, Any, Any, int, int, int, float]] = []
    slots = sorted(cands)
    col_of = {s: i for i, s in enumerate(slots)}
    p_max = 1
    for slot in slots:
        _, hub_spec, pair_spec, inv_aut, _ = cands[slot]
        if hub_spec is not None:
            c_hub, terms = hub_spec
            for coef, factors in terms:
                key = tuple(sorted(factors))
                tid = hub_map.setdefault(key, len(hub_map))
                p_max = max(p_max, *(f[0] for f in key))
                entries.append((tid * n_blocks + c_hub, col_of[slot], coef * inv_aut))
        else:
            c0, c1, terms = pair_spec
            mid = mask_map.setdefault((c0, c1), len(mask_map))
            for coef, factors in terms:
                a_e, wg, sp, wg2 = factors
                for w in (wg, wg2):
                    if w is not None:
                        t_set.add(w)
                        p_max = max(p_max, w[0], w[1])
                sid = -1
                if sp is not None:
                    sid = 1 + (sp[0] - 1) * n_blocks + sp[1]
                    p_max = max(p_max, sp[0])
                p_max = max(p_max, a_e)
                raw_pair_notes.append((a_e, wg, wg2, sid, mid, slot, coef * inv_aut))

    # Order T triples by (blk_c, q, p) so grouped block-sliced GEMMs concatenate
    # directly into T with zero runtime permutation.
    t_keys = sorted(t_set, key=lambda k: (k[2], k[1], k[0]))
    t_map = {k: i for i, k in enumerate(t_keys)}
    c.k_t = len(t_keys)

    # Order pair terms as disjoint [Form A, Form B, Form C] so _forward computes
    # each group directly with zero where-masks and zero runtime reordering.
    #   Form A: ~has_t2 & ~has_spoke   (a_e, t1, -1, -1)
    #   Form B: ~has_t2 &  has_spoke   (a_e, t1, -1, sid)
    #   Form C:  has_t2 & ~has_spoke   (a_e, t1, t2, -1)
    pair_key_set: set[tuple] = set()
    resolved_notes: List[Tuple[tuple, int, int, float]] = []
    for a_e, wg, wg2, sid, mid, slot, wt in raw_pair_notes:
        t1 = t_map[wg] if wg is not None else -1
        t2 = t_map[wg2] if wg2 is not None else -1
        if t1 < 0 or (t2 >= 0 and sid >= 0):
            raise AssertionError(f"Unsupported pair term shape: {(a_e, t1, t2, sid)}")
        pkey = (a_e, t1, t2, sid)
        pair_key_set.add(pkey)
        resolved_notes.append((pkey, mid, slot, wt))

    keys_a = sorted(k for k in pair_key_set if k[2] < 0 and k[3] < 0)
    keys_b = sorted(k for k in pair_key_set if k[2] < 0 and k[3] >= 0)
    keys_c = sorted(k for k in pair_key_set if k[2] >= 0 and k[3] < 0)
    keys = keys_a + keys_b + keys_c
    pair_map = {k: i for i, k in enumerate(keys)}

    c.p_max = p_max
    c.n_hub = len(hub_map)
    c.n_pair = len(keys)
    c.n_mask = len(mask_map)
    n_hub_rows = c.n_hub * n_blocks
    n_pair_rows = c.n_pair * c.n_mask if c.n_pair else 0
    c.n_out = len(slots)
    w = np.zeros((n_hub_rows + n_pair_rows, c.n_out), dtype=np.float64)
    for row, col, wt in entries:
        w[row, col] += wt

    w_parts = []
    if c.n_hub:
        arity = max(len(k) for k in hub_map)
        hub_idx = np.zeros((c.n_hub, arity), dtype=np.int32)
        for key, tid in hub_map.items():
            for r, (power, blk) in enumerate(sorted(key)):
                hub_idx[tid, r] = 1 + (power - 1) * n_blocks + blk  # row 0 of S_ext is the constant 1
        c.hub_cols = tuple(np.ascontiguousarray(hub_idx[:, r]) for r in range(arity))
        h_used = np.flatnonzero(np.any(w[:n_hub_rows] != 0.0, axis=1)).astype(np.int32)
        c.h_used = h_used
        c.h_all_used = bool(h_used.size == n_hub_rows)
        w_parts.append(w[:n_hub_rows][h_used])
    else:
        c.hub_cols = ()
        c.h_used = None
        c.h_all_used = True

    if c.n_pair:
        for pkey, mid, slot, wt in resolved_notes:
            w[n_hub_rows + pair_map[pkey] * c.n_mask + mid, col_of[slot]] += wt

        # Group T triples by (blk_c -> q_idx -> sorted p_idx list) with inner dim |B_c|.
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

        masks = np.zeros((c.n_mask, n_atoms * n_atoms), dtype=np.float64)
        for (c0, c1), mid in mask_map.items():
            masks[mid] = (m_blk[c0][:, None] * m_blk[c1][None, :]).reshape(-1)
        c.pmask_t = np.ascontiguousarray(masks.T)
        p_used = np.flatnonzero(np.any(w[n_hub_rows:] != 0.0, axis=1)).astype(np.int32)
        c.p_used = p_used
        c.p_all_used = bool(p_used.size == n_pair_rows)
        w_parts.append(w[n_hub_rows:][p_used])
    else:
        c.t_plan = ()
        c.t_export_plan = ()
        c.fa_a = c.fa_t1 = None
        c.fb_a = c.fb_t1 = c.fb_sp = None
        c.fc_a = c.fc_t1 = c.fc_t2 = None
        c.pmask_t = None
        c.p_used = None
        c.p_all_used = True

    c.w = np.ascontiguousarray(
        w_parts[0] if len(w_parts) == 1 else np.concatenate(w_parts, axis=0)
    )
    return c


def _mm(xp, a, b, prec, mm_fn=None):
    if mm_fn is not None:
        return mm_fn(a, b)
    if prec is not None:
        return xp.matmul(a, b, precision=prec)
    return xp.matmul(a, b)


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
    dt = y.dtype
    shp = y.shape[:-1]
    n_atoms = int(c.pair_idx.shape[0])
    y_pad = xp.concatenate([xp.zeros(shp + (1,), dtype=dt), y], axis=-1)
    Y1 = y_pad[..., c.pair_idx]  # (..., N, N), exactly 0 on the diagonal
    powers = [Y1]
    for _ in range(1, c.p_max):
        powers.append(powers[-1] * Y1)
    Yp = xp.stack(powers, axis=-3)  # (..., P, N, N), Yp[..., p - 1] == Y^(p)

    m_blk_t = c.m_blk_t.astype(dt) if c.m_blk_t.dtype != dt else c.m_blk_t
    if c.n_hub or c.fb_a is not None:
        S = _mm(xp, Yp.reshape((-1, n_atoms)), m_blk_t, prec, mm_fn).reshape(
            shp + (c.p_max, n_atoms, c.n_blocks)
        )
        S_flat = xp.moveaxis(S, -1, -2).reshape(shp + (c.p_max * c.n_blocks, n_atoms))
        S_ext = xp.concatenate(
            [xp.ones(shp + (1, n_atoms), dtype=dt), S_flat], axis=-2
        )

    feats = []
    if c.n_hub:
        H = S_ext[..., c.hub_cols[0], :]
        for col in c.hub_cols[1:]:
            H = H * S_ext[..., col, :]
        h_feat = _mm(xp, H.reshape((-1, n_atoms)), m_blk_t, prec, mm_fn).reshape(
            shp + (c.n_hub * c.n_blocks,)
        )
        feats.append(h_feat if c.h_all_used else h_feat[..., c.h_used])

    if c.n_pair:
        t_parts = []
        t_mm = active_mm_fn if active_mm_fn is not None else mm_fn
        if avoid_slice:
            # Export-safe path: avoid lax.slice on dynamic tensors (whose VJP is
            # lax.pad, which breaks jax2onnx symbolic batch lowering) and route
            # two-variable matmuls through t_mm (avoiding dot_general lhs_contract=(0,)).
            for col_idx, export_groups in c.t_export_plan:
                powers_c = (
                    powers
                    if col_idx is None
                    else [p_mat[..., col_idx] for p_mat in powers]
                )
                for q_idx, p_tuple in export_groups:
                    R = xp.swapaxes(powers_c[q_idx], -1, -2)  # (..., n_c, N)
                    g_len = len(p_tuple)
                    if g_len == 1:
                        L = powers_c[p_tuple[0]]  # (..., N, n_c)
                        T_g = _mm(xp, L, R, prec, t_mm)[..., None, :, :]
                    else:
                        L = xp.concatenate(
                            [powers_c[p] for p in p_tuple], axis=-2
                        )
                        T_g = _mm(xp, L, R, prec, t_mm).reshape(
                            shp + (g_len, n_atoms, n_atoms)
                        )
                    t_parts.append(T_g)
        else:
            for sel_c, n_c, blk_groups in c.t_plan:
                Yp_c = Yp if sel_c is None else Yp[..., sel_c]  # (..., P, N, n_c)
                for q_idx, p_sel, g_len in blk_groups:
                    R = xp.swapaxes(Yp_c[..., q_idx, :, :], -1, -2)  # (..., n_c, N)
                    if g_len == 1:
                        L = Yp_c[..., p_sel, :, :]  # (..., N, n_c)
                        T_g = _mm(xp, L, R, prec, t_mm)[..., None, :, :]
                    else:
                        L = Yp_c if p_sel is None else Yp_c[..., p_sel, :, :]
                        L = L.reshape(shp + (g_len * n_atoms, n_c))
                        T_g = _mm(xp, L, R, prec, t_mm).reshape(
                            shp + (g_len, n_atoms, n_atoms)
                        )
                    t_parts.append(T_g)
        T = t_parts[0] if len(t_parts) == 1 else xp.concatenate(t_parts, axis=-3)

        p_parts = []
        if c.fa_a is not None:
            p_parts.append(Yp[..., c.fa_a, :, :] * T[..., c.fa_t1, :, :])
        if c.fb_a is not None:
            # Spoke sums are indexed by the hub u0 (axis -2) and broadcast over u1.
            p_parts.append(
                Yp[..., c.fb_a, :, :]
                * T[..., c.fb_t1, :, :]
                * S_ext[..., c.fb_sp, :][..., :, None]
            )
        if c.fc_a is not None:
            p_parts.append(
                Yp[..., c.fc_a, :, :] * T[..., c.fc_t1, :, :] * T[..., c.fc_t2, :, :]
            )
        terms = p_parts[0] if len(p_parts) == 1 else xp.concatenate(p_parts, axis=-3)
        pmask_t = c.pmask_t.astype(dt) if c.pmask_t.dtype != dt else c.pmask_t
        G = _mm(
            xp, terms.reshape((-1, n_atoms * n_atoms)), pmask_t, prec, mm_fn
        ).reshape(shp + (c.n_pair * c.n_mask,))
        feats.append(G if c.p_all_used else G[..., c.p_used])

    feat = feats[0] if len(feats) == 1 else xp.concatenate(feats, axis=-1)
    w = c.w.astype(dt) if c.w.dtype != dt else c.w
    return _mm(xp, feat.reshape((-1, feat.shape[-1])), w, prec, mm_fn).reshape(
        shp + (c.n_out,)
    )


class StarChordPlan:
    """Compiled Star-Chord program plus the bookkeeping needed to stitch it
    with a fallback evaluator for the rejected orbits."""

    __slots__ = (
        "eval_fn", "sc_slots", "rem_slots", "rem_rows", "saved_monos",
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
    offsets = np.zeros(n_irr + 1, dtype=np.int64)
    np.cumsum(irr_orb_lens, out=offsets[1:])
    cands: Dict[int, tuple] = {}
    for slot in range(n_irr):
        spec = _classify_orbit(
            irr_exps_u8[offsets[slot]], int(irr_orb_lens[slot]), iu, ju, block_of, block_sizes
        )
        if spec is not None:
            cands[slot] = spec
    if not cands:
        return None

    # Mandatory FP64 identity check on two independent random points; orbits
    # that fail are dropped and the program is rebuilt without them.
    rng = np.random.default_rng(0x57A2C40D)
    tests = [rng.uniform(0.25, 0.95, size=int(irr_exps_u8.shape[1])) for _ in range(2)]
    max_err = 0.0
    while True:
        consts = _build_consts(cands, block_of, pair_idx)
        bad = []
        iter_max_err = 0.0
        for y in tests:
            got = _forward(np, y, consts)
            logy = np.log(y)
            for col, slot in enumerate(sorted(cands)):
                rows = irr_exps_u8[offsets[slot] : offsets[slot + 1]]
                ref = float(np.exp(rows.astype(np.float64) @ logy).sum())
                err = abs(float(got[col]) - ref) / max(1.0, abs(ref))
                if not (err <= VERIFY_RTOL):
                    bad.append(slot)
                else:
                    iter_max_err = max(iter_max_err, err)
        if not bad:
            max_err = iter_max_err
            break
        for slot in sorted(set(bad)):
            del cands[slot]
        if not cands:
            return None

    sc_slots = np.asarray(sorted(cands), dtype=np.int32)
    rem_slots = np.setdiff1d(np.arange(n_irr, dtype=np.int32), sc_slots)
    rem_rows = np.concatenate(
        [np.arange(offsets[s], offsets[s + 1]) for s in rem_slots.tolist()]
    ).astype(np.int64) if rem_slots.size else np.zeros(0, dtype=np.int64)
    stitch = np.empty(n_irr, dtype=np.int32)
    stitch[sc_slots] = np.arange(sc_slots.size, dtype=np.int32)
    stitch[rem_slots] = sc_slots.size + np.arange(rem_slots.size, dtype=np.int32)

    family_counts: Dict[str, int] = {}
    for slot in sc_slots.tolist():
        name = cands[slot][0]
        family_counts[name] = family_counts.get(name, 0) + 1

    def _to_jnp(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.floating):
                return jnp.asarray(obj, dtype=dtype) if dtype is not None else jnp.asarray(obj)
            return jnp.asarray(obj)
        if isinstance(obj, tuple):
            return tuple(_to_jnp(x) for x in obj)
        return obj

    jconsts = _Consts()
    for name in _Consts.__slots__:
        val = getattr(consts, name) if hasattr(consts, name) else None
        setattr(jconsts, name, _to_jnp(val))

    from jaxpip.descriptor._plan import (
        _mm_hi,
        _mm_hi_export_safe,
        has_jvp_tracer,
        is_export_or_symbolic_tracing,
    )

    def eval_fn(y: jax.Array) -> jax.Array:
        if is_export_or_symbolic_tracing(y) and not has_jvp_tracer(y):
            return _forward(
                jnp,
                y,
                jconsts,
                mm_fn=_mm_hi,
                active_mm_fn=_mm_hi_export_safe,
                avoid_slice=True,
            )
        return _forward(jnp, y, jconsts, mm_fn=_mm_hi)

    return StarChordPlan(
        eval_fn=eval_fn,
        sc_slots=sc_slots,
        rem_slots=rem_slots,
        rem_rows=rem_rows,
        saved_monos=int(irr_orb_lens[sc_slots].sum()),
        stitch_perm=stitch,
        k_t=int(consts.k_t),
        p_max=int(consts.p_max),
        n_hub_products=int(consts.n_hub),
        n_pair_terms=int(consts.n_pair),
        family_counts=family_counts,
        block_sizes=block_sizes,
        max_verify_err=max_err,
    )
