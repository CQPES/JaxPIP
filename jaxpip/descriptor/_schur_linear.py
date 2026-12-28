"""Unified Pure-JAX Schur-Block Bilinear Linear PIP Compiler & Evaluators.

Accelerates arbitrary degree <= 4 linear PIP models (``PolynomialLinearModel``),
especially Fragment / Subgroup linear PIPs where the permutation group order
``|G| = prod |B_a|!`` is small-to-moderate while the polynomial count ``N_p``
is large (thousands to tens of thousands), with ZERO refit, ZERO distillation,
ZERO external dependencies (pure Python/NumPy/JAX), and machine-precision parity.

Mathematical Core
-----------------
1. **Automatic Symmetry Subgroup Detection**:
   Detects the exact direct-product atom permutation group ``G = prod S_{B_a}``
   directly from the monomials ``E(y) = sum c_m y^m`` (arbitrary atom order).
2. **Degree <= 3 (Exact Euler-Schur Rectangular Bilinear)**:
   Writes ``E(y) = c_0 + w_1^T y + y^T W_2 y + (1/3) y^T (H(y) y)`` where
   ``H_{ij}(y) = (1/2) sum_k T_{ijk} y_k`` is assembled in the ``G``-irrep
   basis (automatically dropping all irreps with degree-1 multiplicity 0 and
   all inactive degree-2 columns). Euler's homogeneous identity yields the
   exact gradient ``dE/dy = w_1 + 2 W_2 y + H(y) y`` directly in the forward
   pass with ZERO backward pass through ``W_12`` or ``Q`` (``EF/E ~ 1.0x``).
3. **Degree == 4 (Exact Symmetric Schur Bilinear)**:
   Writes ``E(y) = c_0 + sum_{rho, c} z^{(rho,c)T} W^{(rho)} z^{(rho,c)}``
   over ``<= 2``-degree irrep features ``z``, reusing ``T = W z`` directly to
   obtain ``g_z = 2 T`` with ZERO extra backward GEMM.
4. **Unified Execution Backends**:
   - Single-frame (``b = 1``): CPU uses contiguous ``OrbitSizeGroup`` BLAS +
     dense matrix-vector ``H_y @ y`` / ``G_sym @ y``; GPU uses collapsed ``W``
     GEMMs + fused power-of-2 sparse ``Q`` buckets + zero-``(D, D)`` gather-dot.
   - Batched (``b >= 2``): unified Batch-Innermost ``(dim, B)`` SoA layout with
     collapsed ``W`` GEMMs, fused ``Q`` buckets, and zero-``(D, D, B)``
     gather-reduce — simultaneously optimal on AVX-512 CPUs and CUDA GPUs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import itertools
import math
import time
from typing import Any, Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jaxpip.descriptor._backends import _mm_hi


# =============================================================================
# 1. Pair Tables, Exact Real Orthogonal Irreps of S_n (n <= 4), & Auto-Subgroup
# =============================================================================


def _infer_n_atoms(num_dist: int) -> int:
    if num_dist < 0:
        raise ValueError(f"num_dist must be non-negative, got {num_dist}")
    disc = 1 + 8 * num_dist
    s = math.isqrt(disc)
    if s * s != disc or (1 + s) % 2 != 0:
        raise ValueError(f"num_dist={num_dist} is not N*(N-1)/2")
    n = (1 + s) // 2
    if n * (n - 1) // 2 != num_dist:
        raise ValueError(f"num_dist={num_dist} is not N*(N-1)/2")
    return n


def _build_pair_tables(
    n_atoms: int,
) -> Tuple[dict[Tuple[int, int], int], list[Tuple[int, int]]]:
    pair_to_col: dict[Tuple[int, int], int] = {}
    col_to_pair: list[Tuple[int, int]] = []
    idx = 0
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pair_to_col[(i, j)] = idx
            pair_to_col[(j, i)] = idx
            col_to_pair.append((i, j))
            idx += 1
    return pair_to_col, col_to_pair


def _sn_irreps(
    n: int,
) -> list[Tuple[str, int, list[Tuple[int, ...]], list[np.ndarray]]]:
    """Exact real orthogonal irreps of S_n for n <= 4."""
    perms = list(itertools.permutations(range(n)))
    if n == 1:
        return [("1", 1, perms, [np.array([[1.0]], dtype=np.float64)])]
    if n == 2:
        triv = [np.array([[1.0]], dtype=np.float64), np.array([[1.0]], dtype=np.float64)]
        sign = [np.array([[1.0]], dtype=np.float64), np.array([[-1.0]], dtype=np.float64)]
        return [("2", 1, perms, triv), ("11", 1, perms, sign)]
    if n == 3:
        B = np.array(
            [
                [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
                [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
            ],
            dtype=np.float64,
        )
        triv, sign, std = [], [], []
        for p in perms:
            inv = sum(1 for a in range(3) for b in range(a + 1, 3) if p[a] > p[b])
            sgn = -1.0 if (inv % 2) else 1.0
            P = np.zeros((3, 3), dtype=np.float64)
            for i, pi in enumerate(p):
                P[pi, i] = 1.0
            triv.append(np.array([[1.0]], dtype=np.float64))
            sign.append(np.array([[sgn]], dtype=np.float64))
            std.append(B @ P @ B.T)
        return [("3", 1, perms, triv), ("111", 1, perms, sign), ("21", 2, perms, std)]
    if n == 4:
        B3 = np.array(
            [
                [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0, 0.0],
                [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0), 0.0],
                [
                    1.0 / math.sqrt(12.0),
                    1.0 / math.sqrt(12.0),
                    1.0 / math.sqrt(12.0),
                    -3.0 / math.sqrt(12.0),
                ],
            ],
            dtype=np.float64,
        )
        pairings = [
            frozenset({frozenset({0, 1}), frozenset({2, 3})}),
            frozenset({frozenset({0, 2}), frozenset({1, 3})}),
            frozenset({frozenset({0, 3}), frozenset({1, 2})}),
        ]
        B2 = np.array(
            [
                [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
                [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
            ],
            dtype=np.float64,
        )
        triv, sign, ir2, std3, sstd3 = [], [], [], [], []
        for p in perms:
            inv = sum(1 for a in range(4) for b in range(a + 1, 4) if p[a] > p[b])
            sgn = -1.0 if (inv % 2) else 1.0
            P4 = np.zeros((4, 4), dtype=np.float64)
            for i, pi in enumerate(p):
                P4[pi, i] = 1.0
            M3 = B3 @ P4 @ B3.T
            P3 = np.zeros((3, 3), dtype=np.float64)
            for idx_p, pr in enumerate(pairings):
                img = frozenset(frozenset(p[x] for x in pair) for pair in pr)
                P3[pairings.index(img), idx_p] = 1.0
            triv.append(np.array([[1.0]], dtype=np.float64))
            sign.append(np.array([[sgn]], dtype=np.float64))
            ir2.append(B2 @ P3 @ B2.T)
            std3.append(M3)
            sstd3.append(sgn * M3)
        return [
            ("4", 1, perms, triv),
            ("1111", 1, perms, sign),
            ("22", 2, perms, ir2),
            ("31", 3, perms, std3),
            ("211", 3, perms, sstd3),
        ]
    raise ValueError(f"Unsupported symmetry block size n={n} > 4")


def _kron_mats(mats: list[np.ndarray]) -> np.ndarray:
    res = mats[0]
    for m in mats[1:]:
        res = np.kron(res, m)
    return res


def detect_symmetry_atom_blocks(
    n_atoms: int,
    monomial_coeffs: dict[Tuple[Tuple[int, int], ...], float],
    *,
    max_block_size: int = 4,
    max_group_order: int = 192,
    rtol: float = 1e-12,
) -> list[list[int]]:
    """Detect exact direct-product atom permutation blocks ``G = prod S_{B_a}``.

    Handles arbitrary non-contiguous atom orderings and uses pure relative
    tolerance so tiny asymmetric coefficients are never misclassified.
    """
    pair_to_col, col_to_pair = _build_pair_tables(n_atoms)

    by_deg: dict[int, list[Tuple[Tuple[Tuple[int, int], ...], float]]] = defaultdict(list)
    for k, v in monomial_coeffs.items():
        if v != 0.0:
            by_deg[sum(e for _, e in k)].append((k, v))
    deg_order = sorted(by_deg.keys())

    # Quick signature filter from degree-1 incident coefficients (if any).
    atom_sig = []
    for a in range(n_atoms):
        c1 = []
        for k, v in by_deg.get(1, []):
            u, w = col_to_pair[k[0][0]]
            if u == a or w == a:
                c1.append(round(v, 7))
        c1.sort()
        atom_sig.append(tuple(c1))

    parent = list(range(n_atoms))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def check_transposition(a: int, b: int) -> bool:
        mp = list(range(n_atoms))
        mp[a], mp[b] = b, a
        dp = [pair_to_col[(mp[i], mp[j])] for (i, j) in col_to_pair]
        for deg in deg_order:
            for k, v in by_deg[deg]:
                k_img = tuple(sorted((dp[var], exp) for var, exp in k))
                v_img = monomial_coeffs.get(k_img, 0.0)
                scale = max(abs(v), abs(v_img))
                if scale > 0.0 and abs(v - v_img) > rtol * scale:
                    return False
        return True

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            if find(i) == find(j):
                continue
            if atom_sig[i] != atom_sig[j]:
                continue
            if check_transposition(i, j):
                ri, rj = find(i), find(j)
                if ri < rj:
                    parent[rj] = ri
                else:
                    parent[ri] = rj

    groups_map: dict[int, list[int]] = defaultdict(list)
    for a in range(n_atoms):
        groups_map[find(a)].append(a)
    blocks = sorted(groups_map.values(), key=lambda blk: (-len(blk), blk[0]))

    refined: list[list[int]] = []
    cur_order = 1
    for blk in blocks:
        if len(blk) == 1:
            refined.append(blk)
            continue
        chunks = [
            blk[k : k + max_block_size] for k in range(0, len(blk), max_block_size)
        ]
        for ch in chunks:
            f = math.factorial(len(ch))
            if cur_order * f <= max_group_order:
                refined.append(ch)
                cur_order *= f
            else:
                for x in ch:
                    refined.append([x])
    return refined


def monomial_dict_from_flat_orbit_lens(
    flat_u8: np.ndarray,
    orbit_len: np.ndarray,
    coeffs: np.ndarray,
) -> Tuple[int, int, int, dict[Tuple[Tuple[int, int], ...], float]]:
    """Collapse flat ``(B_u8, orbit_len)`` + ``coeffs`` into ``{sparse_mono: coeff}``."""
    B = np.asarray(flat_u8, dtype=np.uint8)
    lens = np.asarray(orbit_len, dtype=np.int32)
    c = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    n_mu, n_dist = B.shape
    n_atoms = _infer_n_atoms(n_dist)
    if n_mu == 0:
        return n_atoms, n_dist, 0, {}
    max_deg = int(B.sum(axis=1, dtype=np.int32).max())
    row_c = np.repeat(c, lens)
    monos: dict[Tuple[Tuple[int, int], ...], float] = {}
    nz_rows = np.nonzero(row_c != 0.0)[0]
    for r in nz_rows.tolist():
        cv = float(row_c[r])
        row = B[r]
        cols = np.nonzero(row)[0]
        k = tuple((int(col), int(row[col])) for col in cols.tolist())
        monos[k] = monos.get(k, 0.0) + cv
    monos = {k: v for k, v in monos.items() if v != 0.0}
    return n_atoms, n_dist, max_deg, monos


# =============================================================================
# 2. Plan Dataclasses & Compilation (d <= 3 Euler-Schur and d == 4 Schur)
# =============================================================================


@dataclass
class _OrbitSizeGroup:
    m_t: int
    n_orbs_total: int
    offset: int
    Q_fwd: Optional[np.ndarray]
    Q_bwd: Optional[np.ndarray]
    n_act_per_orb: int = 0


@dataclass
class _SchurBlockD3:
    name: str
    dim_irrep: int
    m1: int
    m2: int
    W12_T: np.ndarray
    z1_slices: list[Tuple[int, int]]
    h2_slices: list[Tuple[int, int]]


@dataclass
class _SchurBlockD4:
    name: str
    dim_irrep: int
    size: int
    W: np.ndarray
    lo_slices: list[Tuple[int, int]]
    hi_slices: list[Tuple[int, int]]


@dataclass
class SchurLinearPlan:
    """Immutable compiled Schur-block bilinear representation of a linear PIP."""

    degree: int  # 3 (covers deg <= 3) or 4
    n_atoms: int
    n_dist: int
    alpha: float
    decay_kernel: str
    atom_blocks: list[list[int]]
    group_order: int
    center_y: np.ndarray
    c0: float
    idx_i: np.ndarray
    idx_j: np.ndarray
    S_inc: np.ndarray
    compile_s: float
    total_weight_bytes_fp64: int
    est_fmas_e: int
    est_fmas_ef: int

    # Shared metadata
    ord_ci: Optional[np.ndarray]
    ord_cj: Optional[np.ndarray]
    size_groups: list[_OrbitSizeGroup]
    perm_orb_to_schur: np.ndarray
    perm_schur_to_orb: np.ndarray
    sym_idx_ord: np.ndarray
    sym_scale: np.ndarray

    # d <= 3 specific
    w1: Optional[np.ndarray] = None
    W2: Optional[np.ndarray] = None
    U1_T: Optional[np.ndarray] = None
    blocks_d3: Optional[list[_SchurBlockD3]] = None
    has_inactive_pad_d3: bool = False
    n_h2_active: int = 0
    m_hi_active_d3: int = 0

    # d == 4 specific
    U_lo: Optional[np.ndarray] = None
    blocks_d4: Optional[list[_SchurBlockD4]] = None

    # Runtime evaluator cache keyed by (dtype_name, platform)
    _eval_cache: dict[Tuple[str, str], dict[str, Callable]] = field(
        default_factory=dict, repr=False
    )

    def get_evaluators(self, dtype: Any, platform: str) -> dict[str, Callable]:
        """Lazily build and cache JAX evaluators without leaking tracers."""
        dt = jnp.dtype(dtype)
        key = (dt.name, platform)
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached
        with jax.ensure_compile_time_eval():
            evs = _build_jax_evaluators(self, dtype=dt, platform=platform)
        self._eval_cache[key] = evs
        return evs

    def batch_peak_bytes_per_frame(self, dtype: Any) -> int:
        """Estimate peak intermediate bytes per batch frame for memory-safe tiling."""
        item = jnp.dtype(dtype).itemsize
        if self.degree <= 3:
            return int((self.n_h2_active + self.m_hi_active_d3 + 4 * self.n_dist) * item)
        m_hi = self.n_dist * (self.n_dist + 1) // 2
        return int((4 * m_hi + 4 * self.n_dist) * item)


def _bucket_width(k: int) -> int:
    if k <= 1:
        return 1
    if k == 2:
        return 2
    if k <= 4:
        return 4
    if k <= 8:
        return 8
    if k <= 16:
        return 16
    if k <= 24:
        return 24
    return 1 << (k - 1).bit_length()


def _build_group_irreps(n_atoms: int, atom_blocks: Sequence[Sequence[int]]):
    nontriv = [list(b) for b in atom_blocks if len(b) > 1]
    if not nontriv:
        nontriv = [[0]]
    factor_irreps = [_sn_irreps(len(b)) for b in nontriv]
    factor_perms = [ir[0][2] for ir in factor_irreps]
    g_tuples = list(itertools.product(*[range(len(fp)) for fp in factor_perms]))
    G_order = len(g_tuples)

    pair_to_col, col_to_pair = _build_pair_tables(n_atoms)
    n_dist = len(col_to_pair)
    d_perms = np.empty((G_order, n_dist), dtype=np.int32)
    for gi, gt in enumerate(g_tuples):
        mp = list(range(n_atoms))
        for blk, perms, p_idx in zip(nontriv, factor_perms, gt):
            perm = perms[p_idx]
            for s_l, d_l in enumerate(perm):
                mp[blk[s_l]] = blk[d_l]
        for k, (i, j) in enumerate(col_to_pair):
            d_perms[gi, k] = pair_to_col[(mp[i], mp[j])]

    irrep_combos = list(itertools.product(*factor_irreps))
    irreps = []
    for combo in irrep_combos:
        name = "_".join(c[0] for c in combo)
        dim = 1
        for c in combo:
            dim *= c[1]
        mats = [
            _kron_mats([c[3][g_idx] for c, g_idx in zip(combo, gt)])
            for gt in g_tuples
        ]
        irreps.append((name, dim, mats))
    return G_order, d_perms, irreps


def _compile_d3_euler_schur(
    n_atoms: int,
    n_dist: int,
    monomial_coeffs: dict[Tuple[Tuple[int, int], ...], float],
    atom_blocks: list[list[int]],
    alpha: float,
    decay_kernel: str,
    center_y: Optional[np.ndarray],
    t0: float,
) -> SchurLinearPlan:
    """Compile any degree <= 3 linear PIP into the Exact Euler-Schur plan."""
    _, col_to_pair = _build_pair_tables(n_atoms)
    idx_i = np.array([p[0] for p in col_to_pair], dtype=np.int32)
    idx_j = np.array([p[1] for p in col_to_pair], dtype=np.int32)
    S_inc = np.zeros((n_atoms, n_dist), dtype=np.float64)
    if n_dist > 0:
        S_inc[idx_i, np.arange(n_dist)] = 1.0
        S_inc[idx_j, np.arange(n_dist)] = -1.0

    c0 = 0.0
    w1 = np.zeros(n_dist, dtype=np.float64)
    W2 = np.zeros((n_dist, n_dist), dtype=np.float64)

    idx_2: dict[Tuple[int, int], int] = {}
    m_hi = n_dist * (n_dist + 1) // 2
    hi_ci = np.empty(m_hi, dtype=np.int32)
    hi_cj = np.empty(m_hi, dtype=np.int32)
    sym_idx_canon = np.empty((n_dist, n_dist), dtype=np.int32)
    h_pos = 0
    for i in range(n_dist):
        for j in range(i, n_dist):
            idx_2[(i, j)] = h_pos
            hi_ci[h_pos] = i
            hi_cj[h_pos] = j
            sym_idx_canon[i, j] = h_pos
            sym_idx_canon[j, i] = h_pos
            h_pos += 1

    A_12 = np.zeros((n_dist, m_hi), dtype=np.float64)
    has_cubic = False
    for mon, c_val in monomial_coeffs.items():
        if c_val == 0.0:
            continue
        vs: list[int] = []
        for var, exp in mon:
            vs.extend([var] * exp)
        deg = len(vs)
        if deg == 0:
            c0 += c_val
        elif deg == 1:
            w1[vs[0]] += c_val
        elif deg == 2:
            a, b = vs[0], vs[1]
            if a == b:
                W2[a, a] += c_val
            else:
                W2[a, b] += 0.5 * c_val
                W2[b, a] += 0.5 * c_val
        elif deg == 3:
            has_cubic = True
            a, b, c = vs
            for i, j, k in itertools.permutations((a, b, c)):
                if i <= j:
                    A_12[k, idx_2[(i, j)]] += 0.5 * c_val
        else:
            raise ValueError(f"_compile_d3_euler_schur called on degree {deg} > 3")

    if center_y is None:
        yc = np.zeros(n_dist, dtype=np.float64)
    else:
        yc = np.asarray(center_y, dtype=np.float64).reshape(n_dist)
        h_yc_flat = yc @ A_12
        H_yc = h_yc_flat[sym_idx_canon]
        v3_yc = H_yc @ yc
        v2_yc = W2 @ yc
        c0 = float(
            c0 + np.dot(w1, yc) + np.dot(yc, v2_yc) + (1.0 / 3.0) * np.dot(yc, v3_yc)
        )
        w1 = w1 + 2.0 * v2_yc + v3_yc
        W2 = 0.5 * ((W2 + H_yc) + (W2 + H_yc).T)

    col_active = np.any(A_12 != 0.0, axis=0) if has_cubic else np.zeros(m_hi, dtype=bool)
    if not np.any(col_active):
        # Pure degree <= 2 (or zero polynomial): no cubic blocks needed at all!
        w_bytes = (w1.size + W2.size) * 8
        fmas_e = n_dist * n_dist + n_dist
        fmas_ef = fmas_e + n_atoms * n_dist * 3
        return SchurLinearPlan(
            degree=3,
            n_atoms=n_atoms,
            n_dist=n_dist,
            alpha=alpha,
            decay_kernel=decay_kernel,
            atom_blocks=atom_blocks,
            group_order=1,
            center_y=yc,
            c0=c0,
            idx_i=idx_i,
            idx_j=idx_j,
            S_inc=S_inc,
            compile_s=time.perf_counter() - t0,
            total_weight_bytes_fp64=w_bytes,
            est_fmas_e=fmas_e,
            est_fmas_ef=fmas_ef,
            ord_ci=None,
            ord_cj=None,
            size_groups=[],
            perm_orb_to_schur=np.zeros(0, dtype=np.int32),
            perm_schur_to_orb=np.zeros(0, dtype=np.int32),
            sym_idx_ord=np.zeros((n_dist, n_dist), dtype=np.int32),
            sym_scale=np.ones((n_dist, n_dist), dtype=np.float64),
            w1=w1,
            W2=W2,
            U1_T=np.zeros((0, n_dist), dtype=np.float64),
            blocks_d3=[],
            has_inactive_pad_d3=False,
            n_h2_active=0,
            m_hi_active_d3=0,
        )

    G_order, d_perms, irreps = _build_group_irreps(n_atoms, atom_blocks)
    hi_perms = np.empty((G_order, m_hi), dtype=np.int32)
    for gi in range(G_order):
        dp = d_perms[gi]
        di = dp[hi_ci]
        dj = dp[hi_cj]
        lo = np.minimum(di, dj)
        hi = np.maximum(di, dj)
        hi_perms[gi] = lo * n_dist - (lo * (lo - 1)) // 2 + (hi - lo)

    # Step 1: Decompose degree-1 space (dim D) into irreps -> active_ir_set (m1 > 0)
    visited1 = np.zeros(n_dist, dtype=bool)
    sig1_orbs: dict[Tuple[int, ...], list[list[int]]] = {}
    for seed in range(n_dist):
        if visited1[seed]:
            continue
        members, pm, sig = [], {}, []
        for gi in range(G_order):
            img = int(d_perms[gi, seed])
            if img not in pm:
                pm[img] = len(members)
                members.append(img)
                visited1[img] = True
            sig.append(pm[img])
        sig1_orbs.setdefault(tuple(sig), []).append(members)

    u1_cols_by_ir: dict[Tuple[int, int], list[np.ndarray]] = {
        (ir, c): [] for ir, (_, d, _) in enumerate(irreps) for c in range(d)
    }
    for sig in sorted(sig1_orbs.keys(), key=lambda s: (max(s), s)):
        orb_list = sig1_orbs[sig]
        m_t = len(orb_list[0])
        rep = orb_list[0]
        lmap = {e: idx for idx, e in enumerate(rep)}
        lg = np.empty((G_order, m_t), dtype=np.int32)
        for gi in range(G_order):
            for li, g_el in enumerate(rep):
                lg[gi, li] = lmap[int(d_perms[gi, g_el])]
        for ir_idx, (_, d_ir, ir_mats) in enumerate(irreps):
            P00 = np.zeros((m_t, m_t), dtype=np.float64)
            for gi in range(G_order):
                P00[lg[gi], np.arange(m_t)] += (d_ir / float(G_order)) * ir_mats[gi][0, 0]
            u, sv, _ = np.linalg.svd(P00, full_matrices=False)
            mult = int(np.sum(sv > 0.5))
            if mult == 0:
                continue
            U0 = u[:, :mult]
            copies = [U0]
            for c_idx in range(1, d_ir):
                Pc0 = np.zeros((m_t, m_t), dtype=np.float64)
                for gi in range(G_order):
                    Pc0[lg[gi], np.arange(m_t)] += (
                        d_ir / float(G_order)
                    ) * ir_mats[gi][c_idx, 0]
                copies.append(Pc0 @ U0)
            for j_col in range(mult):
                for members in orb_list:
                    marr = np.asarray(members, dtype=np.int32)
                    for c_idx in range(d_ir):
                        col = np.zeros(n_dist, dtype=np.float64)
                        col[marr] = copies[c_idx][:, j_col]
                        u1_cols_by_ir[(ir_idx, c_idx)].append(col)

    active_ir_set = {
        ir_idx for ir_idx in range(len(irreps)) if len(u1_cols_by_ir[(ir_idx, 0)]) > 0
    }

    # Step 2: Partition active degree-2 canonical pairs into G-orbits
    visited2 = np.zeros(m_hi, dtype=bool)
    sig2_orbs: dict[Tuple[int, ...], list[list[int]]] = {}
    for seed in range(m_hi):
        if visited2[seed] or not col_active[seed]:
            continue
        members, pm, sig = [], {}, []
        for gi in range(G_order):
            img = int(hi_perms[gi, seed])
            if img not in pm:
                pm[img] = len(members)
                members.append(img)
                visited2[img] = True
            sig.append(pm[img])
        sig2_orbs.setdefault(tuple(sig), []).append(members)

    ord_canon_idx: list[int] = []
    raw_sig_entries = []
    for sig in sorted(sig2_orbs.keys(), key=lambda s: (max(s), s)):
        orb_list = sig2_orbs[sig]
        n_orbs = len(orb_list)
        m_t = len(orb_list[0])
        rep = orb_list[0]
        lmap = {e: idx for idx, e in enumerate(rep)}
        lg = np.empty((G_order, m_t), dtype=np.int32)
        for gi in range(G_order):
            for li, g_el in enumerate(rep):
                lg[gi, li] = lmap[int(hi_perms[gi, g_el])]

        q_rows: list[np.ndarray] = []
        ir_local_rows: list[Tuple[int, int, int]] = []
        for ir_idx in sorted(active_ir_set):
            _, d_ir, ir_mats = irreps[ir_idx]
            P00 = np.zeros((m_t, m_t), dtype=np.float64)
            for gi in range(G_order):
                P00[lg[gi], np.arange(m_t)] += (d_ir / float(G_order)) * ir_mats[gi][0, 0]
            u, sv, _ = np.linalg.svd(P00, full_matrices=False)
            mult = int(np.sum(sv > 0.5))
            if mult == 0:
                continue
            U0 = u[:, :mult]
            copies = [U0]
            for c_idx in range(1, d_ir):
                Pc0 = np.zeros((m_t, m_t), dtype=np.float64)
                for gi in range(G_order):
                    Pc0[lg[gi], np.arange(m_t)] += (
                        d_ir / float(G_order)
                    ) * ir_mats[gi][c_idx, 0]
                copies.append(Pc0 @ U0)
            for j_col in range(mult):
                for c_idx in range(d_ir):
                    lr = len(q_rows)
                    q_rows.append(copies[c_idx][:, j_col])
                    ir_local_rows.append((ir_idx, c_idx, lr))

        if not q_rows:
            continue
        Q_act = np.vstack(q_rows)
        raw_sig_entries.append((m_t, len(q_rows), n_orbs, orb_list, Q_act, ir_local_rows))

    raw_sig_entries.sort(key=lambda e: (e[0], e[1]))
    u2_sparse_by_ir: dict[Tuple[int, int], list[Tuple[np.ndarray, np.ndarray, int]]] = {
        (ir, c): [] for ir in active_ir_set for c in range(irreps[ir][1])
    }
    size_groups: list[_OrbitSizeGroup] = []
    h2_orb_off = 0
    h_ord_off = 0
    by_shape: dict[Tuple[int, int], list] = defaultdict(list)
    for ent in raw_sig_entries:
        by_shape[(ent[0], ent[1])].append(ent)

    for (m_t, n_act), ents in sorted(by_shape.items()):
        grp_h2_start = h2_orb_off
        Q_list = []
        tot_orbs = 0
        for _, _, n_orbs, orb_list, Q_act, ir_local_rows in ents:
            for members in orb_list:
                ord_canon_idx.extend(members)
                marr = np.asarray(members, dtype=np.int32)
                for ir_idx, c_idx, lr in ir_local_rows:
                    u2_sparse_by_ir[(ir_idx, c_idx)].append(
                        (marr, Q_act[lr], h2_orb_off + lr)
                    )
                h2_orb_off += n_act
                h_ord_off += m_t
            Q_list.append(np.broadcast_to(Q_act[None], (n_orbs, n_act, m_t)))
            tot_orbs += n_orbs
        Q_stack = np.ascontiguousarray(np.concatenate(Q_list, axis=0), dtype=np.float64)
        size_groups.append(
            _OrbitSizeGroup(
                m_t=m_t,
                n_orbs_total=tot_orbs,
                offset=grp_h2_start,
                Q_fwd=Q_stack,
                Q_bwd=None,
                n_act_per_orb=n_act,
            )
        )

    n_h2_active = h2_orb_off
    m_hi_active = h_ord_off
    ord_canon_arr = np.asarray(ord_canon_idx, dtype=np.int32)

    U1_cols_all: list[np.ndarray] = []
    blocks_d3: list[_SchurBlockD3] = []
    perm_schur_to_orb_list: list[int] = []
    z1_cur = 0
    h2_cur = 0
    w_bytes = 0
    fmas_w12 = 0

    for ir_idx in sorted(active_ir_set):
        ir_name, d_ir, _ = irreps[ir_idx]
        m1 = len(u1_cols_by_ir[(ir_idx, 0)])
        m2 = len(u2_sparse_by_ir[(ir_idx, 0)])
        if m1 == 0 or m2 == 0:
            continue
        z1_slices = []
        h2_slices = []
        U1_c0 = np.column_stack(u1_cols_by_ir[(ir_idx, 0)])
        A_U1_0 = A_12.T @ U1_c0
        W12_T0 = np.empty((m2, m1), dtype=np.float64)
        for row_i, (marr, qv, _) in enumerate(u2_sparse_by_ir[(ir_idx, 0)]):
            W12_T0[row_i] = qv @ A_U1_0[marr]

        for c_idx in range(d_ir):
            U1_cols_all.extend(u1_cols_by_ir[(ir_idx, c_idx)])
            z1_slices.append((z1_cur, z1_cur + m1))
            z1_cur += m1
            h2_slices.append((h2_cur, h2_cur + m2))
            h2_cur += m2
            for _, _, h2_orb_pos in u2_sparse_by_ir[(ir_idx, c_idx)]:
                perm_schur_to_orb_list.append(h2_orb_pos)

        for c_idx in range(1, d_ir):
            U1_cc = np.column_stack(u1_cols_by_ir[(ir_idx, c_idx)])
            A_U1_c = A_12.T @ U1_cc
            W12_Tc = np.empty((m2, m1), dtype=np.float64)
            for row_i, (marr, qv, _) in enumerate(u2_sparse_by_ir[(ir_idx, c_idx)]):
                W12_Tc[row_i] = qv @ A_U1_c[marr]
            scale = max(1.0, float(np.max(np.abs(W12_T0))), float(np.max(np.abs(W12_Tc))))
            if not np.allclose(W12_T0, W12_Tc, rtol=1e-8, atol=1e-9 * scale):
                raise ValueError(
                    f"Schur copy mismatch on {ir_name} copy {c_idx}: "
                    f"max={float(np.max(np.abs(W12_T0 - W12_Tc))):.3e}"
                )

        blocks_d3.append(
            _SchurBlockD3(
                name=ir_name,
                dim_irrep=d_ir,
                m1=m1,
                m2=m2,
                W12_T=np.ascontiguousarray(W12_T0, dtype=np.float64),
                z1_slices=z1_slices,
                h2_slices=h2_slices,
            )
        )
        w_bytes += m2 * m1 * 8
        fmas_w12 += d_ir * m2 * m1

    U1_T = (
        np.ascontiguousarray(np.column_stack(U1_cols_all).T, dtype=np.float64)
        if U1_cols_all
        else np.zeros((0, n_dist), dtype=np.float64)
    )
    perm_schur_to_orb = np.asarray(perm_schur_to_orb_list, dtype=np.int32)
    if len(perm_schur_to_orb) != n_h2_active:
        raise ValueError("Schur active degree-2 index count mismatch")
    perm_orb_from_schur = np.empty(n_h2_active, dtype=np.int32)
    perm_orb_from_schur[perm_schur_to_orb] = np.arange(n_h2_active, dtype=np.int32)

    has_inactive = bool(m_hi_active < m_hi)
    canon_to_ord = np.full(m_hi, m_hi_active, dtype=np.int32)
    canon_to_ord[ord_canon_arr] = np.arange(m_hi_active, dtype=np.int32)
    sym_idx_ord = canon_to_ord[sym_idx_canon]
    sym_scale = np.ones((n_dist, n_dist), dtype=np.float64)

    fmas_q = sum(g.n_orbs_total * g.n_act_per_orb * g.m_t for g in size_groups)
    fmas_e = U1_T.size + fmas_w12 + fmas_q + 2 * n_dist * n_dist
    fmas_ef = fmas_e + n_atoms * n_dist * 3
    w_bytes += (
        U1_T.size
        + W2.size
        + sum(g.Q_fwd.size for g in size_groups if g.Q_fwd is not None)
    ) * 8

    return SchurLinearPlan(
        degree=3,
        n_atoms=n_atoms,
        n_dist=n_dist,
        alpha=alpha,
        decay_kernel=decay_kernel,
        atom_blocks=atom_blocks,
        group_order=G_order,
        center_y=yc,
        c0=c0,
        idx_i=idx_i,
        idx_j=idx_j,
        S_inc=S_inc,
        compile_s=time.perf_counter() - t0,
        total_weight_bytes_fp64=w_bytes,
        est_fmas_e=fmas_e,
        est_fmas_ef=fmas_ef,
        ord_ci=None,
        ord_cj=None,
        size_groups=size_groups,
        perm_orb_to_schur=perm_orb_from_schur,
        perm_schur_to_orb=perm_schur_to_orb,
        sym_idx_ord=sym_idx_ord,
        sym_scale=sym_scale,
        w1=w1,
        W2=W2,
        U1_T=U1_T,
        blocks_d3=blocks_d3,
        has_inactive_pad_d3=has_inactive,
        n_h2_active=n_h2_active,
        m_hi_active_d3=m_hi_active,
    )


def _compile_d4_schur(
    n_atoms: int,
    n_dist: int,
    monomial_coeffs: dict[Tuple[Tuple[int, int], ...], float],
    atom_blocks: list[list[int]],
    alpha: float,
    decay_kernel: str,
    center_y: Optional[np.ndarray],
    t0: float,
) -> SchurLinearPlan:
    """Compile any degree == 4 linear PIP into Exact Symmetric Schur Bilinear plan."""
    _, col_to_pair = _build_pair_tables(n_atoms)
    idx_i = np.array([p[0] for p in col_to_pair], dtype=np.int32)
    idx_j = np.array([p[1] for p in col_to_pair], dtype=np.int32)
    S_inc = np.zeros((n_atoms, n_dist), dtype=np.float64)
    if n_dist > 0:
        S_inc[idx_i, np.arange(n_dist)] = 1.0
        S_inc[idx_j, np.arange(n_dist)] = -1.0

    n_lo_tot = 1 + n_dist
    m_hi = n_dist * (n_dist + 1) // 2
    M = n_lo_tot + m_hi

    idx_2: dict[Tuple[int, int], int] = {}
    hi_ci = np.empty(m_hi, dtype=np.int32)
    hi_cj = np.empty(m_hi, dtype=np.int32)
    sym_idx_canon = np.empty((n_dist, n_dist), dtype=np.int32)
    sym_scale = np.ones((n_dist, n_dist), dtype=np.float64)
    np.fill_diagonal(sym_scale, 2.0)

    pos = n_lo_tot
    h_pos = 0
    for i in range(n_dist):
        for j in range(i, n_dist):
            idx_2[(i, j)] = pos
            hi_ci[h_pos] = i
            hi_cj[h_pos] = j
            sym_idx_canon[i, j] = h_pos
            sym_idx_canon[j, i] = h_pos
            pos += 1
            h_pos += 1

    W_sym = np.zeros((M, M), dtype=np.float64)
    for mon, c_p in monomial_coeffs.items():
        if c_p == 0.0:
            continue
        vs: list[int] = []
        for var, exp in mon:
            vs.extend([var] * exp)
        deg = len(vs)
        if deg == 0:
            W_sym[0, 0] += c_p
        elif deg == 1:
            a = 1 + vs[0]
            W_sym[0, a] += 0.5 * c_p
            W_sym[a, 0] += 0.5 * c_p
        elif deg == 2:
            i, j = vs[0], vs[1]
            a = idx_2[(i, j) if i <= j else (j, i)]
            W_sym[0, a] += 0.5 * c_p
            W_sym[a, 0] += 0.5 * c_p
        elif deg == 3:
            v0, v1, v2 = vs
            w = c_p / 6.0
            for u, v, t in ((v0, v1, v2), (v1, v0, v2), (v2, v0, v1)):
                p = 1 + u
                q = idx_2[(v, t) if v <= t else (t, v)]
                W_sym[p, q] += w
                W_sym[q, p] += w
        elif deg == 4:
            v0, v1, v2, v3 = vs
            w = c_p / 6.0
            for (a1, a2), (b1, b2) in (
                ((v0, v1), (v2, v3)),
                ((v0, v2), (v1, v3)),
                ((v0, v3), (v1, v2)),
            ):
                pa = idx_2[(a1, a2) if a1 <= a2 else (a2, a1)]
                qb = idx_2[(b1, b2) if b1 <= b2 else (b2, b1)]
                W_sym[pa, qb] += w
                W_sym[qb, pa] += w
        else:
            raise ValueError(f"Degree {deg} > 4 not supported by Schur bilinear compiler")

    if center_y is None:
        yc = np.zeros(n_dist, dtype=np.float64)
        W_work = W_sym
    else:
        yc = np.asarray(center_y, dtype=np.float64).reshape(n_dist)
        T = np.zeros((M, M), dtype=np.float64)
        T[0, 0] = 1.0
        for k in range(n_dist):
            T[1 + k, 0] = yc[k]
            T[1 + k, 1 + k] = 1.0
        for (i, j), z_idx in idx_2.items():
            T[z_idx, 0] = yc[i] * yc[j]
            T[z_idx, 1 + i] += yc[j]
            T[z_idx, 1 + j] += yc[i]
            T[z_idx, z_idx] = 1.0
        W_work = T.T @ W_sym @ T
        W_work = 0.5 * (W_work + W_work.T)

    c0 = float(W_work[0, 0])
    W_work = W_work.copy()
    W_work[0, 0] = 0.0

    G_order, d_perms, irreps = _build_group_irreps(n_atoms, atom_blocks)
    lo_perms = np.empty((G_order, n_lo_tot), dtype=np.int32)
    lo_perms[:, 0] = 0
    lo_perms[:, 1:] = 1 + d_perms
    hi_perms = np.empty((G_order, m_hi), dtype=np.int32)
    for gi in range(G_order):
        dp = d_perms[gi]
        di, dj = dp[hi_ci], dp[hi_cj]
        lo_p = np.minimum(di, dj)
        hi_p = np.maximum(di, dj)
        hi_perms[gi] = lo_p * n_dist - (lo_p * (lo_p - 1)) // 2 + (hi_p - lo_p)

    lo_cols_by_ir: dict[Tuple[int, int], list[np.ndarray]] = {
        (ir, c): [] for ir, (_, d, _) in enumerate(irreps) for c in range(d)
    }
    vis_lo = np.zeros(n_lo_tot, dtype=bool)
    sig_lo: dict[Tuple[int, ...], list[list[int]]] = {}
    for seed in range(n_lo_tot):
        if vis_lo[seed]:
            continue
        members, pm, sig = [], {}, []
        for gi in range(G_order):
            img = int(lo_perms[gi, seed])
            if img not in pm:
                pm[img] = len(members)
                members.append(img)
                vis_lo[img] = True
            sig.append(pm[img])
        sig_lo.setdefault(tuple(sig), []).append(members)

    for sig in sorted(sig_lo.keys(), key=lambda s: (max(s), s)):
        orb_list = sig_lo[sig]
        m_t = len(orb_list[0])
        rep = orb_list[0]
        lmap = {e: idx for idx, e in enumerate(rep)}
        lg = np.array(
            [[lmap[int(lo_perms[gi, g_el])] for g_el in rep] for gi in range(G_order)],
            dtype=np.int32,
        )
        for ir_idx, (_, d_ir, ir_mats) in enumerate(irreps):
            P00 = np.zeros((m_t, m_t), dtype=np.float64)
            for gi in range(G_order):
                P00[lg[gi], np.arange(m_t)] += (d_ir / float(G_order)) * ir_mats[gi][0, 0]
            u, sv, _ = np.linalg.svd(P00, full_matrices=False)
            mult = int(np.sum(sv > 0.5))
            if mult == 0:
                continue
            U0 = u[:, :mult]
            copies = [U0]
            for c_idx in range(1, d_ir):
                Pc0 = np.zeros((m_t, m_t), dtype=np.float64)
                for gi in range(G_order):
                    Pc0[lg[gi], np.arange(m_t)] += (
                        d_ir / float(G_order)
                    ) * ir_mats[gi][c_idx, 0]
                copies.append(Pc0 @ U0)
            for j_col in range(mult):
                for members in orb_list:
                    marr = np.asarray(members, dtype=np.int32)
                    for c_idx in range(d_ir):
                        col = np.zeros(n_lo_tot, dtype=np.float64)
                        col[marr] = copies[c_idx][:, j_col]
                        lo_cols_by_ir[(ir_idx, c_idx)].append(col)

    vis_hi = np.zeros(m_hi, dtype=bool)
    sig_hi: dict[Tuple[int, ...], list[list[int]]] = {}
    for seed in range(m_hi):
        if vis_hi[seed]:
            continue
        members, pm, sig = [], {}, []
        for gi in range(G_order):
            img = int(hi_perms[gi, seed])
            if img not in pm:
                pm[img] = len(members)
                members.append(img)
                vis_hi[img] = True
            sig.append(pm[img])
        sig_hi.setdefault(tuple(sig), []).append(members)

    hi_cols_by_ir: dict[Tuple[int, int], list[Tuple[np.ndarray, int]]] = {
        (ir, c): [] for ir, (_, d, _) in enumerate(irreps) for c in range(d)
    }
    by_mt: dict[int, list] = defaultdict(list)
    for sig in sorted(sig_hi.keys(), key=lambda s: (max(s), s)):
        orb_list = sig_hi[sig]
        m_t = len(orb_list[0])
        rep = orb_list[0]
        lmap = {e: idx for idx, e in enumerate(rep)}
        lg = np.array(
            [[lmap[int(hi_perms[gi, g_el])] for g_el in rep] for gi in range(G_order)],
            dtype=np.int32,
        )
        Q_cols = []
        meta = []
        for ir_idx, (_, d_ir, ir_mats) in enumerate(irreps):
            P00 = np.zeros((m_t, m_t), dtype=np.float64)
            for gi in range(G_order):
                P00[lg[gi], np.arange(m_t)] += (d_ir / float(G_order)) * ir_mats[gi][0, 0]
            u, sv, _ = np.linalg.svd(P00, full_matrices=False)
            mult = int(np.sum(sv > 0.5))
            if mult == 0:
                continue
            U0 = u[:, :mult]
            copies = [U0]
            for c_idx in range(1, d_ir):
                Pc0 = np.zeros((m_t, m_t), dtype=np.float64)
                for gi in range(G_order):
                    Pc0[lg[gi], np.arange(m_t)] += (
                        d_ir / float(G_order)
                    ) * ir_mats[gi][c_idx, 0]
                copies.append(Pc0 @ U0)
            for j_col in range(mult):
                for c_idx in range(d_ir):
                    lcol = len(Q_cols)
                    Q_cols.append(copies[c_idx][:, j_col])
                    meta.append((ir_idx, c_idx, lcol))
        Q_sig = np.column_stack(Q_cols)
        if Q_sig.shape != (m_t, m_t) or not np.allclose(
            Q_sig.T @ Q_sig, np.eye(m_t), atol=1e-11
        ):
            raise ValueError(f"Non-orthogonal orbit projector Q_sig for m_t={m_t}")
        by_mt[m_t].append((orb_list, Q_sig, meta))

    ord_canon_idx: list[int] = []
    size_groups: list[_OrbitSizeGroup] = []
    orb_off = 0
    for mt in sorted(by_mt):
        grp_start = orb_off
        Q_list = []
        tot_orbs = 0
        for orb_list, Q_sig, meta in by_mt[mt]:
            n_orbs = len(orb_list)
            for orb_k, members in enumerate(orb_list):
                ord_canon_idx.extend(members)
                marr = np.asarray(members, dtype=np.int32)
                for ir_idx, c_idx, lcol in meta:
                    full_h = np.zeros(m_hi, dtype=np.float64)
                    full_h[marr] = Q_sig[:, lcol]
                    hi_cols_by_ir[(ir_idx, c_idx)].append(
                        (full_h, orb_off + orb_k * mt + lcol)
                    )
            orb_off += n_orbs * mt
            tot_orbs += n_orbs
            if mt > 1:
                Q_list.append(np.broadcast_to(Q_sig[None], (n_orbs, mt, mt)))
        if mt == 1:
            size_groups.append(
                _OrbitSizeGroup(
                    m_t=1, n_orbs_total=tot_orbs, offset=grp_start, Q_fwd=None, Q_bwd=None
                )
            )
        else:
            Qs = np.ascontiguousarray(np.concatenate(Q_list, axis=0), dtype=np.float64)
            size_groups.append(
                _OrbitSizeGroup(
                    m_t=mt,
                    n_orbs_total=tot_orbs,
                    offset=grp_start,
                    Q_fwd=Qs,
                    Q_bwd=np.ascontiguousarray(np.swapaxes(Qs, 1, 2)),
                )
            )

    if orb_off != m_hi:
        raise ValueError("Degree-2 orbit partition size mismatch")
    ord_canon_arr = np.asarray(ord_canon_idx, dtype=np.int32)
    ord_ci = hi_ci[ord_canon_arr]
    ord_cj = hi_cj[ord_canon_arr]
    canon_to_ord = np.empty(m_hi, dtype=np.int32)
    canon_to_ord[ord_canon_arr] = np.arange(m_hi, dtype=np.int32)
    sym_idx_ord = canon_to_ord[sym_idx_canon]

    U_lo_list: list[np.ndarray] = []
    perm_o2s_list: list[int] = []
    blocks_d4: list[_SchurBlockD4] = []
    lo_cur = 0
    hi_cur = 0
    w_bytes = 0
    fmas_w = 0

    for ir_idx, (ir_name, d_ir, _) in enumerate(irreps):
        n_lo = len(lo_cols_by_ir[(ir_idx, 0)])
        n_hi = len(hi_cols_by_ir[(ir_idx, 0)])
        r = n_lo + n_hi
        if r == 0:
            continue
        lo_slices, hi_slices, U_copies = [], [], []
        for c_idx in range(d_ir):
            lo_c = lo_cols_by_ir[(ir_idx, c_idx)]
            hi_c = hi_cols_by_ir[(ir_idx, c_idx)]
            lo_slices.append((lo_cur, lo_cur + n_lo))
            lo_cur += n_lo
            hi_slices.append((hi_cur, hi_cur + n_hi))
            hi_cur += n_hi
            U_lo_list.extend(lo_c)
            for _, opos in hi_c:
                perm_o2s_list.append(opos)
            U_blk = np.zeros((M, r), dtype=np.float64)
            if n_lo:
                U_blk[:n_lo_tot, :n_lo] = np.column_stack(lo_c)
            if n_hi:
                U_blk[n_lo_tot:, n_lo:] = np.column_stack([x[0] for x in hi_c])
            U_copies.append(U_blk)
        W0 = U_copies[0].T @ W_work @ U_copies[0]
        W0 = 0.5 * (W0 + W0.T)
        for c_idx in range(1, d_ir):
            Wc = U_copies[c_idx].T @ W_work @ U_copies[c_idx]
            scale = max(1.0, float(np.max(np.abs(W0))), float(np.max(np.abs(Wc))))
            if not np.allclose(W0, Wc, rtol=1e-8, atol=1e-9 * scale):
                raise ValueError(f"Schur copy mismatch on {ir_name} copy {c_idx}")
        blocks_d4.append(
            _SchurBlockD4(
                name=ir_name,
                dim_irrep=d_ir,
                size=r,
                W=np.ascontiguousarray(W0, dtype=np.float64),
                lo_slices=lo_slices,
                hi_slices=hi_slices,
            )
        )
        w_bytes += r * r * 8
        fmas_w += d_ir * r * r

    U_lo = np.ascontiguousarray(np.column_stack(U_lo_list), dtype=np.float64)
    perm_o2s = np.asarray(perm_o2s_list, dtype=np.int32)
    perm_s2o = np.empty(m_hi, dtype=np.int32)
    perm_s2o[perm_o2s] = np.arange(m_hi, dtype=np.int32)

    fmas_q = sum(g.n_orbs_total * g.m_t * g.m_t for g in size_groups if g.m_t > 1)
    fmas_e = n_lo_tot * n_lo_tot + fmas_q + fmas_w
    fmas_ef = (
        fmas_e + n_lo_tot * n_lo_tot + fmas_q + n_dist * n_dist + n_atoms * n_dist * 3
    )
    w_bytes += (
        U_lo.size + sum(g.Q_fwd.size for g in size_groups if g.Q_fwd is not None)
    ) * 8

    return SchurLinearPlan(
        degree=4,
        n_atoms=n_atoms,
        n_dist=n_dist,
        alpha=alpha,
        decay_kernel=decay_kernel,
        atom_blocks=atom_blocks,
        group_order=G_order,
        center_y=yc,
        c0=c0,
        idx_i=idx_i,
        idx_j=idx_j,
        S_inc=S_inc,
        compile_s=time.perf_counter() - t0,
        total_weight_bytes_fp64=w_bytes,
        est_fmas_e=fmas_e,
        est_fmas_ef=fmas_ef,
        ord_ci=ord_ci,
        ord_cj=ord_cj,
        size_groups=size_groups,
        perm_orb_to_schur=perm_o2s,
        perm_schur_to_orb=perm_s2o,
        sym_idx_ord=sym_idx_ord,
        sym_scale=sym_scale,
        U_lo=U_lo,
        blocks_d4=blocks_d4,
    )


def _numpy_eval_y_and_grad(plan: SchurLinearPlan, y_raw: np.ndarray) -> Tuple[float, np.ndarray]:
    """Pure NumPy reference evaluation of a compiled SchurLinearPlan for compile-time verification."""
    y = y_raw - plan.center_y
    if plan.degree <= 3:
        v2 = plan.W2 @ y
        if plan.blocks_d3:
            z1 = plan.U1_T @ y
            h2_parts = []
            for bl in plan.blocks_d3:
                for s0, s1 in bl.z1_slices:
                    h2_parts.append(bl.W12_T @ z1[s0:s1])
            h2_schur = np.concatenate(h2_parts)
            h2_orb = h2_schur[plan.perm_orb_to_schur]
            ord_parts = []
            for g in plan.size_groups:
                s0 = g.offset
                s1 = s0 + g.n_orbs_total * g.n_act_per_orb
                ch = h2_orb[s0:s1].reshape((g.n_orbs_total, g.n_act_per_orb))
                ord_parts.append(np.einsum("ka,kam->km", ch, g.Q_fwd).reshape((-1,)))
            h_ord = np.concatenate(ord_parts)
            if plan.has_inactive_pad_d3:
                h_ord = np.concatenate([h_ord, np.zeros(1, dtype=np.float64)])
            v3 = h_ord[plan.sym_idx_ord] @ y
        else:
            v3 = np.zeros_like(y)
        E = plan.c0 + float(np.dot(plan.w1, y) + np.dot(y, v2 + (1.0 / 3.0) * v3))
        g_y = plan.w1 + 2.0 * v2 + v3
        return E, g_y

    y_pad = np.concatenate([np.ones(1, dtype=np.float64), y])
    Z_lo = plan.U_lo.T @ y_pad
    y_ord = y[plan.ord_ci] * y[plan.ord_cj]
    z_parts = []
    for g in plan.size_groups:
        s0 = g.offset
        s1 = s0 + g.n_orbs_total * g.m_t
        ch = y_ord[s0:s1]
        if g.m_t == 1:
            z_parts.append(ch)
        else:
            z_parts.append(
                np.einsum("km,kmn->kn", ch.reshape((g.n_orbs_total, g.m_t)), g.Q_fwd).reshape((-1,))
            )
    Z_hi = np.concatenate(z_parts)[plan.perm_orb_to_schur]
    E = plan.c0
    g_lo = np.zeros_like(Z_lo)
    g_hi = np.zeros_like(Z_hi)
    for bl in plan.blocks_d4:
        for (ls, le), (hs, he) in zip(bl.lo_slices, bl.hi_slices):
            z = np.concatenate([Z_lo[ls:le], Z_hi[hs:he]])
            t = bl.W @ z
            E += float(np.dot(z, t))
            gt = 2.0 * t
            n_lo = le - ls
            if n_lo > 0:
                g_lo[ls:le] = gt[:n_lo]
            if he > hs:
                g_hi[hs:he] = gt[n_lo:]
    g_ypad = plan.U_lo @ g_lo
    g_z_orb = g_hi[plan.perm_schur_to_orb]
    b_parts = []
    for g in plan.size_groups:
        s0 = g.offset
        s1 = s0 + g.n_orbs_total * g.m_t
        ch = g_z_orb[s0:s1]
        if g.m_t == 1:
            b_parts.append(ch)
        else:
            b_parts.append(
                np.einsum("km,kmn->kn", ch.reshape((g.n_orbs_total, g.m_t)), g.Q_bwd).reshape((-1,))
            )
    g_y_ord = np.concatenate(b_parts)
    g_y = g_ypad[1:] + (g_y_ord[plan.sym_idx_ord] * plan.sym_scale) @ y
    return E, g_y


def _verify_plan_exact(
    plan: SchurLinearPlan,
    monomial_coeffs: dict[Tuple[Tuple[int, int], ...], float],
) -> bool:
    """2-point FP64 exactness verification of both E(y) and dE/dy at compile time."""
    rng = np.random.default_rng(0x53434855)
    for _ in range(2):
        y = rng.uniform(0.25, 0.85, size=plan.n_dist)
        e_ref = 0.0
        g_ref = np.zeros(plan.n_dist, dtype=np.float64)
        for mon, c_val in monomial_coeffs.items():
            if not mon:
                e_ref += c_val
                continue
            prod = c_val
            for var, exp in mon:
                prod *= y[var] ** exp
            e_ref += prod
            for var, exp in mon:
                g_ref[var] += prod * (exp / y[var])
        e_got, g_got = _numpy_eval_y_and_grad(plan, y)
        e_scale = max(1.0, abs(e_ref))
        g_scale = max(1.0, float(np.max(np.abs(g_ref)))) if g_ref.size else 1.0
        if abs(e_got - e_ref) > 1e-10 * e_scale:
            return False
        if g_ref.size and float(np.max(np.abs(g_got - g_ref))) > 1e-9 * g_scale:
            return False
    return True


def compile_schur_linear_plan(
    flat_u8: np.ndarray,
    orbit_len: np.ndarray,
    coeffs: np.ndarray,
    *,
    alpha: float = 1.0,
    decay_kernel: str = "morse",
    atom_blocks: Optional[Sequence[Sequence[int]]] = None,
    center_y: Optional[np.ndarray] = None,
    verify: bool = True,
) -> Optional[SchurLinearPlan]:
    """Compile any degree <= 4 linear PIP into a verified ``SchurLinearPlan``.

    Returns ``None`` cleanly on unsupported degrees (> 4) or if compile-time
    exactness verification fails (enabling seamless fallback).
    """
    t0 = time.perf_counter()
    n_atoms, n_dist, max_deg, monos = monomial_dict_from_flat_orbit_lens(
        flat_u8, orbit_len, coeffs
    )
    if max_deg > 4 or n_dist == 0:
        return None

    blocks_list = (
        detect_symmetry_atom_blocks(n_atoms, monos)
        if atom_blocks is None
        else [list(b) for b in atom_blocks]
    )

    try:
        if max_deg <= 3:
            plan = _compile_d3_euler_schur(
                n_atoms, n_dist, monos, blocks_list, alpha, decay_kernel, center_y, t0
            )
        else:
            plan = _compile_d4_schur(
                n_atoms, n_dist, monos, blocks_list, alpha, decay_kernel, center_y, t0
            )
    except ValueError:
        # Retry once with trivial symmetry G={e} in case of numerical near-symmetry
        if atom_blocks is None and any(len(b) > 1 for b in blocks_list):
            trivial = [[i] for i in range(n_atoms)]
            try:
                if max_deg <= 3:
                    plan = _compile_d3_euler_schur(
                        n_atoms, n_dist, monos, trivial, alpha, decay_kernel, center_y, t0
                    )
                else:
                    plan = _compile_d4_schur(
                        n_atoms, n_dist, monos, trivial, alpha, decay_kernel, center_y, t0
                    )
            except Exception:
                return None
        else:
            return None

    if verify and not _verify_plan_exact(plan, monos):
        return None
    return plan


# =============================================================================
# 3. Fused Sparse Q Bucket Compilers (for Batch SoA & GPU Single-Frame)
# =============================================================================


def _build_fused_q_buckets_d3(
    plan: SchurLinearPlan,
) -> Tuple[list[Tuple[int, np.ndarray, np.ndarray]], np.ndarray, bool]:
    perm_o_from_s = plan.perm_orb_to_schur
    rows_by_k: dict[int, list[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)

    old_pos = 0
    for g in plan.size_groups:
        s0 = g.offset
        n_act = g.n_act_per_orb
        mt = g.m_t
        Q = g.Q_fwd
        assert Q is not None
        for orb_k in range(g.n_orbs_total):
            schur_ids = perm_o_from_s[s0 + orb_k * n_act : s0 + (orb_k + 1) * n_act]
            q_mat = Q[orb_k]
            for m_i in range(mt):
                col = q_mat[:, m_i]
                nz = np.nonzero(np.abs(col) > 1e-14)[0]
                k = len(nz)
                if k == 0:
                    rows_by_k[0].append(
                        (old_pos, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64))
                    )
                else:
                    rows_by_k[_bucket_width(k)].append((old_pos, schur_ids[nz], col[nz]))
                old_pos += 1

    new_pos_map = np.full(plan.m_hi_active_d3 + 1, -1, dtype=np.int32)
    buckets: list[Tuple[int, np.ndarray, np.ndarray]] = []
    cur = 0
    for bw in sorted(k for k in rows_by_k if k > 0):
        entries = rows_by_k[bw]
        n_out = len(entries)
        idx_mat = np.zeros((n_out, bw), dtype=np.int32)
        val_mat = np.zeros((n_out, bw), dtype=np.float64)
        for r_i, (op, s_ids, vals) in enumerate(entries):
            new_pos_map[op] = cur + r_i
            L = len(s_ids)
            idx_mat[r_i, :L] = s_ids
            val_mat[r_i, :L] = vals
        buckets.append((bw, idx_mat, val_mat))
        cur += n_out

    pad_slot = cur
    need_pad = plan.has_inactive_pad_d3 or (0 in rows_by_k)
    if 0 in rows_by_k:
        for op, _, _ in rows_by_k[0]:
            new_pos_map[op] = pad_slot
    if plan.has_inactive_pad_d3:
        new_pos_map[plan.m_hi_active_d3] = pad_slot

    sym_idx_new = new_pos_map[plan.sym_idx_ord]
    return buckets, sym_idx_new, need_pad


def _build_fused_q_buckets_d4(plan: SchurLinearPlan):
    assert plan.ord_ci is not None
    m_hi = len(plan.ord_ci)
    orb_to_fwd: list[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * m_hi
    y_to_bwd: list[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * m_hi
    perm_o2s = plan.perm_orb_to_schur
    perm_s2o = plan.perm_schur_to_orb

    for g in plan.size_groups:
        s0 = g.offset
        mt = g.m_t
        if mt == 1:
            for k in range(g.n_orbs_total):
                p = s0 + k
                orb_to_fwd[p] = (
                    np.array([p], dtype=np.int32),
                    np.array([1.0], dtype=np.float64),
                )
                y_to_bwd[p] = (
                    np.array([perm_s2o[p]], dtype=np.int32),
                    np.array([1.0], dtype=np.float64),
                )
        else:
            Q = g.Q_fwd
            assert Q is not None
            for orb_k in range(g.n_orbs_total):
                base = s0 + orb_k * mt
                q_mat = Q[orb_k]
                y_ids = np.arange(base, base + mt, dtype=np.int32)
                schur_ids_for_orb = perm_s2o[base : base + mt]
                for l_i in range(mt):
                    col = q_mat[:, l_i]
                    nz = np.nonzero(np.abs(col) > 1e-14)[0]
                    orb_to_fwd[base + l_i] = (y_ids[nz], col[nz])
                for m_i in range(mt):
                    row = q_mat[m_i, :]
                    nz = np.nonzero(np.abs(row) > 1e-14)[0]
                    y_to_bwd[base + m_i] = (schur_ids_for_orb[nz], row[nz])

    def pack_buckets(entries_list, out_order: Optional[np.ndarray]):
        by_bw: dict[int, list[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
        n = len(entries_list)
        for pos in range(n):
            src_idx, w = entries_list[pos if out_order is None else int(out_order[pos])]
            by_bw[_bucket_width(len(src_idx))].append((pos, src_idx, w))
        buckets = []
        concat_order = []
        for bw in sorted(by_bw):
            ents = by_bw[bw]
            n_out = len(ents)
            idx_mat = np.zeros((n_out, bw), dtype=np.int32)
            val_mat = np.zeros((n_out, bw), dtype=np.float64)
            for r_i, (orig_pos, s_ids, vals) in enumerate(ents):
                L = len(s_ids)
                idx_mat[r_i, :L] = s_ids
                val_mat[r_i, :L] = vals
                concat_order.append(orig_pos)
            buckets.append((bw, idx_mat, val_mat))
        inv_order = np.empty(n, dtype=np.int32)
        inv_order[np.asarray(concat_order, dtype=np.int32)] = np.arange(n, dtype=np.int32)
        return buckets, inv_order

    fwd_buckets, fwd_inv = pack_buckets(orb_to_fwd, perm_o2s)
    bwd_buckets, bwd_inv = pack_buckets(y_to_bwd, None)
    sym_idx_bwd = bwd_inv[plan.sym_idx_ord]
    return fwd_buckets, fwd_inv, bwd_buckets, sym_idx_bwd


# =============================================================================
# 4. Pure-JAX Unified Evaluators (Precision.HIGHEST Everywhere, Full AD Support)
# =============================================================================


def _dot_hi(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.dot(a, b, precision=jax.lax.Precision.HIGHEST)


def _pair_geom_1d(
    x1: jax.Array,
    idx_i: jax.Array,
    idx_j: jax.Array,
    decay_kernel: str,
    inv_neg_a: jax.Array,
    alpha_t: jax.Array,
):
    diff = x1[idx_i] - x1[idx_j]
    r2 = jnp.sum(diff * diff, axis=-1)
    safe_r = jnp.sqrt(jnp.where(r2 > 0.0, r2, jnp.ones_like(r2)))
    r = jnp.where(r2 > 0.0, safe_r, jnp.zeros_like(r2))
    if decay_kernel == "morse":
        y_raw = jnp.exp(r * inv_neg_a)
        dy_dr_over_r = jnp.where(
            r2 > 0.0, (y_raw * inv_neg_a) / safe_r, jnp.zeros_like(r)
        )
    else:
        y_raw = alpha_t / r
        dy_dr_over_r = -y_raw / r2
    return diff, y_raw, dy_dr_over_r


def _pair_geom_batch_soa(
    xb: jax.Array,
    idx_i: jax.Array,
    idx_j: jax.Array,
    decay_kernel: str,
    inv_neg_a: jax.Array,
    alpha_t: jax.Array,
):
    """xb: (B, N, 3) -> diff_T (D, 3, B), y_raw_T (D, B), dy_dr_over_r_T (D, B)."""
    x_T = jnp.transpose(xb, (1, 2, 0))
    diff_T = x_T[idx_i] - x_T[idx_j]
    r2_T = jnp.sum(diff_T * diff_T, axis=1)
    safe_r_T = jnp.sqrt(jnp.where(r2_T > 0.0, r2_T, jnp.ones_like(r2_T)))
    r_T = jnp.where(r2_T > 0.0, safe_r_T, jnp.zeros_like(r2_T))
    if decay_kernel == "morse":
        y_raw_T = jnp.exp(r_T * inv_neg_a)
        dy_dr_over_r_T = jnp.where(
            r2_T > 0.0, (y_raw_T * inv_neg_a) / safe_r_T, jnp.zeros_like(r_T)
        )
    else:
        y_raw_T = alpha_t / r_T
        dy_dr_over_r_T = -y_raw_T / r2_T
    return diff_T, y_raw_T, dy_dr_over_r_T


def _build_jax_evaluators(
    plan: SchurLinearPlan,
    *,
    dtype: Any,
    platform: str,
) -> dict[str, Callable]:
    """Build 100% pure-JAX evaluators (zero custom_vjp, Precision.HIGHEST everywhere)."""
    dt = jnp.dtype(dtype)
    two = jnp.asarray(2.0, dtype=dt)
    third = jnp.asarray(1.0 / 3.0, dtype=dt)
    idx_i_j = jnp.asarray(plan.idx_i, dtype=jnp.int32)
    idx_j_j = jnp.asarray(plan.idx_j, dtype=jnp.int32)
    inv_neg_a = jnp.asarray(-1.0 / plan.alpha, dtype=dt)
    alpha_t = jnp.asarray(plan.alpha, dtype=dt)
    yc_j = jnp.asarray(plan.center_y, dtype=dt)
    has_center = bool(np.any(plan.center_y != 0.0))
    c0_j = jnp.asarray(plan.c0, dtype=dt)
    S_inc_j = jnp.asarray(plan.S_inc, dtype=dt)
    N, D = plan.n_atoms, plan.n_dist
    kernel = plan.decay_kernel
    is_gpu = platform == "gpu"

    if plan.degree <= 3:
        w1_j = jnp.asarray(plan.w1, dtype=dt)
        W2_j = jnp.asarray(plan.W2, dtype=dt)
        has_cubic = bool(plan.blocks_d3)

        if not has_cubic:
            def eval_y_1d(y_raw: jax.Array) -> jax.Array:
                y = (y_raw.astype(dt) - yc_j) if has_center else y_raw.astype(dt)
                v2 = _dot_hi(W2_j, y)
                return c0_j + _dot_hi(w1_j, y) + _dot_hi(y, v2)

            def eval_1d_e(x1: jax.Array) -> jax.Array:
                _, y_raw, _ = _pair_geom_1d(
                    x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
                )
                return eval_y_1d(y_raw)

            def eval_1d_ef(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
                diff, y_raw, dy_dr_over_r = _pair_geom_1d(
                    x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
                )
                y = (y_raw - yc_j) if has_center else y_raw
                v2 = _dot_hi(W2_j, y)
                E = c0_j + _dot_hi(w1_j, y) + _dot_hi(y, v2)
                g_y = w1_j + two * v2
                F = -_mm_hi(S_inc_j, diff * (g_y * dy_dr_over_r)[:, None])
                return E, F

            def eval_batch_e(xb: jax.Array) -> jax.Array:
                _, y_raw_T, _ = _pair_geom_batch_soa(
                    xb.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
                )
                y_T = (y_raw_T - yc_j[:, None]) if has_center else y_raw_T
                v2_T = _mm_hi(W2_j, y_T)
                return c0_j + _dot_hi(w1_j, y_T) + jnp.sum(y_T * v2_T, axis=0)

            def eval_batch_ef(xb: jax.Array) -> Tuple[jax.Array, jax.Array]:
                B = xb.shape[0]
                diff_T, y_raw_T, dy_dr_over_r_T = _pair_geom_batch_soa(
                    xb.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
                )
                y_T = (y_raw_T - yc_j[:, None]) if has_center else y_raw_T
                v2_T = _mm_hi(W2_j, y_T)
                E = c0_j + _dot_hi(w1_j, y_T) + jnp.sum(y_T * v2_T, axis=0)
                g_y_T = w1_j[:, None] + two * v2_T
                g_diff_T = diff_T * (g_y_T * dy_dr_over_r_T)[:, None, :]
                F_T = -_mm_hi(S_inc_j, g_diff_T.reshape((D, 3 * B))).reshape((N, 3, B))
                return E, jnp.transpose(F_T, (2, 0, 1))

            return {
                "eval_y_1d": eval_y_1d,
                "eval_1d_e": eval_1d_e,
                "eval_1d_ef": eval_1d_ef,
                "eval_batch_e": eval_batch_e,
                "eval_batch_ef": eval_batch_ef,
            }

        U1_T_j = jnp.asarray(plan.U1_T, dtype=dt)

        # ---- CPU b=1 AoS OrbitSizeGroup path ----
        b3_aos = [
            (bl, jnp.asarray(bl.W12_T, dtype=dt), jnp.asarray(bl.W12_T.T, dtype=dt))
            for bl in plan.blocks_d3
        ]
        perm_o_from_s = jnp.asarray(plan.perm_orb_to_schur, dtype=jnp.int32)
        sym_idx_aos = jnp.asarray(plan.sym_idx_ord, dtype=jnp.int32)
        has_pad_aos = plan.has_inactive_pad_d3
        grp_aos = [
            (
                g.m_t,
                g.n_act_per_orb,
                g.n_orbs_total,
                g.offset,
                g.offset + g.n_orbs_total * g.n_act_per_orb,
                jnp.asarray(g.Q_fwd, dtype=dt),
            )
            for g in plan.size_groups
        ]

        def _compute_v3_1d_cpu(y: jax.Array) -> jax.Array:
            z1 = _dot_hi(U1_T_j, y)
            h2_parts = []
            for bl, W12_T, W12 in b3_aos:
                if bl.dim_irrep == 1:
                    s0, s1 = bl.z1_slices[0]
                    h2_parts.append(_dot_hi(W12_T, z1[s0:s1]))
                else:
                    Z1_c = jnp.stack([z1[s0:s1] for s0, s1 in bl.z1_slices], axis=0)
                    H2_c = _mm_hi(Z1_c, W12)
                    h2_parts.append(H2_c.reshape((-1,)))
            h2_schur = jnp.concatenate(h2_parts)
            h2_orb = h2_schur[perm_o_from_s]
            ord_parts = []
            for mt, n_act, n_orbs, s0, s1, Qs in grp_aos:
                ch = h2_orb[s0:s1].reshape((n_orbs, n_act))
                ord_parts.append(
                    jnp.einsum(
                        "ka,kam->km", ch, Qs, precision=jax.lax.Precision.HIGHEST
                    ).reshape((-1,))
                )
            h_ord = jnp.concatenate(ord_parts)
            if has_pad_aos:
                h_ord = jnp.concatenate([h_ord, jnp.zeros((1,), dtype=dt)])
            return _dot_hi(h_ord[sym_idx_aos], y)

        # ---- Unified Batch SoA (and GPU b=1) Collapsed W + Fused Q Buckets ----
        m1_1_src_list, m1_1_w_list = [], []
        med_copies = []
        big_blocks = []
        old_to_new_h2 = np.empty(plan.n_h2_active, dtype=np.int32)
        new_h2_cur = 0

        for bl in plan.blocks_d3:
            if bl.m1 == 1:
                for (zs0, zs1), (hs0, hs1) in zip(bl.z1_slices, bl.h2_slices):
                    m1_1_src_list.append(np.full(bl.m2, zs0, dtype=np.int32))
                    m1_1_w_list.append(bl.W12_T[:, 0].copy())
                    old_to_new_h2[hs0:hs1] = np.arange(
                        new_h2_cur, new_h2_cur + bl.m2, dtype=np.int32
                    )
                    new_h2_cur += bl.m2
            elif bl.m1 <= 32:
                for (zs0, zs1), (hs0, hs1) in zip(bl.z1_slices, bl.h2_slices):
                    med_copies.append((zs0, zs1, hs0, hs1, bl.W12_T))
            else:
                big_blocks.append(bl)

        has_m1_1 = len(m1_1_src_list) > 0
        m1_1_src_j = (
            jnp.asarray(np.concatenate(m1_1_src_list), dtype=jnp.int32)
            if has_m1_1
            else None
        )
        m1_1_w_j = (
            jnp.asarray(np.concatenate(m1_1_w_list), dtype=dt) if has_m1_1 else None
        )

        has_med = len(med_copies) > 0
        if has_med:
            n_med = len(med_copies)
            max_m1 = max(e[1] - e[0] for e in med_copies)
            max_m2 = max(e[3] - e[2] for e in med_copies)
            med_W = np.zeros((n_med, max_m2, max_m1), dtype=np.float64)
            med_z_idx = np.zeros((n_med, max_m1), dtype=np.int32)
            med_z_mask = np.zeros((n_med, max_m1), dtype=np.float64)
            for ci, (zs0, zs1, hs0, hs1, W_t) in enumerate(med_copies):
                l1 = zs1 - zs0
                l2 = hs1 - hs0
                med_W[ci, :l2, :l1] = W_t
                med_z_idx[ci, :l1] = np.arange(zs0, zs1, dtype=np.int32)
                med_z_mask[ci, :l1] = 1.0
                old_to_new_h2[hs0:hs1] = (
                    new_h2_cur + ci * max_m2 + np.arange(l2, dtype=np.int32)
                )
            new_h2_cur += n_med * max_m2
            med_W_j = jnp.asarray(med_W, dtype=dt)
            med_z_idx_j = jnp.asarray(med_z_idx, dtype=jnp.int32)
            med_z_mask_j = jnp.asarray(med_z_mask, dtype=dt)
        else:
            med_W_j = med_z_idx_j = med_z_mask_j = None

        big_specs = []
        for bl in big_blocks:
            for (zs0, zs1), (hs0, hs1) in zip(bl.z1_slices, bl.h2_slices):
                old_to_new_h2[hs0:hs1] = np.arange(
                    new_h2_cur, new_h2_cur + bl.m2, dtype=np.int32
                )
                new_h2_cur += bl.m2
            big_specs.append((bl, jnp.asarray(bl.W12_T, dtype=dt)))

        q_buckets_raw, sym_idx_new, need_pad = _build_fused_q_buckets_d3(plan)
        q_buckets = [
            (bw, jnp.asarray(old_to_new_h2[im], dtype=jnp.int32), jnp.asarray(vm, dtype=dt))
            for bw, im, vm in q_buckets_raw
        ]
        sym_idx_fused = jnp.asarray(sym_idx_new, dtype=jnp.int32)

        def _compute_v3_1d_gpu(y: jax.Array) -> jax.Array:
            z1 = _dot_hi(U1_T_j, y)
            h2_parts = []
            if has_m1_1:
                h2_parts.append(z1[m1_1_src_j] * m1_1_w_j)
            if has_med:
                z_m = z1[med_z_idx_j] * med_z_mask_j
                h_m = jnp.einsum(
                    "cmk,ck->cm", med_W_j, z_m, precision=jax.lax.Precision.HIGHEST
                )
                h2_parts.append(h_m.reshape((-1,)))
            for bl, W12_T in big_specs:
                if bl.dim_irrep == 1:
                    s0, s1 = bl.z1_slices[0]
                    h2_parts.append(_dot_hi(W12_T, z1[s0:s1]))
                else:
                    Z1_c = jnp.stack([z1[s0:s1] for s0, s1 in bl.z1_slices], axis=1)
                    H2_c = _mm_hi(W12_T, Z1_c)
                    h2_parts.append(H2_c.T.reshape((-1,)))
            h2_new = jnp.concatenate(h2_parts)
            ord_parts = []
            for bw, idx_m, val_m in q_buckets:
                if bw == 1:
                    ord_parts.append(h2_new[idx_m[:, 0]] * val_m[:, 0])
                else:
                    ord_parts.append(jnp.sum(h2_new[idx_m] * val_m, axis=-1))
            if need_pad:
                ord_parts.append(jnp.zeros((1,), dtype=dt))
            h_ord = jnp.concatenate(ord_parts)
            return jnp.sum(h_ord[sym_idx_fused] * y[None, :], axis=-1)

        _compute_v3_1d = _compute_v3_1d_gpu if is_gpu else _compute_v3_1d_cpu

        def eval_y_1d(y_raw: jax.Array) -> jax.Array:
            y = (y_raw.astype(dt) - yc_j) if has_center else y_raw.astype(dt)
            v3 = _compute_v3_1d(y)
            v2 = _dot_hi(W2_j, y)
            return c0_j + _dot_hi(w1_j, y) + _dot_hi(y, v2 + third * v3)

        def eval_1d_e(x1: jax.Array) -> jax.Array:
            _, y_raw, _ = _pair_geom_1d(
                x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
            )
            return eval_y_1d(y_raw)

        def eval_1d_ef(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
            diff, y_raw, dy_dr_over_r = _pair_geom_1d(
                x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
            )
            y = (y_raw - yc_j) if has_center else y_raw
            v3 = _compute_v3_1d(y)
            v2 = _dot_hi(W2_j, y)
            E = c0_j + _dot_hi(w1_j, y) + _dot_hi(y, v2 + third * v3)
            g_y = w1_j + two * v2 + v3
            F = -_mm_hi(S_inc_j, diff * (g_y * dy_dr_over_r)[:, None])
            return E, F

        def _compute_v3_batch_soa(y_T: jax.Array) -> jax.Array:
            B = y_T.shape[1]
            z1_T = _mm_hi(U1_T_j, y_T)
            h2_parts = []
            if has_m1_1:
                h2_parts.append(z1_T[m1_1_src_j] * m1_1_w_j[:, None])
            if has_med:
                z_m = z1_T[med_z_idx_j] * med_z_mask_j[:, :, None]
                h_m = _mm_hi(med_W_j, z_m)
                h2_parts.append(h_m.reshape((-1, B)))
            for bl, W12_T in big_specs:
                if bl.dim_irrep == 1:
                    s0, s1 = bl.z1_slices[0]
                    h2_parts.append(_mm_hi(W12_T, z1_T[s0:s1]))
                else:
                    z_cat = jnp.concatenate(
                        [z1_T[s0:s1] for s0, s1 in bl.z1_slices], axis=1
                    )
                    h_cat = _mm_hi(W12_T, z_cat)
                    h2_parts.append(
                        jnp.swapaxes(
                            h_cat.reshape((bl.m2, bl.dim_irrep, B)), 0, 1
                        ).reshape((bl.dim_irrep * bl.m2, B))
                    )
            h2_new = jnp.concatenate(h2_parts, axis=0)
            ord_parts = []
            for bw, idx_m, val_m in q_buckets:
                if bw == 1:
                    ord_parts.append(h2_new[idx_m[:, 0]] * val_m[:, 0:1])
                else:
                    ord_parts.append(jnp.sum(h2_new[idx_m] * val_m[:, :, None], axis=1))
            if need_pad:
                ord_parts.append(jnp.zeros((1, B), dtype=dt))
            h_ord_T = jnp.concatenate(ord_parts, axis=0)
            return jnp.sum(h_ord_T[sym_idx_fused] * y_T[None, :, :], axis=1)

        def eval_batch_e(xb: jax.Array) -> jax.Array:
            _, y_raw_T, _ = _pair_geom_batch_soa(
                xb.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
            )
            y_T = (y_raw_T - yc_j[:, None]) if has_center else y_raw_T
            v3_T = _compute_v3_batch_soa(y_T)
            v2_T = _mm_hi(W2_j, y_T)
            return c0_j + _dot_hi(w1_j, y_T) + jnp.sum(y_T * (v2_T + third * v3_T), axis=0)

        def eval_batch_ef(xb: jax.Array) -> Tuple[jax.Array, jax.Array]:
            B = xb.shape[0]
            diff_T, y_raw_T, dy_dr_over_r_T = _pair_geom_batch_soa(
                xb.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
            )
            y_T = (y_raw_T - yc_j[:, None]) if has_center else y_raw_T
            v3_T = _compute_v3_batch_soa(y_T)
            v2_T = _mm_hi(W2_j, y_T)
            E = c0_j + _dot_hi(w1_j, y_T) + jnp.sum(y_T * (v2_T + third * v3_T), axis=0)
            g_y_T = w1_j[:, None] + two * v2_T + v3_T
            g_diff_T = diff_T * (g_y_T * dy_dr_over_r_T)[:, None, :]
            F_T = -_mm_hi(S_inc_j, g_diff_T.reshape((D, 3 * B))).reshape((N, 3, B))
            return E, jnp.transpose(F_T, (2, 0, 1))

        return {
            "eval_y_1d": eval_y_1d,
            "eval_1d_e": eval_1d_e,
            "eval_1d_ef": eval_1d_ef,
            "eval_batch_e": eval_batch_e,
            "eval_batch_ef": eval_batch_ef,
        }

    # ---- Degree == 4 Exact Symmetric Schur Bilinear ----
    assert plan.U_lo is not None and plan.ord_ci is not None and plan.ord_cj is not None
    assert plan.blocks_d4 is not None
    U_lo_j = jnp.asarray(plan.U_lo, dtype=dt)
    U_lo_T_j = jnp.asarray(plan.U_lo.T, dtype=dt)
    ord_ci_j = jnp.asarray(plan.ord_ci, dtype=jnp.int32)
    ord_cj_j = jnp.asarray(plan.ord_cj, dtype=jnp.int32)
    sym_scale_j = jnp.asarray(plan.sym_scale, dtype=dt)

    # ---- CPU b=1 AoS OrbitSizeGroup path ----
    perm_o2s = jnp.asarray(plan.perm_orb_to_schur, dtype=jnp.int32)
    perm_s2o = jnp.asarray(plan.perm_schur_to_orb, dtype=jnp.int32)
    sym_idx_aos = jnp.asarray(plan.sym_idx_ord, dtype=jnp.int32)
    grp_d4 = []
    for g in plan.size_groups:
        s0 = g.offset
        s1 = g.offset + g.n_orbs_total * g.m_t
        if g.m_t == 1:
            grp_d4.append((1, g.n_orbs_total, s0, s1, None, None))
        else:
            grp_d4.append(
                (
                    g.m_t,
                    g.n_orbs_total,
                    s0,
                    s1,
                    jnp.asarray(g.Q_fwd, dtype=dt),
                    jnp.asarray(g.Q_bwd, dtype=dt),
                )
            )
    block_ws = [(bl, jnp.asarray(bl.W, dtype=dt)) for bl in plan.blocks_d4]

    def _proj_fwd_1d_cpu(y: jax.Array) -> jax.Array:
        y_ord = y[ord_ci_j] * y[ord_cj_j]
        parts = []
        for mt, n_orbs, s0, s1, Qs, _ in grp_d4:
            ch = y_ord[s0:s1]
            if mt == 1:
                parts.append(ch)
            else:
                parts.append(
                    jnp.einsum(
                        "km,kmn->kn",
                        ch.reshape((n_orbs, mt)),
                        Qs,
                        precision=jax.lax.Precision.HIGHEST,
                    ).reshape((-1,))
                )
        return jnp.concatenate(parts)[perm_o2s]

    def _proj_bwd_1d_cpu(g_Z_hi: jax.Array) -> jax.Array:
        g_z_orb = g_Z_hi[perm_s2o]
        parts = []
        for mt, n_orbs, s0, s1, _, QsT in grp_d4:
            ch = g_z_orb[s0:s1]
            if mt == 1:
                parts.append(ch)
            else:
                parts.append(
                    jnp.einsum(
                        "km,kmn->kn",
                        ch.reshape((n_orbs, mt)),
                        QsT,
                        precision=jax.lax.Precision.HIGHEST,
                    ).reshape((-1,))
                )
        return jnp.concatenate(parts)

    def _eval_y_1d_cpu(y_raw: jax.Array) -> jax.Array:
        y = (y_raw.astype(dt) - yc_j) if has_center else y_raw.astype(dt)
        y_pad = jnp.concatenate([jnp.ones((1,), dtype=dt), y])
        Z_lo = _dot_hi(U_lo_T_j, y_pad)
        Z_hi = _proj_fwd_1d_cpu(y)
        E = jnp.asarray(0.0, dtype=dt)
        for bl, Wj in block_ws:
            if bl.dim_irrep == 1:
                ls, le = bl.lo_slices[0]
                hs, he = bl.hi_slices[0]
                z = (
                    Z_hi[hs:he]
                    if ls == le
                    else (Z_lo[ls:le] if hs == he else jnp.concatenate([Z_lo[ls:le], Z_hi[hs:he]]))
                )
                E = E + _dot_hi(z, _dot_hi(Wj, z))
            else:
                zs = [
                    Z_hi[hs:he]
                    if ls == le
                    else (Z_lo[ls:le] if hs == he else jnp.concatenate([Z_lo[ls:le], Z_hi[hs:he]]))
                    for (ls, le), (hs, he) in zip(bl.lo_slices, bl.hi_slices)
                ]
                Z2 = jnp.stack(zs, axis=0)
                E = E + jnp.sum(Z2 * _mm_hi(Z2, Wj))
        return c0_j + E

    def _eval_1d_ef_cpu(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
        diff, y_raw, dy_dr_over_r = _pair_geom_1d(
            x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
        )
        y = (y_raw - yc_j) if has_center else y_raw
        y_pad = jnp.concatenate([jnp.ones((1,), dtype=dt), y])
        Z_lo = _dot_hi(U_lo_T_j, y_pad)
        Z_hi = _proj_fwd_1d_cpu(y)
        E = jnp.asarray(0.0, dtype=dt)
        g_lo_parts: dict[int, jax.Array] = {}
        g_hi_parts: dict[int, jax.Array] = {}
        for bl, Wj in block_ws:
            if bl.dim_irrep == 1:
                ls, le = bl.lo_slices[0]
                hs, he = bl.hi_slices[0]
                z = (
                    Z_hi[hs:he]
                    if ls == le
                    else (Z_lo[ls:le] if hs == he else jnp.concatenate([Z_lo[ls:le], Z_hi[hs:he]]))
                )
                t = _dot_hi(Wj, z)
                E = E + _dot_hi(z, t)
                gt = two * t
                n_lo = le - ls
                if n_lo > 0:
                    g_lo_parts[ls] = gt[:n_lo]
                if he > hs:
                    g_hi_parts[hs] = gt[n_lo:]
            else:
                zs = [
                    Z_hi[hs:he]
                    if ls == le
                    else (Z_lo[ls:le] if hs == he else jnp.concatenate([Z_lo[ls:le], Z_hi[hs:he]]))
                    for (ls, le), (hs, he) in zip(bl.lo_slices, bl.hi_slices)
                ]
                Z2 = jnp.stack(zs, axis=0)
                T2 = _mm_hi(Z2, Wj)
                E = E + jnp.sum(Z2 * T2)
                GT2 = two * T2
                for c_idx, ((ls, le), (hs, he)) in enumerate(
                    zip(bl.lo_slices, bl.hi_slices)
                ):
                    n_lo = le - ls
                    if n_lo > 0:
                        g_lo_parts[ls] = GT2[c_idx, :n_lo]
                    if he > hs:
                        g_hi_parts[hs] = GT2[c_idx, n_lo:]
        g_Z_lo = jnp.concatenate([g_lo_parts[k] for k in sorted(g_lo_parts)])
        g_Z_hi = jnp.concatenate([g_hi_parts[k] for k in sorted(g_hi_parts)])
        g_ypad = _dot_hi(g_Z_lo, U_lo_T_j)
        g_y_ord = _proj_bwd_1d_cpu(g_Z_hi)
        g_y = g_ypad[1:] + _dot_hi(g_y_ord[sym_idx_aos] * sym_scale_j, y)
        F = -_mm_hi(S_inc_j, diff * (g_y * dy_dr_over_r)[:, None])
        return c0_j + E, F

    # ---- Unified Batch SoA (and GPU b=1) Packed Small W + Fused Q Buckets ----
    fwd_buckets_raw, fwd_inv, bwd_buckets_raw, sym_idx_bwd = _build_fused_q_buckets_d4(
        plan
    )
    fwd_buckets = [
        (bw, jnp.asarray(im, dtype=jnp.int32), jnp.asarray(vm, dtype=dt))
        for bw, im, vm in fwd_buckets_raw
    ]
    sym_idx_bwd_j = jnp.asarray(sym_idx_bwd, dtype=jnp.int32)

    small_copies = []
    large_blocks = []
    for bl in plan.blocks_d4:
        if bl.size <= 64:
            for (ls, le), (hs, he) in zip(bl.lo_slices, bl.hi_slices):
                small_copies.append((ls, le, hs, he, bl.W))
        else:
            large_blocks.append((bl, jnp.asarray(bl.W, dtype=dt)))

    n_lo_tot = plan.U_lo.shape[1]
    has_small = len(small_copies) > 0
    if has_small:
        n_sm = len(small_copies)
        max_r = max(e[4].shape[0] for e in small_copies)
        sm_W = np.zeros((n_sm, max_r, max_r), dtype=np.float64)
        sm_z_idx = np.zeros((n_sm, max_r), dtype=np.int32)
        sm_z_mask = np.zeros((n_sm, max_r), dtype=np.float64)
        for ci, (ls, le, hs, he, W_b) in enumerate(small_copies):
            r = W_b.shape[0]
            sm_W[ci, :r, :r] = W_b
            n_lo = le - ls
            if n_lo > 0:
                sm_z_idx[ci, :n_lo] = np.arange(ls, le, dtype=np.int32)
            if he > hs:
                sm_z_idx[ci, n_lo:r] = n_lo_tot + fwd_inv[hs:he]
            sm_z_mask[ci, :r] = 1.0
        sm_W_j = jnp.asarray(sm_W, dtype=dt)
        sm_z_idx_j = jnp.asarray(sm_z_idx, dtype=jnp.int32)
        sm_z_mask_j = jnp.asarray(sm_z_mask, dtype=dt)
    else:
        sm_W_j = sm_z_idx_j = sm_z_mask_j = None
        max_r = 0

    large_specs = []
    for bl, Wj in large_blocks:
        c_idxs = []
        for (ls, le), (hs, he) in zip(bl.lo_slices, bl.hi_slices):
            parts_i = []
            if le > ls:
                parts_i.append(np.arange(ls, le, dtype=np.int32))
            if he > hs:
                parts_i.append(n_lo_tot + fwd_inv[hs:he])
            c_idxs.append(jnp.asarray(np.concatenate(parts_i), dtype=jnp.int32))
        large_specs.append((bl, Wj, c_idxs))

    gt_lo_map = np.empty(n_lo_tot, dtype=np.int32)
    gt_hi_map = np.empty(len(plan.ord_ci), dtype=np.int32)
    gt_off = 0
    if has_small:
        for ci, (ls, le, hs, he, _) in enumerate(small_copies):
            n_lo = le - ls
            n_hi = he - hs
            base = gt_off + ci * max_r
            if n_lo > 0:
                gt_lo_map[ls:le] = np.arange(base, base + n_lo, dtype=np.int32)
            if n_hi > 0:
                gt_hi_map[hs:he] = np.arange(
                    base + n_lo, base + n_lo + n_hi, dtype=np.int32
                )
        gt_off += len(small_copies) * max_r
    for bl, _, _ in large_specs:
        for (ls, le), (hs, he) in zip(bl.lo_slices, bl.hi_slices):
            n_lo = le - ls
            n_hi = he - hs
            if n_lo > 0:
                gt_lo_map[ls:le] = np.arange(gt_off, gt_off + n_lo, dtype=np.int32)
            if n_hi > 0:
                gt_hi_map[hs:he] = np.arange(
                    gt_off + n_lo, gt_off + n_lo + n_hi, dtype=np.int32
                )
            gt_off += bl.size
    gt_lo_map_j = jnp.asarray(gt_lo_map, dtype=jnp.int32)
    bwd_buckets_direct = [
        (bw, jnp.asarray(gt_hi_map[im], dtype=jnp.int32), jnp.asarray(vm, dtype=dt))
        for bw, im, vm in bwd_buckets_raw
    ]

    def _fwd_Z_all_1d_gpu(y: jax.Array) -> jax.Array:
        y_pad = jnp.concatenate([jnp.ones((1,), dtype=dt), y])
        Z_lo = _dot_hi(U_lo_T_j, y_pad)
        y_ord = y[ord_ci_j] * y[ord_cj_j]
        z_parts = [Z_lo]
        for bw, idx_m, val_m in fwd_buckets:
            if bw == 1:
                z_parts.append(y_ord[idx_m[:, 0]] * val_m[:, 0])
            else:
                z_parts.append(jnp.sum(y_ord[idx_m] * val_m, axis=-1))
        return jnp.concatenate(z_parts)

    def _eval_y_1d_gpu(y_raw: jax.Array) -> jax.Array:
        y = (y_raw.astype(dt) - yc_j) if has_center else y_raw.astype(dt)
        Z_all = _fwd_Z_all_1d_gpu(y)
        E = jnp.asarray(0.0, dtype=dt)
        if has_small:
            z_s = Z_all[sm_z_idx_j] * sm_z_mask_j
            t_s = jnp.einsum("cij,cj->ci", sm_W_j, z_s, precision=jax.lax.Precision.HIGHEST)
            E = E + jnp.sum(z_s * t_s)
        for bl, Wj, c_idxs in large_specs:
            if bl.dim_irrep == 1:
                z = Z_all[c_idxs[0]]
                E = E + _dot_hi(z, _dot_hi(Wj, z))
            else:
                Z2 = jnp.stack([Z_all[ci] for ci in c_idxs], axis=1)
                E = E + jnp.sum(Z2 * _mm_hi(Wj, Z2))
        return c0_j + E

    def _eval_1d_ef_gpu(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
        diff, y_raw, dy_dr_over_r = _pair_geom_1d(
            x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
        )
        y = (y_raw - yc_j) if has_center else y_raw
        Z_all = _fwd_Z_all_1d_gpu(y)
        E = jnp.asarray(0.0, dtype=dt)
        gt_parts = []
        if has_small:
            z_s = Z_all[sm_z_idx_j] * sm_z_mask_j
            t_s = jnp.einsum("cij,cj->ci", sm_W_j, z_s, precision=jax.lax.Precision.HIGHEST)
            E = E + jnp.sum(z_s * t_s)
            gt_parts.append((two * t_s).reshape((-1,)))
        for bl, Wj, c_idxs in large_specs:
            if bl.dim_irrep == 1:
                z = Z_all[c_idxs[0]]
                t = _dot_hi(Wj, z)
                E = E + _dot_hi(z, t)
                gt_parts.append(two * t)
            else:
                Z2 = jnp.stack([Z_all[ci] for ci in c_idxs], axis=1)
                T2 = _mm_hi(Wj, Z2)
                E = E + jnp.sum(Z2 * T2)
                gt_parts.append((two * T2.T).reshape((-1,)))
        gt_all = jnp.concatenate(gt_parts)
        g_ypad = _dot_hi(U_lo_j, gt_all[gt_lo_map_j])
        b_parts = []
        for bw, idx_m, val_m in bwd_buckets_direct:
            if bw == 1:
                b_parts.append(gt_all[idx_m[:, 0]] * val_m[:, 0])
            else:
                b_parts.append(jnp.sum(gt_all[idx_m] * val_m, axis=-1))
        g_y_ord = jnp.concatenate(b_parts)
        g_y = g_ypad[1:] + jnp.sum(
            g_y_ord[sym_idx_bwd_j] * (sym_scale_j * y[None, :]), axis=-1
        )
        F = -_mm_hi(S_inc_j, diff * (g_y * dy_dr_over_r)[:, None])
        return c0_j + E, F

    eval_y_1d = _eval_y_1d_gpu if is_gpu else _eval_y_1d_cpu
    eval_1d_ef = _eval_1d_ef_gpu if is_gpu else _eval_1d_ef_cpu

    def eval_1d_e(x1: jax.Array) -> jax.Array:
        _, y_raw, _ = _pair_geom_1d(
            x1.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
        )
        return eval_y_1d(y_raw)

    def _fwd_Z_all_batch_soa(y_T: jax.Array) -> jax.Array:
        B = y_T.shape[1]
        y_pad_T = jnp.concatenate([jnp.ones((1, B), dtype=dt), y_T], axis=0)
        Z_lo_T = _mm_hi(U_lo_T_j, y_pad_T)
        y_ord_T = y_T[ord_ci_j] * y_T[ord_cj_j]
        z_parts = [Z_lo_T]
        for bw, idx_m, val_m in fwd_buckets:
            if bw == 1:
                z_parts.append(y_ord_T[idx_m[:, 0]] * val_m[:, 0:1])
            else:
                z_parts.append(jnp.sum(y_ord_T[idx_m] * val_m[:, :, None], axis=1))
        return jnp.concatenate(z_parts, axis=0)

    def eval_batch_e(xb: jax.Array) -> jax.Array:
        B = xb.shape[0]
        _, y_raw_T, _ = _pair_geom_batch_soa(
            xb.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
        )
        y_T = (y_raw_T - yc_j[:, None]) if has_center else y_raw_T
        Z_all_T = _fwd_Z_all_batch_soa(y_T)
        E = jnp.zeros((B,), dtype=dt)
        if has_small:
            z_s = Z_all_T[sm_z_idx_j] * sm_z_mask_j[:, :, None]
            t_s = _mm_hi(sm_W_j, z_s)
            E = E + jnp.sum(z_s * t_s, axis=(0, 1))
        for bl, Wj, c_idxs in large_specs:
            if bl.dim_irrep == 1:
                z = Z_all_T[c_idxs[0]]
                t = _mm_hi(Wj, z)
                E = E + jnp.sum(z * t, axis=0)
            else:
                z_cat = jnp.concatenate([Z_all_T[ci] for ci in c_idxs], axis=1)
                t_cat = _mm_hi(Wj, z_cat)
                E = E + jnp.sum(
                    (z_cat * t_cat).reshape((bl.size, bl.dim_irrep, B)), axis=(0, 1)
                )
        return c0_j + E

    def eval_batch_ef(xb: jax.Array) -> Tuple[jax.Array, jax.Array]:
        B = xb.shape[0]
        diff_T, y_raw_T, dy_dr_over_r_T = _pair_geom_batch_soa(
            xb.astype(dt), idx_i_j, idx_j_j, kernel, inv_neg_a, alpha_t
        )
        y_T = (y_raw_T - yc_j[:, None]) if has_center else y_raw_T
        Z_all_T = _fwd_Z_all_batch_soa(y_T)
        E = jnp.zeros((B,), dtype=dt)
        gt_parts = []
        if has_small:
            z_s = Z_all_T[sm_z_idx_j] * sm_z_mask_j[:, :, None]
            t_s = _mm_hi(sm_W_j, z_s)
            E = E + jnp.sum(z_s * t_s, axis=(0, 1))
            gt_parts.append((two * t_s).reshape((-1, B)))
        for bl, Wj, c_idxs in large_specs:
            if bl.dim_irrep == 1:
                z = Z_all_T[c_idxs[0]]
                t = _mm_hi(Wj, z)
                E = E + jnp.sum(z * t, axis=0)
                gt_parts.append(two * t)
            else:
                z_cat = jnp.concatenate([Z_all_T[ci] for ci in c_idxs], axis=1)
                t_cat = _mm_hi(Wj, z_cat)
                E = E + jnp.sum(
                    (z_cat * t_cat).reshape((bl.size, bl.dim_irrep, B)), axis=(0, 1)
                )
                gt_c = (two * t_cat).reshape((bl.size, bl.dim_irrep, B))
                gt_parts.append(
                    jnp.swapaxes(gt_c, 0, 1).reshape((bl.dim_irrep * bl.size, B))
                )
        gt_all_T = jnp.concatenate(gt_parts, axis=0)
        g_ypad_T = _mm_hi(U_lo_j, gt_all_T[gt_lo_map_j])
        b_parts = []
        for bw, idx_m, val_m in bwd_buckets_direct:
            if bw == 1:
                b_parts.append(gt_all_T[idx_m[:, 0]] * val_m[:, 0:1])
            else:
                b_parts.append(jnp.sum(gt_all_T[idx_m] * val_m[:, :, None], axis=1))
        g_y_ord_T = jnp.concatenate(b_parts, axis=0)
        g_y_T = g_ypad_T[1:] + jnp.sum(
            g_y_ord_T[sym_idx_bwd_j] * (sym_scale_j[:, :, None] * y_T[None, :, :]),
            axis=1,
        )
        g_diff_T = diff_T * (g_y_T * dy_dr_over_r_T)[:, None, :]
        F_T = -_mm_hi(S_inc_j, g_diff_T.reshape((D, 3 * B))).reshape((N, 3, B))
        return c0_j + E, jnp.transpose(F_T, (2, 0, 1))

    return {
        "eval_y_1d": eval_y_1d,
        "eval_1d_e": eval_1d_e,
        "eval_1d_ef": eval_1d_ef,
        "eval_batch_e": eval_batch_e,
        "eval_batch_ef": eval_batch_ef,
    }
