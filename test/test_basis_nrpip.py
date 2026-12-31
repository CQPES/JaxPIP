"""Tests for the Non-Redundant single-orbit PIP generator (`jaxpip.basis.nrpip`).

Verifies:
  1. Zero-`jax` import isolation for `jaxpip.basis.nrpip`.
  2. Exact conjugacy-class Molien-Hilbert series (`molien_hilbert_series`) vs
     full MSA orbit counts and Lu & Li (2016) Eq. (3).
  3. Exact literature primary + independent secondary single-orbit invariants:
       - A3 (Jiang & Guo, JCP 139, 054112 (2013), Eqs. 5a-5c: 3 terms)
       - A2BC / F+H2O (Li, Jiang & Guo, JCP 139, 204103 (2013), Eqs. 6a-6g: 7 terms)
       - A2B2 / HOOH (Li, Jiang & Guo (2013): 7 terms)
       - A3B / H+H2S (Lu & Li, JCP 145, 014303 (2016), PES-III: 9 terms)
  4. First-principles polynomial-ring completeness & strict non-redundancy:
     weighted-degree monomial combinations of `nrpip` reconstruct EVERY full
     MSA PIP up to `d_max` to machine precision (~1e-12), while dropping ANY
     single NR-PIP generator breaks reconstruction.
  5. Pure connected single-orbit invariants, row uniqueness, global FP64
     permutation symmetry, `prefer="elementary" | "power_sum"`, `k_max` ideal
     filtering, Bareiss vs prime-field exactness, fast-path vs full-symbolic
     equivalence, 3,000-atom zero-materialization scaling, and end-to-end
     `PolynomialDescriptor.from_nrpip` / `PolynomialNeuralNetwork` forces & leaks.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import List, Tuple

import jax
from jax import numpy as jnp
import numpy as np
import pytest

from jaxpip.basis import (
    NRPIPPlan,
    build_nrpip,
    build_nrpip_reps,
    load_basis,
    load_reps_npz,
    molien_hilbert_series,
    plan_global_sc_pip,
    plan_nrpip,
    save_reps_npz,
)
from jaxpip.basis.msa import generate as msa_generate
from jaxpip.basis.nrpip import (
    _MOD_P1,
    _non_pivots_exact_bareiss,
    _non_pivots_mod_p,
    _select_non_pivots_exact,
    _solve_nrpip_symbolic,
    load_basis_npz,
    save_basis_json,
    save_basis_npz,
    to_invariant_basis,
)
from jaxpip.basis.scpip.filters import passes_rule
from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.model import PolynomialNeuralNetwork


def _eval_flat_np(B: np.ndarray, s: np.ndarray, n_p: int, xyz: np.ndarray, alpha: float = 1.2) -> np.ndarray:
    n_atoms = xyz.shape[0]
    iu, ju = np.triu_indices(n_atoms, k=1)
    r = np.linalg.norm(xyz[iu] - xyz[ju], axis=-1)
    mu = np.exp((B.astype(np.float64) @ r) * (-1.0 / alpha))
    out = np.zeros(n_p, dtype=np.float64)
    np.add.at(out, s, mu)
    return out


def _eval_nested_np(inv_basis, xyz: np.ndarray, alpha: float = 1.2) -> np.ndarray:
    rows = [m for orb in inv_basis for m in orb]
    segs = [i for i, orb in enumerate(inv_basis) for _ in orb]
    return _eval_flat_np(
        np.asarray(rows, dtype=np.uint8),
        np.asarray(segs, dtype=np.int32),
        len(inv_basis),
        xyz,
        alpha=alpha,
    )


def _weighted_monomial_exponents(gen_degrees: List[int], d_max: int) -> List[Tuple[int, ...]]:
    """All exponent tuples `(a_1, ..., a_m)` with `sum_i a_i * gen_degrees[i] <= d_max`."""
    m = len(gen_degrees)
    out: List[Tuple[int, ...]] = []

    def walk(idx: int, rem_deg: int, prefix: Tuple[int, ...]) -> None:
        if idx == m:
            out.append(prefix)
            return
        deg_i = gen_degrees[idx]
        max_a = rem_deg // deg_i
        for a in range(max_a + 1):
            walk(idx + 1, rem_deg - a * deg_i, prefix + (a,))

    walk(0, d_max, ())
    return out


def test_nrpip_imports_without_jax():
    """Importing and running jaxpip.basis.nrpip must never import jax."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    code = (
        "import sys; "
        "import jaxpip.basis.nrpip as nr; "
        "assert 'jax' not in sys.modules, 'jax imported by jaxpip.basis.nrpip!'; "
        "plan = nr.plan_nrpip('H H H S'); "
        "assert (plan.N_p, plan.N_mu, plan.eff_d_max) == (10, 27, 3); "
        "reps = nr.build_nrpip_reps((64, 130), d_max=4, k_max=4); "
        "assert reps.N == 194 and 'jax' not in sys.modules"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_molien_hilbert_series_oracles():
    """Verify exact conjugacy-class Molien series against Eq. (3) of Lu & Li (2016) and full counts."""
    # Lu & Li (2016) Eq. (3) for A3B (H3S):
    # Phi(t) = (1 + t^2 + 2 t^3 + t^4 + t^6) / ((1 - t)^2 (1 - t^2)^2 (1 - t^3)^2)
    h_a3b = molien_hilbert_series((3, 1), 6)
    assert h_a3b == (1, 2, 6, 14, 28, 52, 93)
    assert sum(h_a3b[:4]) == 23  # PES-II (d <= 3)
    assert sum(h_a3b[:5]) == 51  # PES-I  (d <= 4)

    for counts, d_max in [((2, 1, 1), 4), ((4, 1), 5), ((5, 2, 1), 5), ((10, 8), 5)]:
        hs = molien_hilbert_series(counts, d_max)
        p_full = plan_global_sc_pip(counts, d_max=d_max, rule="full")
        assert sum(hs) == p_full.N_p

    # Stabilization at large N: (2000, 1000) d<=4 matches (8, 8) d<=4 identically
    assert molien_hilbert_series((2000, 1000), 4) == molien_hilbert_series((8, 8), 4)


def test_literature_primary_and_secondary_oracles():
    """Exact reproduction of Jiang & Guo (2013), Li, Jiang & Guo (2013), and Lu & Li (2016)."""
    # 1. A3 (Jiang & Guo 2013 Eqs. 5a-5c): 3 primary invariants, N_mu = 1 + 3 + 3 + 1 = 8
    b_a3 = build_nrpip((3,))
    assert (b_a3.N_p, b_a3.N_mu) == (4, 8)
    assert b_a3.poly_degree.tolist() == [0, 1, 2, 3]

    # 2. A2BC / FH2O (Li, Jiang & Guo 2013 Eqs. 6a-6g): 6 primary + 1 secondary = 7 terms
    p_fh2o = plan_nrpip((2, 1, 1))
    assert isinstance(p_fh2o, NRPIPPlan)
    assert p_fh2o.is_ring_complete
    assert (p_fh2o.N_p, p_fh2o.N_mu, p_fh2o.eff_d_max) == (8, 11, 2)
    assert p_fh2o.per_degree_nr == {1: 4, 2: 3}

    # Pairs of (A1, A2, B, C): 0=(0,1)=AA, 1=(0,2)=A1B, 2=(0,3)=A1C, 3=(1,2)=A2B, 4=(1,3)=A2C, 5=(2,3)=BC
    # Secondary G7 = p_{A1B} p_{A1C} + p_{A2B} p_{A2C} must be present; disconnected swap absent!
    inv_fh2o = to_invariant_basis(build_nrpip((2, 1, 1)))
    orbits_fh2o = {frozenset(tuple(r) for r in orb) for orb in inv_fh2o}
    g7_secondary = frozenset({(0, 1, 1, 0, 0, 0), (0, 0, 0, 1, 1, 0)})
    disconnected_swap = frozenset({(0, 1, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0)})
    assert g7_secondary in orbits_fh2o
    assert disconnected_swap not in orbits_fh2o

    # 3. A2B2 / HOOH (Li, Jiang & Guo 2013): 7 non-redundant terms (3 + 3 + 1)
    p_hooh = plan_nrpip((2, 2))
    assert p_hooh.is_ring_complete and p_hooh.N_p == 8
    assert p_hooh.per_degree_nr == {1: 3, 2: 3, 3: 1}

    # 4. A3B / H+H2S (Lu & Li 2016 PES-III): 6 primary + 3 independent secondary = 9 terms
    # Passing d_max=None, d_max=3, d_max=4, or d_max=6 must all yield the exact same 9 terms!
    ref_h3s = build_nrpip("H H H S")
    assert (ref_h3s.N_p, ref_h3s.N_mu) == (10, 27)
    assert ref_h3s.species == ("H", "S")
    # All 9 non-constant generators in elementary mode are square-free (max exponent == 1)
    assert int(ref_h3s.B[1:].max()) == 1
    for dm in (3, 4, 6):
        b_dm = build_nrpip((3, 1), d_max=dm)
        assert np.array_equal(b_dm.B, ref_h3s.B)
        assert np.array_equal(b_dm.s, ref_h3s.s)

    # 5. 5-atom auto-complete groups: CH4 (4, 1) -> 31 NR (N_p=32, N_mu=316); A3B2 (3, 2) -> 26 NR (N_p=27)
    p_ch4 = plan_nrpip((4, 1))
    assert p_ch4.is_ring_complete and (p_ch4.N_p, p_ch4.N_mu, p_ch4.eff_d_max) == (32, 316, 5)
    assert p_ch4.per_degree_nr == {1: 2, 2: 4, 3: 8, 4: 10, 5: 7, 6: 0}

    p_a3b2 = plan_nrpip((3, 2))
    assert p_a3b2.is_ring_complete and (p_a3b2.N_p, p_a3b2. eff_d_max) == (27, 6)
    assert p_a3b2.per_degree_nr == {1: 3, 2: 5, 3: 8, 4: 7, 5: 2, 6: 1}

    # 6. All-distinct atoms G = {e}: degree 1 is complete for any N
    p_distinct = plan_nrpip((1, 1, 1, 1))
    assert p_distinct.is_ring_complete and (p_distinct.N_p, p_distinct.N_mu) == (7, 7)


@pytest.mark.parametrize(
    "counts,d_max",
    [
        ((2, 1), 4),
        ((2, 1, 1), 4),
        ((2, 2), 4),
        ((3, 1), 4),
        ((4, 1), 3),
    ],
)
@pytest.mark.parametrize("prefer", ["elementary", "power_sum"])
def test_algebraic_completeness_and_strict_minimality(counts, d_max, prefer):
    """Verify from first principles that NR-PIPs generate the full MSA ring up to d_max,
    and that dropping ANY single NR-PIP breaks generation of its degree subspace."""
    nr_basis = build_nrpip(counts, d_max=d_max, prefer=prefer)
    msa_basis = msa_generate(counts, d_max)

    rng = np.random.default_rng(2026)
    n_samples = 360
    n_atoms = sum(counts)
    xyz_batch = rng.uniform(-1.5, 1.5, size=(n_samples, n_atoms, 3))

    G_nr = np.stack(
        [_eval_flat_np(nr_basis.B, nr_basis.s, nr_basis.N_p, x) for x in xyz_batch],
        axis=0,
    )
    P_msa = np.stack([_eval_nested_np(msa_basis, x) for x in xyz_batch], axis=0)

    gen_vals = G_nr[:, 1:]
    gen_degs = [int(d) for d in nr_basis.poly_degree[1:]]
    exp_tuples = _weighted_monomial_exponents(gen_degs, d_max)

    # Design matrix of all weighted-degree <= d_max polynomial combinations of NR-PIPs
    Phi = np.ones((n_samples, len(exp_tuples)), dtype=np.float64)
    for col_j, exps in enumerate(exp_tuples):
        prod = np.ones(n_samples, dtype=np.float64)
        for g_idx, power in enumerate(exps):
            if power == 1:
                prod = prod * gen_vals[:, g_idx]
            elif power > 1:
                prod = prod * (gen_vals[:, g_idx] ** power)
        Phi[:, col_j] = prod

    # 1. Completeness: EVERY full MSA PIP up to d_max lies in span(Phi) to machine precision
    coeffs, _, _, _ = np.linalg.lstsq(Phi, P_msa, rcond=None)
    max_recon_err = float(np.max(np.abs(Phi @ coeffs - P_msa)))
    assert max_recon_err < 1e-10, f"Completeness failed ({counts}, {prefer}): err={max_recon_err}"

    # 2. Strict minimality (non-redundancy): dropping ANY generator leaves an unspanned MSA orbit
    for drop_idx in range(len(gen_degs)):
        keep_cols = [j for j, exps in enumerate(exp_tuples) if exps[drop_idx] == 0]
        Phi_dropped = Phi[:, keep_cols]
        c_drop, _, _, _ = np.linalg.lstsq(Phi_dropped, P_msa, rcond=None)
        drop_err = float(np.max(np.abs(Phi_dropped @ c_drop - P_msa)))
        assert drop_err > 1e-4, (
            f"Generator {drop_idx + 1} (deg={gen_degs[drop_idx]}) was redundant "
            f"on {counts} ({prefer}): drop_err={drop_err}"
        )


def test_single_connected_orbits_symmetry_and_reps_parity(tmp_path):
    """Every NR-PIP row is unique, connected, G-symmetric, and bit-identical between flat and reps."""
    for spec, dm, km, pref in [
        ((3, 1), None, None, "elementary"),
        ((3, 1), 4, None, "power_sum"),
        ((5, 2, 1), 4, None, "elementary"),
        ((5, 2, 1), 4, 3, "elementary"),
    ]:
        flat = build_nrpip(spec, d_max=dm, k_max=km, prefer=pref)
        reps = build_nrpip_reps(spec, d_max=dm, k_max=km, prefer=pref)
        plan = plan_nrpip(spec, d_max=dm, k_max=km, prefer=pref)

        assert (flat.N_p, flat.N_mu) == (reps.N_p, reps.N_mu) == (plan.N_p, plan.N_mu)
        assert np.array_equal(flat.poly_degree, reps.poly_degree)
        assert np.array_equal(flat.poly_body_order, reps.poly_body_order)
        assert np.array_equal(flat.poly_n_monomials.astype(np.int64), reps.orbit_lens)
        assert np.all(reps.coeff_of_orbit == 1.0)
        assert np.unique(flat.B, axis=0).shape[0] == flat.N_mu

        # Constant orbit first, monotone degree, body order within k_max
        assert int(flat.s[0]) == 0 and not flat.B[0].any()
        assert np.all(np.diff(flat.poly_degree.astype(np.int64)) >= 0)
        if km is not None and flat.N_p > 1:
            assert int(flat.poly_body_order[1:].max()) <= km

        # Every non-constant representative is strictly connected on its active atoms
        starts = np.zeros(flat.N_p + 1, dtype=np.int64)
        np.cumsum(flat.poly_n_monomials, out=starts[1:])
        iu, ju = np.triu_indices(flat.N, k=1)
        for pid in range(1, flat.N_p):
            row0 = flat.B[int(starts[pid])]
            a, b = int(reps.rep_offsets[pid]), int(reps.rep_offsets[pid + 1])
            dense = np.zeros(flat.N_d, dtype=np.uint8)
            dense[reps.rep_edges[a:b]] = reps.rep_exps[a:b]
            assert np.array_equal(dense, row0)

            nz_pairs = np.flatnonzero(row0)
            active_atoms = sorted(set(iu[nz_pairs].tolist()) | set(ju[nz_pairs].tolist()))
            k_act = len(active_atoms)
            assert k_act == int(flat.poly_body_order[pid])
            atom_map = {g_a: loc_a for loc_a, g_a in enumerate(active_atoms)}
            loc_pidx = {
                (u, v): idx
                for idx, (u, v) in enumerate(
                    [(u, v) for u in range(k_act) for v in range(u + 1, k_act)]
                )
            }
            loc_e = [0] * (k_act * (k_act - 1) // 2)
            for g_e in nz_pairs:
                u, v = atom_map[int(iu[g_e])], atom_map[int(ju[g_e])]
                if u > v:
                    u, v = v, u
                loc_e[loc_pidx[(u, v)]] = int(row0[g_e])
            assert passes_rule(loc_e, k_act, "connected")

        # Global FP64 permutation invariance
        rng = np.random.default_rng(42)
        xyz = rng.normal(size=(flat.N, 3))
        p0 = _eval_flat_np(flat.B, flat.s, flat.N_p, xyz)
        for _ in range(25):
            perm_parts = []
            off = 0
            for cnt in flat.stoichiometry:
                perm_parts.append(off + rng.permutation(cnt))
                off += cnt
            perm = np.concatenate(perm_parts)
            p_perm = _eval_flat_np(flat.B, flat.s, flat.N_p, xyz[perm])
            np.testing.assert_allclose(p_perm, p0, rtol=1e-12, atol=1e-12)

    # Roundtrip flat .npz, .json.gz, and scpip_reps_v1 .npz
    b_h3s = build_nrpip((3, 1))
    r_h3s = build_nrpip_reps((3, 1))
    p_npz = save_basis_npz(str(tmp_path / "nr.npz"), b_h3s)
    p_json = save_basis_json(str(tmp_path / "nr.json.gz"), b_h3s, gz=True)
    p_rep = save_reps_npz(str(tmp_path / "nr_reps.npz"), r_h3s)
    assert np.array_equal(load_basis_npz(p_npz).B, b_h3s.B)
    assert load_basis(p_json) == to_invariant_basis(b_h3s)
    assert np.array_equal(load_reps_npz(p_rep).rep_edges, r_h3s.rep_edges)


def test_fast_path_parity_syzygy_detection_and_3000_atom_scaling(tmp_path):
    """Fast path (min(counts) >= 2*d) matches full symbolic elimination bit-for-bit,
    Naphthalene d=5 detects 3 finite-H syzygies, and 3,000-atom zero-mat runs in < 1s."""
    fast_recs, _, _, fast_nr = _solve_nrpip_symbolic(
        (8, 8), 4, None, "elementary", _force_full_symbolic=False
    )
    full_recs, _, _, full_nr = _solve_nrpip_symbolic(
        (8, 8), 4, None, "elementary", _force_full_symbolic=True
    )
    assert fast_nr == full_nr == {1: 3, 2: 9, 3: 33, 4: 133}
    assert [
        (r.degree, r.k, r.stoich, r.canon, r.global_len) for r in fast_recs
    ] == [
        (r.degree, r.k, r.stoich, r.canon, r.global_len) for r in full_recs
    ]

    # Naphthalene (10, 8) at d=5: M_H = 8 < 2*5 = 10 eliminates 3 connected d=5 orbits (788 -> 785)
    p_naph5 = plan_nrpip((10, 8), d_max=5)
    assert p_naph5.N_p == 785
    assert p_naph5.per_degree_nr == {1: 3, 2: 9, 3: 33, 4: 133, 5: 606}

    # 3,000-atom zero-materialization scaling
    t0 = time.perf_counter()
    reps_3k = build_nrpip_reps((2000, 1000), d_max=5, k_max=4)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert reps_3k.N == 3000 and reps_3k.N_p == 291
    out_3k = save_reps_npz(str(tmp_path / "nr_3k.npz"), reps_3k)
    assert os.path.getsize(out_3k) < 32_000


def test_bareiss_fallback_when_prime_divides_pivot():
    """Verify fraction-free Bareiss fallback when a matrix determinant is divisible by _MOD_P1."""
    # Column 0 has entry _MOD_P1 (0 mod P1, nonzero over Q and mod P2!), column 1 is linearly dependent
    rows = [
        {0: _MOD_P1, 1: 2 * _MOD_P1},
        {1: 0, 2: 5},
    ]
    elim_order = [0, 1, 2]
    assert _non_pivots_mod_p(rows, 3, elim_order, _MOD_P1) == [0, 1]  # rank drops mod P1!
    assert _non_pivots_exact_bareiss(rows, 3, elim_order) == [1]      # true Q non-pivot is col 1
    assert _select_non_pivots_exact(rows, 3, elim_order) == [1]       # dual-prime triggers Bareiss!


def test_validation_guards():
    with pytest.raises(ValueError, match="non-contiguous"):
        plan_nrpip("H S H H", d_max=3)
    with pytest.raises(ValueError, match="d_max is required"):
        plan_nrpip((5, 2, 1))
    with pytest.raises(ValueError, match="d_max is required"):
        plan_nrpip((5,))
    with pytest.raises(ValueError, match="prefer"):
        plan_nrpip((3, 1), d_max=3, prefer="invalid")
    with pytest.raises(ValueError, match="k_max"):
        plan_nrpip((3, 1), d_max=3, k_max=0)
    with pytest.raises(ValueError, match="255"):
        plan_nrpip((3, 1), d_max=256)
    with pytest.raises(ValueError, match="max_rows"):
        build_nrpip((5, 2, 1), d_max=4, max_rows=10)

    assert plan_nrpip((3, 1), d_max=0).N_p == 1
    assert build_nrpip((3, 1), d_max=3, k_max=1).N_p == 1


def test_from_nrpip_descriptor_nn_forces_and_zero_leaks():
    """End-to-end PolynomialDescriptor.from_nrpip + PolynomialNeuralNetwork AD forces & leak check."""
    flat = build_nrpip("H H H S")
    desc_flat = PolynomialDescriptor.from_flat(flat.B, flat.s, alpha=1.1, dtype=jnp.float64)
    desc_nr = PolynomialDescriptor.from_nrpip("H H H S", alpha=1.1, dtype=jnp.float64)

    assert desc_nr.feature_dim == 10
    with pytest.raises(RuntimeError, match="zero-materialization"):
        _ = desc_nr.basis_matrix

    rng = np.random.default_rng(7)
    xyz = jnp.asarray(rng.uniform(0.6, 2.2, size=(4, 3)), dtype=jnp.float64)

    with jax.checking_leaks():
        p_nr = jax.jit(desc_nr)(xyz)
        p_fl = jax.jit(desc_flat)(xyz)
    np.testing.assert_allclose(np.asarray(p_nr), np.asarray(p_fl), rtol=1e-13, atol=1e-13)

    # PIP-NN built on NR-PIP descriptor: drop p[0] -> 9 inputs, exact AD forces & zero net drift
    net = PolynomialNeuralNetwork(
        descriptor=desc_nr,
        hidden_layers=[8, 8],
        key=jax.random.PRNGKey(0),
        activation="tanh",
    )
    xyz_train = jnp.asarray(rng.uniform(0.6, 2.2, size=(16, 4, 3)), dtype=jnp.float64)
    net = net.update_scaler(jax.vmap(desc_nr)(xyz_train), jnp.linspace(-1.0, 1.0, 16))

    with jax.checking_leaks():
        energy, forces = jax.jit(lambda x: net.get_energy_and_forces(x))(xyz)

    xyz_np = np.asarray(xyz)
    h = 1e-6
    fd = np.zeros((4, 3), dtype=np.float64)
    eval_e = jax.jit(lambda x: net.get_energy(x))
    for a in range(4):
        for c in range(3):
            xp, xm = xyz_np.copy(), xyz_np.copy()
            xp[a, c] += h
            xm[a, c] -= h
            fd[a, c] = (float(eval_e(jnp.asarray(xm))) - float(eval_e(jnp.asarray(xp)))) / (2.0 * h)

    np.testing.assert_allclose(np.asarray(forces), fd, rtol=1e-6, atol=1e-6)
    assert abs(float(np.asarray(forces).sum())) < 1e-12
