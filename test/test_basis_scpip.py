"""Tests for the native pure-Python/NumPy SC-PIP generator (`jaxpip.basis.scpip`)."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from jaxpip.basis import (
    BuildPlan,
    GlobalSCPIPBasis,
    OrbitRepBasis,
    build_global_sc_pip,
    build_orbit_reps,
    load_basis,
    load_reps_npz,
    plan_global_sc_pip,
    save_reps_npz,
)
from jaxpip.basis.msa import generate as msa_generate
from jaxpip.basis.scpip import (
    CenteredOrbitRepBasis,
    build_centered_orbit_reps,
    build_centered_sc_pip,
    load_basis_npz,
    load_centered_reps_npz,
    plan_centered_sc_pip,
    save_basis_json,
    save_basis_npz,
    save_centered_reps_npz,
    to_invariant_basis,
)


def _eval_flat_np(basis: GlobalSCPIPBasis, xyz: np.ndarray, alpha: float = 1.5) -> np.ndarray:
    iu, ju = np.triu_indices(basis.N, k=1)
    r = np.linalg.norm(xyz[iu] - xyz[ju], axis=-1)
    mu = np.exp((basis.B.astype(np.float64) @ r) * (-1.0 / alpha))
    out = np.zeros(basis.N_p, dtype=np.float64)
    np.add.at(out, basis.s, mu)
    return out


def _canon_orbits(basis_set) -> list[list[tuple[int, ...]]]:
    return sorted(sorted(tuple(int(x) for x in m) for m in orb) for orb in basis_set)


def test_jaxpip_basis_scpip_imports_without_jax():
    """Importing jaxpip.basis and jaxpip.basis.scpip must never import jax."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    code = (
        "import sys; "
        "import jaxpip.basis, jaxpip.basis.scpip, jaxpip.basis.nrpip, jaxpip.basis.msa; "
        "assert 'jax' not in sys.modules, 'jax was imported by jaxpip.basis!'; "
        "p = jaxpip.basis.plan_global_sc_pip((2, 1, 1), d_max=4, rule='hub_sc'); "
        "assert (p.N_p, p.N_mu) == (82, 141); "
        "nr = jaxpip.basis.plan_nrpip((3, 1)); "
        "assert (nr.N_p, nr.N_mu) == (10, 27)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_exact_count_oracles():
    """Verify exact (N_p, N_mu) ground-truth oracles (including constant orbit 0)."""
    # Oracle 1: F + H2O (A2BC, d <= 4)
    assert (
        plan_global_sc_pip((2, 1, 1), d_max=4, rule="full").N_p,
        plan_global_sc_pip((2, 1, 1), d_max=4, rule="full").N_mu,
    ) == (120, 210)
    assert (
        plan_global_sc_pip((2, 1, 1), d_max=4, rule="connected").N_p,
        plan_global_sc_pip((2, 1, 1), d_max=4, rule="connected").N_mu,
    ) == (108, 192)
    assert (
        plan_global_sc_pip((2, 1, 1), d_max=4, rule="hub_sc").N_p,
        plan_global_sc_pip((2, 1, 1), d_max=4, rule="hub_sc").N_mu,
    ) == (82, 141)
    assert (
        plan_global_sc_pip((2, 1, 1), d_max=4, k_max=3, rule="hub_sc").N_p,
        plan_global_sc_pip((2, 1, 1), d_max=4, k_max=3, rule="hub_sc").N_mu,
    ) == (65, 113)

    # Oracle 2: Naphthalene (A10B8, d <= 5) in < 1.0 s
    t0 = time.perf_counter()
    p_hub = plan_global_sc_pip((10, 8), d_max=5, rule="hub_sc")
    elapsed = time.perf_counter() - t0
    assert isinstance(p_hub, BuildPlan)
    assert p_hub.N_p == 243 and elapsed < 1.0
    assert plan_global_sc_pip((10, 8), d_max=5, k_max=4, rule="hub_sc").N_p == 187
    assert plan_global_sc_pip((10, 8), d_max=5, rule="connected").N_p == 788

    # Oracle 3: OH + CH3OH (A5B2C, d <= 5 full)
    p_full = plan_global_sc_pip((5, 2, 1), d_max=5, rule="full")
    assert (p_full.N_p, p_full.N_mu) == (3060, 237336)

    # Oracle 4: Uncolored single-element A_6 topology counts (cumulative = sum + 1)
    assert plan_global_sc_pip((6,), d_max=5, rule="connected").N_p == 1 + 1 + 2 + 5 + 12 + 33
    assert plan_global_sc_pip((6,), d_max=5, rule="hub_sc").N_p == 1 + 1 + 2 + 4 + 7 + 14
    assert plan_global_sc_pip((6,), d_max=5, k_max=4, rule="hub_sc").N_p == 1 + 1 + 2 + 4 + 6 + 11


@pytest.mark.parametrize(
    "counts,d_max",
    [((2, 1, 1), 4), ((3, 1), 4), ((2, 2), 4)],
)
def test_full_mode_matches_msa_exactly(counts, d_max):
    basis = build_global_sc_pip(counts, d_max=d_max, rule="full")
    scpip_orbits = to_invariant_basis(basis)
    msa_orbits = msa_generate(list(counts), d_max)
    assert _canon_orbits(scpip_orbits) == _canon_orbits(msa_orbits)


def test_global_symmetry_uniqueness_determinism_and_io(tmp_path):
    b1 = build_global_sc_pip(["H", "H", "H", "H", "H", "C", "C", "O"], d_max=4, rule="connected")
    b2 = build_global_sc_pip((5, 2, 1), d_max=4, rule="connected")
    assert isinstance(b1, GlobalSCPIPBasis)
    assert np.array_equal(b1.B, b2.B) and np.array_equal(b1.s, b2.s)

    # Constant orbit 0 first; every row unique; degrees in bounds
    assert int(b1.s[0]) == 0 and int(b1.B[0].sum()) == 0
    assert int(b1.poly_degree[0]) == 0 and int(b1.poly_n_monomials[0]) == 1
    assert np.unique(b1.B, axis=0).shape[0] == b1.B.shape[0]
    row_degs = b1.B[1:].sum(axis=1)
    assert int(row_degs.min()) >= 1 and int(row_degs.max()) <= 4

    # Global FP64 permutation invariance under 20 random G-permutations
    rng = np.random.default_rng(123)
    xyz = rng.uniform(0.5, 2.5, size=(8, 3))
    p0 = _eval_flat_np(b1, xyz)
    for _ in range(20):
        perm = np.concatenate([rng.permutation(5), 5 + rng.permutation(2), np.array([7])])
        np.testing.assert_allclose(_eval_flat_np(b1, xyz[perm]), p0, rtol=1e-12, atol=1e-12)

    # Flat .npz and streaming .json.gz round-trips
    npz_path = save_basis_npz(str(tmp_path / "flat.npz"), b1)
    b_loaded = load_basis_npz(npz_path)
    assert np.array_equal(b_loaded.B, b1.B) and np.array_equal(b_loaded.s, b1.s)
    json_path = save_basis_json(str(tmp_path / "basis.json.gz"), b1, gz=True)
    assert load_basis(json_path) == to_invariant_basis(b1)

    # Validation guards
    with pytest.raises(ValueError):
        build_global_sc_pip(["H", "O", "H"], d_max=3, rule="hub_sc")
    with pytest.raises(ValueError):
        build_global_sc_pip((2, 1), d_max=256, rule="hub_sc")
    with pytest.raises(ValueError):
        build_global_sc_pip((5, 2, 1), d_max=4, rule="connected", max_rows=10)


def test_orbit_reps_and_centered_reps_scaling_and_roundtrip(tmp_path):
    # Global zero-mat OrbitRepBasis (3,000 atoms in < 1s)
    t0 = time.perf_counter()
    reps3k = build_orbit_reps((2000, 1000), d_max=5, k_max=4, rule="hub_sc")
    assert time.perf_counter() - t0 < 1.0
    assert isinstance(reps3k, OrbitRepBasis)
    assert reps3k.N == 3000 and reps3k.N_p == 187
    p_rep = save_reps_npz(str(tmp_path / "reps3k.npz"), reps3k)
    assert os.path.getsize(p_rep) < 32_000
    r_loaded = load_reps_npz(p_rep)
    assert r_loaded.N_mu == reps3k.N_mu
    assert np.array_equal(r_loaded.rep_edges, reps3k.rep_edges)

    # Cross-molecule canon_keys match across saturated CH stoichiometries
    benz = build_orbit_reps((6, 6), d_max=5, k_max=4, rule="connected")
    alk = build_orbit_reps((14, 30), d_max=5, k_max=4, rule="connected")
    assert benz.N_p == alk.N_p == 291 and benz.canon_keys == alk.canon_keys

    # Centered engine: expanded vs zero-mat parity + 4-element high-capacity cluster
    c_exp = build_centered_sc_pip((1, 3, 2), d_max=4, k_max=4, rule="connected")
    c_rep = build_centered_orbit_reps((1, 3, 2), d_max=4, k_max=4, rule="connected")
    assert isinstance(c_rep, CenteredOrbitRepBasis)
    assert c_rep.N_p == c_exp.N_p and c_rep.N_mu == c_exp.N_mu
    assert np.array_equal(c_rep.orbit_sizes, c_exp.orbit_sizes.astype(np.int64))
    cp = save_centered_reps_npz(str(tmp_path / "centered.npz"), c_rep)
    c_loaded = load_centered_reps_npz(cp)
    assert c_loaded.N_p == c_rep.N_p and np.array_equal(c_loaded.rep_edges, c_rep.rep_edges)

    plan_big = plan_centered_sc_pip((1, 30, 18, 30, 27), d_max=5, k_max=4, rule="connected")
    assert plan_big.N_p == 3060 and plan_big.N_mu == 45_396_785
    rep_big = build_centered_orbit_reps((1, 30, 18, 30, 27), d_max=5, k_max=4, rule="connected")
    assert rep_big.N_p == plan_big.N_p and rep_big.N_mu == plan_big.N_mu
