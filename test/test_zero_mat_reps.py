"""Tests for JaxPIP v2 zero-materialization representative compilation, native K4, & FI compression."""

from __future__ import annotations

import os
import sys

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from jaxpip.basis import compress_basis_to_reps, compress_flat_to_reps
from jaxpip.basis.msa import generate as msa_generate
from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.model import PolynomialLinearModel, PolynomialNeuralNetwork

# Optional scpip_gen sibling checkout for SC-PIP tests
_SCPIP_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "SC-PIP-NN", "src")
)
if os.path.isdir(_SCPIP_SRC) and _SCPIP_SRC not in sys.path:
    sys.path.insert(0, _SCPIP_SRC)

try:
    import scpip_gen  # noqa: F401

    _HAS_SCPIP = True
except ImportError:
    _HAS_SCPIP = False


def _random_coords(seed: int, n_atoms: int, batch: int = 0) -> jnp.ndarray:
    rng = np.random.default_rng(seed)
    # Place atoms well-separated so Morse y stays well-conditioned in FP64
    if batch > 0:
        pts = np.empty((batch, n_atoms, 3), dtype=np.float64)
        for b in range(batch):
            pts[b] = _random_coords(seed + 17 * (b + 1), n_atoms, batch=0)
        return jnp.asarray(pts, dtype=jnp.float64)
    side = max(2, int(np.ceil(n_atoms ** (1.0 / 3.0))))
    grid = np.array(
        [
            [ix * 2.2, iy * 2.2, iz * 2.2]
            for ix in range(side)
            for iy in range(side)
            for iz in range(side)
        ][:n_atoms],
        dtype=np.float64,
    )
    grid += rng.uniform(-0.35, 0.35, size=grid.shape)
    return jnp.asarray(grid, dtype=jnp.float64)


def _random_block_perm(rng: np.random.Generator, counts: tuple[int, ...]) -> np.ndarray:
    parts = []
    off = 0
    for c in counts:
        parts.append(off + rng.permutation(c))
        off += c
    return np.concatenate(parts)


def _assert_models_parity(
    desc_ref: PolynomialDescriptor,
    desc_rep: PolynomialDescriptor,
    xyz1: jnp.ndarray,
    xyz_b: jnp.ndarray,
    *,
    check_hessian: bool = True,
) -> None:
    # 1. Descriptor parity (single + batched)
    p_ref1 = np.asarray(desc_ref(xyz1))
    p_rep1 = np.asarray(desc_rep(xyz1))
    np.testing.assert_allclose(p_rep1, p_ref1, rtol=1e-12, atol=1e-12)

    p_ref_b = np.asarray(jax.vmap(desc_ref)(xyz_b))
    p_rep_b = np.asarray(jax.vmap(desc_rep)(xyz_b))
    np.testing.assert_allclose(p_rep_b, p_ref_b, rtol=1e-12, atol=1e-12)

    # 2. Linear model parity (E, F, H)
    rng = np.random.default_rng(77)
    coeffs = jnp.asarray(rng.normal(0.0, 0.1, size=(desc_ref.feature_dim,)), dtype=jnp.float64)
    lin_ref = PolynomialLinearModel(desc_ref, coeffs=coeffs)
    lin_rep = PolynomialLinearModel(desc_rep, coeffs=coeffs)

    e_ref, f_ref = lin_ref.get_energy_and_forces(xyz1)
    e_rep, f_rep = lin_rep.get_energy_and_forces(xyz1)
    np.testing.assert_allclose(np.asarray(e_rep), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_rep), np.asarray(f_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(lin_rep.get_energy(xyz_b)),
        np.asarray(lin_ref.get_energy(xyz_b)),
        rtol=1e-12,
        atol=1e-12,
    )
    if check_hessian:
        h_ref = np.asarray(lin_ref.get_hessian(xyz1))
        h_rep = np.asarray(lin_rep.get_hessian(xyz1))
        np.testing.assert_allclose(h_rep, h_ref, rtol=1e-11, atol=1e-11)

    # 3. Neural network parity (E, F, H, including sc_folded first-layer readout)
    key = jax.random.PRNGKey(2026)
    nn_ref = PolynomialNeuralNetwork(desc_ref, hidden_layers=[16, 16], key=key)
    nn_rep = PolynomialNeuralNetwork(desc_rep, hidden_layers=[16, 16], key=key)
    # Fit realistic scaler so readout weights exercise scaling + folding
    v_dummy = jnp.asarray(rng.normal(0.0, 1.0, size=(xyz_b.shape[0],)), dtype=jnp.float64)
    nn_ref = nn_ref.update_scaler(jax.vmap(desc_ref)(xyz_b), v_dummy)
    nn_rep = nn_rep.update_scaler(jax.vmap(desc_rep)(xyz_b), v_dummy)

    ne_ref, nf_ref = nn_ref.get_energy_and_forces(xyz1)
    ne_rep, nf_rep = nn_rep.get_energy_and_forces(xyz1)
    np.testing.assert_allclose(np.asarray(ne_rep), np.asarray(ne_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(nf_rep), np.asarray(nf_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(nn_rep.get_energy(xyz_b)),
        np.asarray(nn_ref.get_energy(xyz_b)),
        rtol=1e-12,
        atol=1e-12,
    )
    if check_hessian:
        nh_ref = np.asarray(nn_ref.get_hessian(xyz1))
        nh_rep = np.asarray(nn_rep.get_hessian(xyz1))
        np.testing.assert_allclose(nh_rep, nh_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.skipif(not _HAS_SCPIP, reason="scpip_gen not available")
@pytest.mark.parametrize("decay_kernel", ["morse", "reciprocal"])
def test_scpip_ethanol_exact_parity_and_checkpoints(tmp_path, decay_kernel):
    from scpip_gen import build_global_sc_pip, build_orbit_reps, save_reps_npz

    counts = (6, 2, 1)
    flat = build_global_sc_pip(counts, d_max=5, k_max=4, rule="connected")
    reps = build_orbit_reps(counts, d_max=5, k_max=4, rule="connected")
    reps_path = save_reps_npz(str(tmp_path / "ethanol_d5_reps.npz"), reps)

    desc_flat = PolynomialDescriptor.from_flat(
        flat.B, flat.s, alpha=2.2, decay_kernel=decay_kernel, dtype=jnp.float64
    )
    desc_reps = PolynomialDescriptor.from_file(
        reps_path, alpha=2.2, decay_kernel=decay_kernel, dtype=jnp.float64
    )
    desc_scpip = PolynomialDescriptor.from_scpip(
        counts, d_max=5, k_max=4, rule="connected", alpha=2.2, decay_kernel=decay_kernel
    )

    assert desc_reps._plan.raw_flat_u8 is None
    assert desc_reps._plan.chosen_irred_backend == "star_chord"
    assert desc_reps.feature_dim == desc_flat.feature_dim == 617
    assert desc_reps._plan.basis_fingerprint() == desc_scpip._plan.basis_fingerprint()

    # Guard against accidental flat materialization
    with pytest.raises(RuntimeError, match="zero-materialization"):
        _ = desc_reps.basis_matrix
    with pytest.raises(RuntimeError, match="zero-materialization"):
        _ = desc_reps.poly_seg_ids

    xyz1 = _random_coords(101, 9)
    xyz_b = _random_coords(202, 9, batch=4)
    _assert_models_parity(desc_flat, desc_reps, xyz1, xyz_b, check_hessian=True)
    _assert_models_parity(desc_flat, desc_scpip, xyz1, xyz_b, check_hessian=False)

    # Checkpoint save + reload using *_reps.npz directly
    nn = PolynomialNeuralNetwork(desc_reps, hidden_layers=[12, 12], key=jax.random.PRNGKey(9))
    eqx_path = nn.save(str(tmp_path / "eth_nn.eqx"))
    nn_loaded = PolynomialNeuralNetwork.from_file(reps_path, eqx_path)
    np.testing.assert_allclose(
        np.asarray(nn_loaded.get_energy(xyz1)),
        np.asarray(nn.get_energy(xyz1)),
        rtol=1e-13,
        atol=1e-13,
    )

    lin = PolynomialLinearModel(
        desc_reps, coeffs=jnp.linspace(-0.05, 0.05, desc_reps.feature_dim, dtype=jnp.float64)
    )
    lin_path = lin.save(str(tmp_path / "eth_lin.eqx"))
    lin_loaded = PolynomialLinearModel.from_file(reps_path, lin_path)
    np.testing.assert_allclose(
        np.asarray(lin_loaded.get_energy(xyz1)),
        np.asarray(lin.get_energy(xyz1)),
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.skipif(not _HAS_SCPIP, reason="scpip_gen not available")
def test_benzene_d6_k4_cliques_compile_losslessly(tmp_path):
    """Native 6-edge K4 contraction closes benzene d=6 completely (n_rem==0, k4_e6==5)."""
    from scpip_gen import build_global_sc_pip, build_orbit_reps, save_reps_npz

    counts = (6, 6)
    flat = build_global_sc_pip(counts, d_max=6, k_max=4, rule="connected")
    reps = build_orbit_reps(counts, d_max=6, k_max=4, rule="connected")
    reps_path = save_reps_npz(str(tmp_path / "benzene_d6_reps.npz"), reps)

    desc_flat = PolynomialDescriptor.from_flat(flat.B, flat.s, alpha=2.5, dtype=jnp.float64)
    desc_reps = PolynomialDescriptor.from_file(
        reps_path, alpha=2.5, dtype=jnp.float64, remainder_policy="error"
    )
    assert desc_flat._plan.star_chord_plan.n_rem == 0
    assert desc_reps._plan.raw_flat_u8 is None
    assert desc_reps._plan.star_chord_plan is not None
    assert desc_reps._plan.star_chord_plan.n_rem == 0
    assert desc_reps._plan.star_chord_plan.family_counts["k4_e6"] == 5
    assert desc_reps._plan.chosen_irred_backend == "star_chord"

    xyz1 = _random_coords(303, 12)
    xyz_b = _random_coords(404, 12, batch=3)
    _assert_models_parity(desc_flat, desc_reps, xyz1, xyz_b, check_hessian=True)


def test_lazy_remainder_policies_and_checkpoint_roundtrip(tmp_path):
    """Uncovered 5-body K5 orbits exercise lazy / drop_unsupported / error / max_rem_rows and .eqx reload."""
    import itertools

    counts = (5, 2)
    n_atoms = sum(counts)
    iu, ju = np.triu_indices(n_atoms, k=1)
    tri = np.full((n_atoms, n_atoms), -1, dtype=np.int32)
    tri[iu, ju] = np.arange(iu.size, dtype=np.int32)
    tri[ju, iu] = tri[iu, ju]

    # Build a small basis containing MSA d=3 (all Star-Chord) + 2 uncovered K5 5-cliques
    msa_basis = msa_generate(list(counts), 3)
    desc_msa = PolynomialDescriptor(msa_basis, alpha=2.5, dtype=jnp.float64)
    B_msa = np.asarray(desc_msa.basis_matrix, dtype=np.uint8)
    s_msa = np.asarray(desc_msa.poly_seg_ids, dtype=np.int32)

    from jaxpip.descriptor._star_chord import expand_orbit_from_rep

    k5_reps = [
        # AAAAA K5 (1 row)
        sorted(int(tri[u, v]) for u, v in itertools.combinations((0, 1, 2, 3, 4), 2)),
        # AAAAB K5 (C(5,4)*C(2,1) = 10 rows)
        sorted(int(tri[u, v]) for u, v in itertools.combinations((0, 1, 2, 3, 5), 2)),
    ]
    extra_rows = []
    extra_segs = []
    next_seg = int(s_msa.max()) + 1
    for edges in k5_reps:
        orb = expand_orbit_from_rep(
            np.asarray(edges, dtype=np.int32),
            np.ones(len(edges), dtype=np.uint8),
            counts,
            iu,
            ju,
            tri,
        )
        extra_rows.append(orb)
        extra_segs.append(np.full(orb.shape[0], next_seg, dtype=np.int32))
        next_seg += 1

    B_all = np.vstack([B_msa] + extra_rows)
    s_all = np.concatenate([s_msa] + extra_segs)
    flat_path = str(tmp_path / "a5b2_k5_flat.npz")
    reps_path = str(tmp_path / "a5b2_k5_reps.npz")
    np.savez_compressed(flat_path, B=B_all, s=s_all)
    compress_basis_to_reps(flat_path, reps_path, counts=counts)

    desc_flat = PolynomialDescriptor.from_flat(B_all, s_all, alpha=2.5, dtype=jnp.float64)
    desc_lazy = PolynomialDescriptor.from_file(
        reps_path, alpha=2.5, dtype=jnp.float64, remainder_policy="lazy"
    )
    assert desc_lazy._plan.raw_flat_u8 is None
    assert desc_lazy._plan.star_chord_plan is not None
    assert desc_lazy._plan.star_chord_plan.n_rem == 2
    assert desc_lazy._plan.chosen_irred_backend.startswith("star_chord+")

    xyz1 = _random_coords(303, n_atoms)
    xyz_b = _random_coords(404, n_atoms, batch=3)
    _assert_models_parity(desc_flat, desc_lazy, xyz1, xyz_b, check_hessian=True)

    # remainder_policy="drop_unsupported": drops the 2 K5 cliques cleanly
    desc_drop = PolynomialDescriptor.from_file(
        reps_path, alpha=2.5, dtype=jnp.float64, remainder_policy="drop_unsupported"
    )
    assert desc_drop._plan.chosen_irred_backend == "star_chord"
    assert desc_drop.dropped_orbit_indices.size == 2
    assert desc_drop.feature_dim == desc_flat.feature_dim - 2
    p_flat = np.asarray(desc_flat(xyz1))
    p_drop = np.asarray(desc_drop(xyz1))
    np.testing.assert_allclose(p_drop, p_flat[desc_drop.kept_poly_indices], rtol=1e-12, atol=1e-12)

    # Checkpoint save + reload preserves remainder_policy="drop_unsupported" automatically
    nn_drop = PolynomialNeuralNetwork(desc_drop, hidden_layers=[12, 12], key=jax.random.PRNGKey(13))
    nn_path = nn_drop.save(str(tmp_path / "k5_drop_nn.eqx"))
    nn_reloaded = PolynomialNeuralNetwork.from_file(reps_path, nn_path)
    assert nn_reloaded.descriptor.feature_dim == desc_drop.feature_dim
    assert nn_reloaded.descriptor._plan.remainder_policy == "drop_unsupported"
    np.testing.assert_allclose(
        np.asarray(nn_reloaded.get_energy(xyz1)),
        np.asarray(nn_drop.get_energy(xyz1)),
        rtol=1e-13,
        atol=1e-13,
    )
    with pytest.raises(ValueError, match="Checkpoint basis mismatch"):
        PolynomialNeuralNetwork.from_file(reps_path, nn_path, remainder_policy="lazy")

    lin_drop = PolynomialLinearModel(
        desc_drop, coeffs=jnp.linspace(-0.02, 0.02, desc_drop.feature_dim, dtype=jnp.float64)
    )
    lin_path = lin_drop.save(str(tmp_path / "k5_drop_lin.eqx"))
    lin_reloaded = PolynomialLinearModel.from_file(reps_path, lin_path)
    assert lin_reloaded.descriptor.feature_dim == desc_drop.feature_dim
    np.testing.assert_allclose(
        np.asarray(lin_reloaded.get_energy(xyz1)),
        np.asarray(lin_drop.get_energy(xyz1)),
        rtol=1e-13,
        atol=1e-13,
    )

    # remainder_policy="error" raises ValueError
    with pytest.raises(ValueError, match="not covered by Star-Chord"):
        PolynomialDescriptor.from_file(reps_path, alpha=2.5, remainder_policy="error")

    # max_rem_rows guard raises before allocating remainder (11 total remainder rows > 5)
    with pytest.raises(ValueError, match="max_rem_rows"):
        PolynomialDescriptor.from_file(
            reps_path, alpha=2.5, remainder_policy="lazy", max_rem_rows=5
        )


def test_compress_full_pip_msa_exact_parity(tmp_path):
    counts = (3, 2, 1)
    basis_set = msa_generate(list(counts), 4)
    desc_ref = PolynomialDescriptor(basis_set, alpha=2.0, dtype=jnp.float64)

    flat_npz = str(tmp_path / "a3b2c_d4_flat.npz")
    np.savez_compressed(
        flat_npz,
        B=np.asarray(desc_ref.basis_matrix, dtype=np.uint8),
        s=np.asarray(desc_ref.poly_seg_ids, dtype=np.int32),
    )

    reps_npz = str(tmp_path / "a3b2c_d4_reps.npz")
    info = compress_basis_to_reps(flat_npz, reps_npz)
    assert info.num_atoms == 6
    assert info.num_poly == desc_ref.feature_dim
    assert os.path.getsize(reps_npz) < os.path.getsize(flat_npz)

    desc_rep = PolynomialDescriptor.from_file(reps_npz, alpha=2.0, dtype=jnp.float64)
    assert desc_rep._plan.raw_flat_u8 is None
    xyz1 = _random_coords(505, 6)
    xyz_b = _random_coords(606, 6, batch=4)
    _assert_models_parity(desc_ref, desc_rep, xyz1, xyz_b, check_hessian=True)


def test_compress_multi_orbit_fi_linear_combination_parity(tmp_path):
    """Multi-orbit linear-combination FI polynomials (with multiplicities > 1)."""
    counts = (4, 3, 1)
    basis_msa = msa_generate(list(counts), 3)
    desc_msa = PolynomialDescriptor(basis_msa, alpha=2.0, dtype=jnp.float64)
    B_msa = np.asarray(desc_msa.basis_matrix, dtype=np.uint8)
    s_msa = np.asarray(desc_msa.poly_seg_ids, dtype=np.int32)

    # Extract individual orbits from MSA and combine selected ones into multi-orbit FIs:
    #   poly 0: constant orbit 0
    #   poly 1..3: degree-1 orbits
    #   poly 4: 2 * orbit_a + 1 * orbit_b (mixed multiplicity + multi-orbit!)
    #   poly 5: orbit_c + orbit_d + orbit_e (3-orbit FI sum)
    #   remaining: single-orbit polynomials
    orbits = [B_msa[s_msa == k] for k in range(desc_msa.feature_dim)]
    fi_polys = [
        orbits[0],
        orbits[1],
        orbits[2],
        orbits[3],
        np.vstack([orbits[5], orbits[5], orbits[8]]),
        np.vstack([orbits[10], orbits[12], orbits[15]]),
    ] + orbits[16:28]

    B_fi = np.vstack(fi_polys)
    s_fi = np.repeat(np.arange(len(fi_polys), dtype=np.int32), [len(x) for x in fi_polys])

    fi_flat_path = str(tmp_path / "synthetic_fi_flat.npz")
    fi_reps_path = str(tmp_path / "synthetic_fi_reps.npz")
    np.savez_compressed(fi_flat_path, B=B_fi, s=s_fi)

    info = compress_basis_to_reps(fi_flat_path, fi_reps_path, counts=counts)
    assert info.num_poly == len(fi_polys)

    desc_flat = PolynomialDescriptor.from_flat(B_fi, s_fi, alpha=2.0, dtype=jnp.float64)
    desc_rep = PolynomialDescriptor.from_file(fi_reps_path, alpha=2.0, dtype=jnp.float64)
    assert desc_rep._plan._rep_poly_agg is not None
    assert desc_rep.feature_dim == desc_flat.feature_dim == len(fi_polys)

    xyz1 = _random_coords(707, 8)
    xyz_b = _random_coords(808, 8, batch=4)
    _assert_models_parity(desc_flat, desc_rep, xyz1, xyz_b, check_hessian=True)

    # Corrupt one row so polynomial is no longer G-invariant -> must raise ValueError
    B_bad = B_fi.copy()
    B_bad[-1, 0] = (int(B_bad[-1, 0]) + 1) % 3 + 1
    with pytest.raises(ValueError, match="not invariant"):
        compress_flat_to_reps(B_bad, s_fi, counts=counts)


def _check_fd_forces(nn: PolynomialNeuralNetwork, xyz: jnp.ndarray, sample_atoms: list[int]) -> None:
    _, forces = nn.get_energy_and_forces(xyz)
    forces_np = np.asarray(forces)
    eps = 1e-6
    e_fn = jax.jit(lambda x: nn.get_energy(x))
    xyz_np = np.asarray(xyz, dtype=np.float64)
    max_err = 0.0
    max_scale = 1e-12
    for a in sample_atoms:
        for c in range(3):
            xp = xyz_np.copy()
            xm = xyz_np.copy()
            xp[a, c] += eps
            xm[a, c] -= eps
            fd_f = -(float(e_fn(jnp.asarray(xp))) - float(e_fn(jnp.asarray(xm)))) / (2.0 * eps)
            max_err = max(max_err, abs(forces_np[a, c] - fd_f))
            max_scale = max(max_scale, abs(fd_f))
    assert max_err / max(1.0, max_scale) < 1e-6


@pytest.mark.skipif(not _HAS_SCPIP, reason="scpip_gen not available")
def test_c14h30_44atom_zero_materialization_d5_and_d8():
    """Live 44-atom C14H30 end-to-end: 29.3 GB (d=5) and 278 GB (d=8) flat -> zero-mat."""
    counts = (14, 30)
    xyz = _random_coords(909, 44)
    rng = np.random.default_rng(1430)

    # 1. d=5 connected: 291 polys, 33.25M monomials -> 100% Star-Chord, rem=0
    desc5 = PolynomialDescriptor.from_scpip(
        counts, d_max=5, k_max=4, rule="connected", alpha=2.5, dtype=jnp.float64
    )
    assert desc5.feature_dim == 291
    assert desc5._plan.chosen_irred_backend == "star_chord"
    assert desc5._plan.star_chord_plan.n_rem == 0
    assert desc5._plan.raw_flat_u8 is None

    p0 = np.asarray(desc5(xyz))
    for _ in range(5):
        perm = _random_block_perm(rng, counts)
        p_perm = np.asarray(desc5(xyz[perm]))
        np.testing.assert_allclose(p_perm, p0, rtol=1e-12, atol=1e-12)

    nn5 = PolynomialNeuralNetwork(desc5, hidden_layers=[16, 16], key=jax.random.PRNGKey(44))
    _check_fd_forces(nn5, xyz, sample_atoms=[0, 7, 14, 43])

    # 2. d=8 connected: ALL 2,048 orbits (incl. 41 K4 cliques) compile losslessly with n_rem == 0!
    desc8 = PolynomialDescriptor.from_scpip(
        counts,
        d_max=8,
        k_max=4,
        rule="connected",
        alpha=2.5,
        dtype=jnp.float64,
        remainder_policy="error",
    )
    assert desc8.feature_dim == 2048
    assert desc8.dropped_orbit_indices.size == 0
    assert desc8._plan.star_chord_plan.n_rem == 0
    assert desc8._plan.star_chord_plan.family_counts["k4_e6"] == 41
    assert desc8._plan.chosen_irred_backend == "star_chord"
    p8_0 = np.asarray(desc8(xyz))
    perm = _random_block_perm(rng, counts)
    np.testing.assert_allclose(np.asarray(desc8(xyz[perm])), p8_0, rtol=1e-12, atol=1e-12)

    nn8 = PolynomialNeuralNetwork(desc8, hidden_layers=[16, 16], key=jax.random.PRNGKey(88))
    _check_fd_forces(nn8, xyz, sample_atoms=[0, 20])


@pytest.mark.skipif(not _HAS_SCPIP, reason="scpip_gen not available")
def test_large_n_100atom_sparse_s_inc_hub_forces():
    """Verify N > 64 skips dense S_inc allocation and preserves exact forces + symmetry."""
    counts = (66, 34)  # 100 atoms (e.g. ~33 waters)
    desc = PolynomialDescriptor.from_scpip(
        counts, d_max=5, k_max=4, rule="hub_sc", alpha=2.5, dtype=jnp.float64
    )
    assert desc._plan.S_inc is None
    assert desc._plan.raw_flat_u8 is None
    assert desc._plan.chosen_irred_backend == "star_chord"

    xyz = _random_coords(1001, 100)
    rng = np.random.default_rng(1002)
    p0 = np.asarray(desc(xyz))
    perm = _random_block_perm(rng, counts)
    np.testing.assert_allclose(np.asarray(desc(xyz[perm])), p0, rtol=1e-12, atol=1e-12)

    nn = PolynomialNeuralNetwork(desc, hidden_layers=[16, 16], key=jax.random.PRNGKey(100))
    _check_fd_forces(nn, xyz, sample_atoms=[0, 33, 66, 99])
