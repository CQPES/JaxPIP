import gzip
import json
import os

import ase
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpip.basis.msa import generate
from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.descriptor._plan import (
    build_cpu_chunked_scan_irred,
    build_pure_lax_chunked_irred,
)
from jaxpip.interface import JaxPIPCalculator
from jaxpip.model import PolynomialLinearModel, PolynomialNeuralNetwork

from conftest import WATER_BASIS, WATER_XYZ, reference_pip


@pytest.mark.parametrize("kernel", ["morse", "reciprocal"])
def test_invariant_ring_matches_oracle_ch4_and_a3b2(kernel):
    """Invariant-ring reduction + readout folding must match direct monomial evaluation."""
    for counts, deg, n_atoms in [((4, 1), 5, 5), ((3, 2), 4, 5)]:
        basis = generate(counts, deg)
        desc = PolynomialDescriptor(
            basis_set=basis, alpha=1.3, decay_kernel=kernel, dtype=jnp.float64
        )
        assert len(desc._plan.compiled_steps) >= 1

        rng = np.random.default_rng(42)
        xyz_batch = rng.uniform(0.6, 2.5, (6, n_atoms, 3))
        p_batch = np.asarray(jax.jit(jax.vmap(desc))(jnp.asarray(xyz_batch)))
        for b in range(xyz_batch.shape[0]):
            p_ref = reference_pip(xyz_batch[b], basis, alpha=1.3, decay_kernel=kernel)
            np.testing.assert_allclose(p_batch[b], p_ref, rtol=1e-12, atol=1e-12)

        # Verify Linear & PIP-NN energy, forces, and Hessian against Cartesian AD over p_ref
        coeffs = jnp.asarray(rng.normal(0, 0.2, (desc.feature_dim,)))
        lin = PolynomialLinearModel(descriptor=desc, coeffs=coeffs)
        nn = PolynomialNeuralNetwork(
            descriptor=desc,
            hidden_layers=[16, 16],
            key=jax.random.PRNGKey(7),
            activation="isru" if kernel == "reciprocal" else "tanh",
        )
        nn = nn.update_scaler(
            jnp.asarray(p_batch), jnp.linspace(-2.0, 3.0, xyz_batch.shape[0])
        )

        x0 = jnp.asarray(xyz_batch[0])
        p0 = jnp.asarray(p_batch[0])
        np.testing.assert_allclose(
            float(lin.get_energy(x0)), float(jnp.dot(coeffs, p0)), rtol=1e-12, atol=1e-12
        )

        # Compare analytic y-space forces & Hessian vs direct Cartesian AD of get_energy
        for model in (lin, nn):
            e_val, f_val = jax.jit(lambda x, m=model: m.get_energy_and_forces(x))(x0)
            g_cart = jax.grad(lambda x, m=model: m.get_energy(x))(x0)
            f_cart = -(g_cart - jnp.mean(g_cart, axis=0))
            np.testing.assert_allclose(float(e_val), float(model.get_energy(x0)), atol=1e-12)
            np.testing.assert_allclose(np.asarray(f_val), np.asarray(f_cart), rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(np.asarray(f_val).sum(axis=0), 0.0, atol=1e-13)

            h_analytic = np.asarray(jax.jit(lambda x, m=model: m.get_hessian(x))(x0))
            h_cart = np.asarray(
                jax.hessian(lambda x, m=model: m.get_energy(x))(x0).reshape((3 * n_atoms, 3 * n_atoms))
            )
            np.testing.assert_allclose(h_analytic, h_analytic.T, atol=1e-11)
            np.testing.assert_allclose(h_analytic, h_cart, rtol=1e-11, atol=1e-11)

        # Verify parameter-training gradient (eqx.filter_value_and_grad over energy + forces loss)
        xb_train = jnp.asarray(xyz_batch[:4])
        def train_loss(m):
            e_pred, f_pred = jax.vmap(m.get_energy_and_forces)(xb_train)
            return jnp.mean(e_pred**2) + 0.1 * jnp.mean(f_pred**2)

        loss_val, grads = eqx.filter_value_and_grad(train_loss)(nn)
        assert jnp.isfinite(loss_val)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_duplicate_orbits_deduplicated_exact():
    """Bases containing identical duplicate orbits (such as FI_A4B) must evaluate & differentiate identically."""
    dup_basis = [
        WATER_BASIS[0],
        WATER_BASIS[1],
        WATER_BASIS[2],
        WATER_BASIS[1],  # duplicate of orbit 1
        WATER_BASIS[4],
        WATER_BASIS[2],  # duplicate of orbit 2
    ]
    desc = PolynomialDescriptor(dup_basis, alpha=1.1, decay_kernel="morse")
    assert desc._plan.has_dup_orbits is True
    assert desc.feature_dim == len(dup_basis)

    xyz = jnp.asarray(WATER_XYZ)
    p = np.asarray(desc(xyz))
    p_ref = reference_pip(WATER_XYZ, dup_basis, alpha=1.1, decay_kernel="morse")
    np.testing.assert_allclose(p, p_ref, atol=1e-14)

    coeffs = jnp.array([0.3, -0.5, 0.7, 1.2, -0.4, 0.9])
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    e, f = lin.get_energy_and_forces(xyz)
    np.testing.assert_allclose(float(e), float(jnp.dot(coeffs, jnp.asarray(p_ref))), atol=1e-14)
    g_fd = jax.grad(lambda x: jnp.dot(coeffs, desc(x)))(xyz)
    np.testing.assert_allclose(np.asarray(f), -np.asarray(g_fd), atol=1e-13)


def test_lazy_basis_matrix_and_jacfwd_compatibility():
    """Lazy basis_matrix / poly_seg_ids properties and forward-mode jacfwd must remain backward-compatible."""
    desc = PolynomialDescriptor(WATER_BASIS, alpha=1.0)
    assert desc.basis_matrix.dtype == jnp.uint8
    assert desc.basis_matrix.shape == (10, 3)
    assert desc.poly_seg_ids.dtype == jnp.int32
    assert desc.poly_seg_ids.shape == (10,)

    xyz = jnp.asarray(WATER_XYZ)
    j_fwd = np.asarray(jax.jacfwd(desc)(xyz))
    j_rev = np.asarray(jax.jacrev(desc)(xyz))
    np.testing.assert_allclose(j_fwd, j_rev, atol=1e-13)


def test_chunked_cpu_scan_irred_matches_direct():
    """Memory-bounded chunked scan evaluator must match direct polynomial sums and gradients."""
    basis = generate((4, 1), 4)
    exps = np.asarray([m for orb in basis for m in orb], dtype=np.uint8)
    lens = np.asarray([len(orb) for orb in basis], dtype=np.int32)
    chunk_fn = build_cpu_chunked_scan_irred(
        exps, lens, max_deg=4, dtype=jnp.float64, chunk_m=32
    )
    desc = PolynomialDescriptor(basis, alpha=1.0)
    rng = np.random.default_rng(19)
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (12, 5, 3)))
    y_b = desc._plan.coords_to_y(xyz_b)

    # Single & batched forward + VJP parity
    np.testing.assert_allclose(np.asarray(chunk_fn(y_b[0])), np.asarray(desc(xyz_b[0])), atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(chunk_fn)(y_b)), np.asarray(jax.vmap(desc)(xyz_b)), atol=1e-13
    )
    w = jnp.asarray(rng.normal(0, 1.0, (len(basis),)))
    g1 = jax.vmap(jax.grad(lambda y1: jnp.dot(chunk_fn(y1), w)))(y_b)
    g2 = jax.vmap(jax.grad(lambda y1: jnp.dot(desc._plan.eval_y(y1), w)))(y_b)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), atol=1e-12)


def test_ase_calculator_unit_scaling_and_joint_hessian():
    """JaxPIPCalculator must return consistent scaled energy, forces, and Hessian."""
    basis = generate((2, 1), 4)
    desc = PolynomialDescriptor(basis, alpha=1.2)
    nn = PolynomialNeuralNetwork(desc, [8, 8], key=jax.random.PRNGKey(3))
    calc = JaxPIPCalculator(model=nn, to_angstrom=0.529177, to_eV=27.2114)

    atoms = ase.Atoms("H2O", positions=WATER_XYZ * 0.529177)
    atoms.calc = calc
    e_only = atoms.get_potential_energy()
    f_only = atoms.get_forces()

    # Force fresh joint energy+forces+hessian calculation
    calc.reset()
    hess = calc.get_hessian(atoms)
    np.testing.assert_allclose(calc.results["energy"], e_only, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(calc.results["forces"], f_only, rtol=1e-13, atol=1e-13)
    expected_h = np.asarray(nn.get_hessian(jnp.asarray(WATER_XYZ))) * (
        27.2114 / (0.529177**2)
    )
    np.testing.assert_allclose(hess, expected_h, rtol=1e-12, atol=1e-12)


def test_jax2onnx_export_and_ort_parity():
    """ONNX export (single & dynamic batch) must execute cleanly in onnxruntime."""
    jax2onnx = pytest.importorskip("jax2onnx")
    ort = pytest.importorskip("onnxruntime")

    basis = generate((4, 1), 4)
    desc = PolynomialDescriptor(basis, alpha=1.0, dtype=jnp.float64)
    nn = PolynomialNeuralNetwork(desc, [16, 16], key=jax.random.PRNGKey(11))
    lin = PolynomialLinearModel(
        desc, coeffs=jnp.linspace(-0.2, 0.2, desc.feature_dim, dtype=jnp.float64)
    )

    rng = np.random.default_rng(23)
    xb_f32 = rng.uniform(0.7, 2.3, (5, 5, 3)).astype(np.float32)

    for fn in (jax.vmap(desc), jax.vmap(lin.get_energy), jax.vmap(nn.get_energy)):
        proto = jax2onnx.to_onnx(
            fn, [("B", 5, 3)], input_names=["xyz"], output_names=["out"]
        )
        sess = ort.InferenceSession(proto.SerializeToString())
        out_ort = sess.run(["out"], {"xyz": xb_f32})[0]
        out_jax = np.asarray(fn(jnp.asarray(xb_f32, dtype=jnp.float64)), dtype=np.float32)
        np.testing.assert_allclose(out_ort, out_jax, rtol=1e-4, atol=1e-4)


def test_descriptor_rejects_non_floating_dtype():
    """Integer/unsigned dtypes (e.g. uint8) must raise rather than corrupting S_inc."""
    for bad_dtype in (np.uint8, jnp.int32):
        with pytest.raises(ValueError, match="floating-point"):
            PolynomialDescriptor(WATER_BASIS, alpha=1.0, dtype=bad_dtype)


def test_jacfwd_over_vmap_on_custom_vjp_backend():
    """jacfwd(vmap(desc)) puts JVPTracer inside BatchTracer; non-xla backends must route to pure_lax."""
    basis = generate((2, 1), 3)
    desc = PolynomialDescriptor(basis, alpha=1.0, dtype=jnp.float64)
    plan = desc._plan
    # Force the custom_vjp cpu_scan backend to exercise nested BatchTracer(JVPTracer) unwrapping
    high_orbs = [orb for orb in basis if sum(orb[0]) >= 2]
    exps = np.asarray([m for orb in high_orbs for m in orb], dtype=np.uint8)
    lens = np.asarray([len(orb) for orb in high_orbs], dtype=np.int32)
    plan.chosen_irred_backend = "cpu_scan"
    plan.eval_irred_fn = build_cpu_chunked_scan_irred(
        exps, lens, max_deg=3, dtype=jnp.float64, chunk_m=8
    )
    plan.eval_irred_pure_fn = build_pure_lax_chunked_irred(
        exps, lens, max_deg=3, dtype=jnp.float64, chunk_m=8
    )

    rng = np.random.default_rng(7)
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (2, 3, 3)), dtype=jnp.float64)
    j_fwd = np.asarray(jax.jacfwd(jax.vmap(desc))(xyz_b))
    j_rev = np.asarray(jax.jacrev(jax.vmap(desc))(xyz_b))
    np.testing.assert_allclose(j_fwd, j_rev, rtol=1e-12, atol=1e-12)


def test_cpu_scan_sparse_bwd_and_single_chunk_parity():
    """Both sparse SIMD prefix-suffix backward (large D) and single-chunk small-M path must match direct grad."""
    basis = generate((4, 1), 4)
    exps = np.asarray([m for orb in basis for m in orb], dtype=np.uint8)
    lens = np.asarray([len(orb) for orb in basis], dtype=np.int32)
    desc = PolynomialDescriptor(basis, alpha=1.0, dtype=jnp.float64)
    rng = np.random.default_rng(31)
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (8, 5, 3)), dtype=jnp.float64)
    y_b = desc._plan.coords_to_y(xyz_b)
    w = jnp.asarray(rng.normal(0, 1.0, (len(basis),)), dtype=jnp.float64)

    g_ref = np.asarray(jax.vmap(jax.grad(lambda y1: jnp.dot(desc._plan.eval_y(y1), w)))(y_b))
    for sparse_flag, chunk_m in [(True, 32), (True, 4096), (False, 4096)]:
        fn = build_cpu_chunked_scan_irred(
            exps, lens, max_deg=4, dtype=jnp.float64, chunk_m=chunk_m, sparse_bwd=sparse_flag
        )
        np.testing.assert_allclose(
            np.asarray(jax.vmap(fn)(y_b)), np.asarray(jax.vmap(desc)(xyz_b)), atol=1e-13
        )
        g_test = np.asarray(jax.vmap(jax.grad(lambda y1: jnp.dot(fn(y1), w)))(y_b))
        np.testing.assert_allclose(g_test, g_ref, rtol=1e-12, atol=1e-12)


def test_gpu_1wave_row_major_u8_parity():
    """Row-major uint8 1-wave evaluator must match ring evaluator in both FP64 and FP32 (E, F, H, desc)."""
    basis = generate((3, 2), 4)
    desc = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)
    plan = desc._plan
    rng = np.random.default_rng(13)
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (4, 5, 3)), dtype=jnp.float64)

    # Simulate GPU 1-wave arrays on CPU to exercise exact row-major E_u8 @ u / E_u8 @ u.T math
    exps_u8 = np.asarray(desc.basis_matrix, dtype=np.uint8)
    segs = np.asarray(desc.poly_seg_ids, dtype=np.int32)
    plan._gpu_1wave_E_u8 = jnp.asarray(exps_u8, dtype=jnp.uint8)
    plan._gpu_1wave_seg = jnp.asarray(segs, dtype=jnp.int32)
    assert plan._gpu_1wave_E_T is not None and plan._gpu_1wave_E_T.shape == (
        exps_u8.shape[1],
        exps_u8.shape[0],
    )

    u_b = plan._coords_to_u(xyz_b)
    p_1w_1 = np.asarray(plan._eval_p_from_u_1wave(u_b[0]))
    p_1w_b = np.asarray(plan._eval_p_from_u_1wave(u_b))
    p_ref_b = np.asarray(jax.vmap(plan.eval_y)(plan.coords_to_y(xyz_b)))
    np.testing.assert_allclose(p_1w_1, p_ref_b[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_1w_b, p_ref_b, rtol=1e-12, atol=1e-12)

    coeffs = jnp.asarray(rng.normal(0, 0.2, (desc.feature_dim,)), dtype=jnp.float64)
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    e_1w, f_1w = jax.jit(jax.vmap(lambda x: lin.get_energy_and_forces(x)))(xyz_b)
    e_ref, f_ref = jax.jit(
        jax.vmap(
            lambda x: plan.energy_and_forces(
                x, lambda yv: jnp.dot(plan.eval_y(yv), coeffs)
            )
        )
    )(xyz_b)
    np.testing.assert_allclose(np.asarray(e_1w), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_1w), np.asarray(f_ref), rtol=1e-12, atol=1e-12)

    # Also verify Hessian 1-wave path
    h_1w = np.asarray(jax.jit(lambda x: lin.get_hessian(x))(xyz_b[0]))
    h_ref = np.asarray(
        jax.hessian(lambda x: jnp.dot(plan.eval_y(plan.coords_to_y(x)), coeffs))(xyz_b[0]).reshape(
            (15, 15)
        )
    )
    np.testing.assert_allclose(h_1w, h_ref, rtol=1e-11, atol=1e-11)

    # Guard against B=1 regression on large low-compression bases (M > 25k must stay on Pallas b1_kernel)
    from types import SimpleNamespace

    orig_info = plan.basis_info
    orig_irr = plan.m_irr_total
    try:
        plan.basis_info = SimpleNamespace(num_flat_mono=200_000)
        plan.m_irr_total = 199_000
        assert plan._should_use_gpu_1wave(1, jnp.float64) is False
        assert plan._should_use_gpu_1wave(1, jnp.float32) is False
        assert plan._should_use_gpu_1wave(256, jnp.float64) is False
        assert plan._should_use_gpu_1wave(256, jnp.float32) is True
        assert plan._should_use_gpu_1wave(4096, jnp.float32) is False
    finally:
        plan.basis_info = orig_info
        plan.m_irr_total = orig_irr


# ----------------------------------------------------------------------
# Flat (B, s) loading: from_flat / from_file(".npz") and GPU 1-wave dtype cache
# ----------------------------------------------------------------------


def _flat_form(basis):
    """(B, s) of an InvariantBasis: uint8 exponents and int32 segment ids."""
    B = np.asarray([m for orb in basis for m in orb], dtype=np.uint8)
    s = np.repeat(np.arange(len(basis)), [len(orb) for orb in basis]).astype(np.int32)
    return B, s


def _write_npz(path, **arrays):
    np.savez(path, **arrays)
    return str(path)


def test_from_flat_matches_nested_list_constructor():
    """from_flat(B, s) must equal the nested-list constructor exactly."""
    basis = generate((4, 1), 4)
    B, s = _flat_form(basis)
    for kernel in ("morse", "reciprocal"):
        for dtype in (jnp.float64, jnp.float32):
            ref = PolynomialDescriptor(basis, alpha=1.3, decay_kernel=kernel, dtype=dtype)
            got = PolynomialDescriptor.from_flat(
                B, s, alpha=1.3, decay_kernel=kernel, dtype=dtype
            )
            assert got.basis_info == ref.basis_info
            assert got.feature_dim == ref.feature_dim
            rng = np.random.default_rng(5)
            xyz = jnp.asarray(rng.uniform(0.7, 2.2, (5, 3)))
            np.testing.assert_array_equal(got(xyz), ref(xyz))
            np.testing.assert_array_equal(
                np.asarray(got.basis_matrix), np.asarray(ref.basis_matrix)
            )
            np.testing.assert_array_equal(
                np.asarray(got.poly_seg_ids), np.asarray(ref.poly_seg_ids)
            )
            assert np.array_equal(np.asarray(got._plan.raw_orbit_len), np.asarray(ref._plan.raw_orbit_len))


@pytest.mark.parametrize("b_key,s_key", [("B", "s"), ("basis_matrix", "poly_seg_ids")])
def test_from_file_npz_matches_json_gz(tmp_path, b_key, s_key):
    """.npz (either key naming) and .json.gz give the same Descriptor, Linear and PIP-NN."""
    basis = generate((3, 2), 4)
    B, s = _flat_form(basis)
    npz_path = _write_npz(tmp_path / "basis.npz", **{b_key: B, s_key: s})
    json_path = str(tmp_path / "basis.json.gz")
    with gzip.open(json_path, "wt") as f:
        json.dump(basis, f)

    kw = dict(alpha=1.7, decay_kernel="morse", dtype=jnp.float64)
    d_json = PolynomialDescriptor.from_file(json_path, **kw)
    d_npz = PolynomialDescriptor.from_file(npz_path, **kw)
    assert d_npz.basis_info == d_json.basis_info
    assert d_npz.feature_dim == d_json.feature_dim

    rng = np.random.default_rng(17)
    xyz = jnp.asarray(rng.uniform(0.7, 2.2, (5, 3)))
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (3, 5, 3)))
    np.testing.assert_allclose(np.asarray(d_npz(xyz)), np.asarray(d_json(xyz)), rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(d_npz)(xyz_b)), np.asarray(jax.vmap(d_json)(xyz_b)), rtol=0, atol=1e-13
    )

    def same(a, b):
        a = a if isinstance(a, tuple) else (a,)
        b = b if isinstance(b, tuple) else (b,)
        for x, y in zip(a, b):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-13)

    coeffs = jnp.asarray(rng.normal(0, 0.2, d_json.feature_dim))
    lin_json = PolynomialLinearModel(d_json, coeffs=coeffs)
    lin_npz = PolynomialLinearModel(d_npz, coeffs=coeffs)
    same(lin_npz.get_energy(xyz), lin_json.get_energy(xyz))
    same(lin_npz.get_energy_and_forces(xyz), lin_json.get_energy_and_forces(xyz))
    same(lin_npz.get_hessian(xyz), lin_json.get_hessian(xyz))

    key = jax.random.PRNGKey(4)
    nn_json = PolynomialNeuralNetwork(d_json, [16, 16], key=key)
    nn_npz = PolynomialNeuralNetwork(d_npz, [16, 16], key=key)
    p_all, v_all = jax.vmap(d_json)(xyz_b), jnp.linspace(-2.0, 1.0, 3)
    nn_json = nn_json.update_scaler(p_all, v_all)
    nn_npz = nn_npz.update_scaler(p_all, v_all)
    same(nn_npz.get_energy(xyz), nn_json.get_energy(xyz))
    same(nn_npz.get_energy_and_forces(xyz), nn_json.get_energy_and_forces(xyz))
    same(nn_npz.get_hessian(xyz), nn_json.get_hessian(xyz))


def test_models_roundtrip_across_npz_and_json_bases(tmp_path):
    """Linear / PIP-NN from_file load a .npz basis unchanged, and interoperate with .eqx files."""
    basis = generate((3, 2), 3)
    B, s = _flat_form(basis)
    npz_path = _write_npz(tmp_path / "basis.npz", B=B, s=s)
    json_path = str(tmp_path / "basis.json")
    with open(json_path, "w") as f:
        json.dump(basis, f)

    rng = np.random.default_rng(23)
    coeffs = jnp.asarray(rng.normal(0, 0.2, len(basis)))
    d_json = PolynomialDescriptor.from_file(json_path)
    lin = PolynomialLinearModel(d_json, coeffs=coeffs)
    nn = PolynomialNeuralNetwork(d_json, [8], key=jax.random.PRNGKey(2))
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (6, 5, 3)))
    nn = nn.update_scaler(jax.vmap(d_json)(xyz_b), jnp.linspace(-1.0, 1.0, 6))
    lin_file, nn_file = lin.save(str(tmp_path / "lin.eqx")), nn.save(str(tmp_path / "nn.eqx"))

    for basis_file in (json_path, npz_path):
        lin_l = PolynomialLinearModel.from_file(basis_file, lin_file)
        nn_l = PolynomialNeuralNetwork.from_file(basis_file, nn_file)
        np.testing.assert_allclose(
            np.asarray(jax.vmap(lin_l.get_energy)(xyz_b)),
            np.asarray(jax.vmap(lin.get_energy)(xyz_b)), rtol=1e-13, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(jax.vmap(nn_l.get_energy)(xyz_b)),
            np.asarray(jax.vmap(nn.get_energy)(xyz_b)), rtol=1e-13, atol=1e-13,
        )
        # a model built on the .npz basis reloads from a .json basis too
        d_npz = PolynomialDescriptor.from_file(npz_path)
        nn_n = PolynomialNeuralNetwork(d_npz, [8], key=jax.random.PRNGKey(2))
        nn_n = nn_n.update_scaler(jax.vmap(d_npz)(xyz_b), jnp.linspace(-1.0, 1.0, 6))
        nn_nl = PolynomialNeuralNetwork.from_file(json_path, nn_n.save(str(tmp_path / "nn_n.eqx")))
        np.testing.assert_allclose(
            np.asarray(jax.vmap(nn_nl.get_energy)(xyz_b)),
            np.asarray(jax.vmap(nn.get_energy)(xyz_b)), rtol=1e-13, atol=1e-13,
        )


def test_from_flat_rejects_invalid_input():
    B, s = _flat_form(generate((2, 1), 3))
    D = B.shape[1]

    def bad(basis_matrix=B, poly_seg_ids=s):
        with pytest.raises(ValueError):
            PolynomialDescriptor.from_flat(basis_matrix, poly_seg_ids)

    # non-integer / out-of-range exponents
    bad(basis_matrix=B.astype(np.float64))
    B_range = B.astype(np.int32); B_range[0, 0] = 256; bad(basis_matrix=B_range)
    B_neg = B.astype(np.int32); B_neg[0, 0] = -1; bad(basis_matrix=B_neg)
    # wrong rank / empty 0-row matrix
    bad(basis_matrix=B[0])
    bad(basis_matrix=B[:, :, None])
    bad(poly_seg_ids=s[:, None])
    bad(basis_matrix=np.zeros((0, D), dtype=np.uint8), poly_seg_ids=np.zeros(0, dtype=np.int32))
    # illegal D: not N (N - 1) / 2 for any N (valid values are 1, 3, 6, 10, ...)
    for bad_D in (0, 2, 4, 5, 7, 9):
        bad(basis_matrix=np.zeros((3, bad_D), dtype=np.int32))
    # ... and a valid D is accepted with either key naming (sanity check of the above)
    PolynomialDescriptor.from_flat(np.zeros((1, 6), dtype=np.int32), np.zeros(1, dtype=np.int32))
    # segment ids: non-integer, negative, non-monotonic, a gap, wrong length
    bad(poly_seg_ids=s.astype(np.float64))
    s_neg = s.copy(); s_neg[0] = -1; bad(poly_seg_ids=s_neg)
    s_swap = s.copy(); s_swap[[0, 1]] = s_swap[[1, 0]]; bad(poly_seg_ids=s_swap)
    s_gap = s.copy(); s_gap[s_gap == 2] = 3; bad(poly_seg_ids=s_gap)
    bad(poly_seg_ids=s[:-1])
    # dtype / kernel validation is the same as for the constructor
    with pytest.raises(ValueError, match="floating-point"):
        PolynomialDescriptor.from_flat(B, s, dtype=np.uint8)
    with pytest.raises(KeyError):
        PolynomialDescriptor.from_flat(B, s, decay_kernel="nonsense")

    # fp64 without x64 enabled emits UserWarning (parity with __init__)
    prev_x64 = jax.config.read("jax_enable_x64")
    try:
        jax.config.update("jax_enable_x64", False)
        with pytest.warns(UserWarning, match="jax_enable_x64"):
            PolynomialDescriptor.from_flat(B, s, dtype=jnp.float64)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_from_file_npz_errors(tmp_path):
    """A malformed .npz fails to load (RuntimeError, like a malformed JSON basis);
    bad alpha / kernel / dtype arguments raise exactly as on the JSON path."""
    basis = generate((2, 1), 3)
    B, s = _flat_form(basis)
    json_path = str(tmp_path / "basis.json")
    with open(json_path, "w") as f:
        json.dump(basis, f)

    def load(path, **kw):
        return PolynomialDescriptor.from_file(str(path), **kw)

    # unknown keys
    with pytest.raises(RuntimeError, match="Failed to load basis file"):
        load(_write_npz(tmp_path / "keys.npz", exponent_matrix=B, segments=s))
    # non-contiguous segment ids, non-monotonic segment ids, illegal D, bad dtype
    s_gap = s.copy(); s_gap[s_gap == 2] = 3
    with pytest.raises(RuntimeError, match="poly_seg_ids"):
        load(_write_npz(tmp_path / "gap.npz", B=B, s=s_gap))
    s_swap = s.copy(); s_swap[[0, 1]] = s_swap[[1, 0]]
    with pytest.raises(RuntimeError, match="non-decreasing"):
        load(_write_npz(tmp_path / "swap.npz", B=B, s=s_swap))
    with pytest.raises(RuntimeError, match="D = N"):
        load(_write_npz(tmp_path / "cols.npz", B=B[:, :-1], s=s))
    with pytest.raises(RuntimeError, match="integer array"):
        load(_write_npz(tmp_path / "float.npz", B=B.astype(np.float64), s=s))
    # missing file
    with pytest.raises(RuntimeError, match="Failed to load basis file"):
        load(tmp_path / "missing.npz")
    npz_path = _write_npz(tmp_path / "basis.npz", B=B, s=s)

    # argument errors are NOT wrapped, and match the JSON path
    for path in (json_path, npz_path):
        with pytest.raises(ValueError, match="floating-point"):
            load(path, dtype=np.uint8)
        with pytest.raises(KeyError):
            load(path, decay_kernel="nonsense")


def test_gpu_1wave_dtype_cache_helper():
    """_get_gpu_1wave_E(dt) returns the cached dtype matrix or an exact cast; FP64 == FP32 paths agree."""
    basis = generate((3, 2), 4)
    B, s = _flat_form(basis)
    plan = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)._plan
    # Simulate the GPU 1-wave arrays on CPU (the real cache is only built on GPU).
    plan._gpu_1wave_E_u8 = jnp.asarray(B, dtype=jnp.uint8)
    plan._gpu_1wave_seg = jnp.asarray(s, dtype=jnp.int32)

    for dt in (jnp.float64, jnp.float32):
        plan._gpu_1wave_E_dtype = None
        casted = plan._get_gpu_1wave_E(dt)
        assert casted.dtype == dt
        np.testing.assert_array_equal(np.asarray(casted), B.astype(np.asarray(jnp.zeros((), dt)).dtype))

        plan._gpu_1wave_E_dtype = jnp.asarray(B, dtype=dt)
        cached = plan._get_gpu_1wave_E(dt)
        assert cached is plan._gpu_1wave_E_dtype  # zero-conversion path
        np.testing.assert_array_equal(np.asarray(cached), np.asarray(casted))

        # a request in another dtype falls back to a cast and keeps its dtype
        other = jnp.float32 if dt == jnp.float64 else jnp.float64
        other_E = plan._get_gpu_1wave_E(other)
        assert other_E.dtype == other and other_E is not plan._gpu_1wave_E_dtype

    # Platform check: GPU builds the float64 cache automatically for M <= 20_000; CPU/FP32 does not.
    plan_auto = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)._plan
    plan_f32 = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float32)._plan
    if plan_auto.platform == "gpu":
        assert plan_auto._gpu_1wave_E_dtype is not None and plan_auto._gpu_1wave_E_u8 is not None
        assert plan_f32._gpu_1wave_E_dtype is None and plan_f32._gpu_1wave_E_u8 is not None
    else:
        assert plan_auto._gpu_1wave_E_dtype is None and plan_auto._gpu_1wave_E_u8 is None


def test_gpu_1wave_dtype_cache_end_to_end_parity():
    """With the cache present, every 1-wave consumer matches the uint8 -> dtype cast path."""
    basis = generate((3, 2), 4)
    B, s = _flat_form(basis)
    rng = np.random.default_rng(29)

    with jax.default_matmul_precision("highest"):
        for dt in (jnp.float64, jnp.float32):
            desc = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=dt)
            plan = desc._plan
            plan._gpu_1wave_E_u8 = jnp.asarray(B, dtype=jnp.uint8)
            plan._gpu_1wave_seg = jnp.asarray(s, dtype=jnp.int32)
            assert plan._should_use_gpu_1wave(1, dt)
            xb = jnp.asarray(rng.uniform(0.7, 2.2, (4, 5, 3))).astype(dt)
            xyz = xb[0]
            coeffs = jnp.asarray(rng.normal(0, 0.2, desc.feature_dim)).astype(dt)
            key = jax.random.PRNGKey(6)
            nn = PolynomialNeuralNetwork(desc, [8], key=key)
            nn = nn.update_scaler(jax.vmap(desc)(xb), jnp.linspace(-1.0, 1.0, 4).astype(dt))

            def run():
                lin = PolynomialLinearModel(desc, coeffs=coeffs)
                return {
                    "p": plan._eval_p_from_u_1wave(plan._coords_to_u(xyz)),
                    "p_b": plan._eval_p_from_u_1wave(plan._coords_to_u(xb)),
                    "lin_ef": lin.get_energy_and_forces(xyz),
                    "lin_h": lin.get_hessian(xyz),
                    "nn_ef": nn.get_energy_and_forces(xyz),
                    "nn_h": nn.get_hessian(xyz),
                }

            def flatten(d):
                return np.concatenate([
                    np.asarray(x, dtype=np.float64).reshape(-1)
                    for v in d.values() for x in (v if isinstance(v, tuple) else (v,))
                ])

            plan._gpu_1wave_E_dtype = None
            ref = flatten(run())
            plan._gpu_1wave_E_dtype = jnp.asarray(B, dtype=dt)
            got = flatten(run())
            tol = 1e-12 if dt == jnp.float64 else 1e-5
            np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)
