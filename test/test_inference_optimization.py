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
