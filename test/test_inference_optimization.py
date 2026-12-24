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
from jaxpip.types import BasisInfo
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


def _assert_strict_fp64_onnx(proto) -> None:
    """Assert every ONNX graph input/output is DOUBLE and no FLOAT (fp32) tensor/cast exists."""
    import onnx
    from onnx import TensorProto

    g = proto.graph
    assert g.input and g.output
    for inp in g.input:
        assert inp.type.tensor_type.elem_type == TensorProto.DOUBLE
    for out in g.output:
        assert out.type.tensor_type.elem_type == TensorProto.DOUBLE
    for init in g.initializer:
        assert init.data_type != TensorProto.FLOAT, f"fp32 initializer: {init.name}"
    for vi in g.value_info:
        if vi.type.HasField("tensor_type"):
            assert (
                vi.type.tensor_type.elem_type != TensorProto.FLOAT
            ), f"fp32 value_info: {vi.name}"
    for node in g.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                assert attr.t.data_type != TensorProto.FLOAT, f"fp32 const in {node.name}"
            elif attr.name == "to" and node.op_type == "Cast":
                assert attr.i != TensorProto.FLOAT, f"fp32 Cast in {node.name}"


def test_jax2onnx_export_and_ort_parity(monkeypatch):
    """Strict FP64 ONNX export (single & dynamic batch, E & E+F) must match JAX in ORT."""
    from jaxpip.descriptor import _plan as plan_mod

    jax2onnx = pytest.importorskip("jax2onnx")
    ort = pytest.importorskip("onnxruntime")

    basis = generate((4, 1), 4)
    desc = PolynomialDescriptor(basis, alpha=1.0, dtype=jnp.float64)
    desc_rec = PolynomialDescriptor(
        basis, alpha=1.2, decay_kernel="reciprocal", dtype=jnp.float64
    )
    nn = PolynomialNeuralNetwork(desc, [16, 16], key=jax.random.PRNGKey(11), activation="tanh")
    nn_isru = PolynomialNeuralNetwork(
        desc_rec, [12, 12], key=jax.random.PRNGKey(13), activation="isru"
    )
    lin = PolynomialLinearModel(
        desc, coeffs=jnp.linspace(-0.2, 0.2, desc.feature_dim, dtype=jnp.float64)
    )

    # Also exercise the chunked lax.scan pure-LAX export path (massive bases > 32k monos).
    monkeypatch.setattr(plan_mod, "_PURE_LAX_FLAT_MAX_MONOS", 1)
    monkeypatch.setattr(plan_mod.CompiledBasisPlan, "_PURE_LAX_STAR_CHORD_MIN_MONOS", 10**9)
    b_scan = generate((3, 2), 3)
    d_scan = PolynomialDescriptor(b_scan, alpha=1.1, dtype=jnp.float64)
    exps_s = d_scan._plan.raw_flat_u8
    lens_s = d_scan._plan.raw_orbit_len
    seg_s = np.repeat(np.arange(len(lens_s), dtype=np.int32), lens_s)
    p_scan = plan_mod.CompiledBasisPlan.from_flat(
        exps_s, seg_s, alpha=1.1, dtype=jnp.float64, min_saved_monos=10**9
    )
    high_orbs = [k for k in range(len(lens_s)) if exps_s[int(lens_s[:k].sum())].sum() >= 2]
    offs = np.concatenate([[0], np.cumsum(lens_s)])
    irr_e = np.vstack([exps_s[offs[k] : offs[k + 1]] for k in high_orbs])
    irr_l = np.array([lens_s[k] for k in high_orbs], dtype=np.int32)
    p_scan.eval_irred_pure_fn = plan_mod.build_pure_lax_chunked_irred(
        irr_e, irr_l, 3, jnp.float64, chunk_m=16
    )
    d_scan._plan = p_scan
    lin_scan = PolynomialLinearModel(
        d_scan, coeffs=jnp.linspace(-0.2, 0.2, d_scan.feature_dim, dtype=jnp.float64)
    )

    rng = np.random.default_rng(23)
    x1 = rng.uniform(0.7, 2.3, (5, 3)).astype(np.float64)
    xb = rng.uniform(0.7, 2.3, (5, 5, 3)).astype(np.float64)

    cases = [
        (desc, [(5, 3)], [x1]),
        (jax.vmap(desc), [("B", 5, 3)], [xb[:1], xb]),
        (lin.get_energy, [(5, 3)], [x1]),
        (lin.get_energy_and_forces, [(5, 3)], [x1]),
        (jax.vmap(lin.get_energy), [("B", 5, 3)], [xb[:1], xb]),
        (jax.vmap(lin.get_energy_and_forces), [("B", 5, 3)], [xb[:1], xb]),
        (nn.get_energy, [(5, 3)], [x1]),
        (nn.get_energy_and_forces, [(5, 3)], [x1]),
        (jax.vmap(nn.get_energy), [("B", 5, 3)], [xb[:1], xb]),
        (jax.vmap(nn.get_energy_and_forces), [("B", 5, 3)], [xb[:1], xb]),
        (jax.vmap(nn_isru.get_energy_and_forces), [("B", 5, 3)], [xb[:1], xb]),
        (lin_scan.get_energy_and_forces, [(5, 3)], [x1]),
        (jax.vmap(lin_scan.get_energy_and_forces), [("B", 5, 3)], [xb[:1], xb]),
    ]

    for fn, inp_spec, test_xs in cases:
        refs = [
            tuple(np.asarray(t) for t in r) if isinstance(r, tuple) else (np.asarray(r),)
            for r in (fn(jnp.asarray(x, dtype=jnp.float64)) for x in test_xs)
        ]
        proto = jax2onnx.to_onnx(
            eqx.filter_jit(lambda x, _f=fn: _f(x)),
            inp_spec,
            enable_double_precision=True,
        )
        _assert_strict_fp64_onnx(proto)
        sess = ort.InferenceSession(proto.SerializeToString())
        in_name = sess.get_inputs()[0].name
        for x_np, ref in zip(test_xs, refs):
            out_ort = sess.run(None, {in_name: x_np})
            assert len(out_ort) == len(ref)
            for o, r in zip(out_ort, ref):
                assert o.dtype == np.float64
                np.testing.assert_allclose(o, r, rtol=1e-12, atol=1e-12)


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


def _pair_tri(n_atoms):
    iu, ju = np.triu_indices(n_atoms, k=1)
    tri = np.full((n_atoms, n_atoms), -1, dtype=np.int32)
    tri[iu, ju] = np.arange(iu.size, dtype=np.int32)
    tri[ju, iu] = tri[iu, ju]
    return tri, iu, ju


def _group_col_perms(n_atoms, atom_perms):
    tri, iu, ju = _pair_tri(n_atoms)
    perms = np.asarray(atom_perms, dtype=np.int32)
    return tri[perms[:, iu], perms[:, ju]]


def _block_group_flat(block_sizes, seeds):
    """Build exact (B, s) orbits under S_{m0} x S_{m1} x ... in milliseconds."""
    import itertools

    n_atoms = int(sum(block_sizes))
    tri, _, _ = _pair_tri(n_atoms)
    num_dist = n_atoms * (n_atoms - 1) // 2

    block_perms = []
    offset = 0
    for m in block_sizes:
        block_perms.append(list(itertools.permutations(range(offset, offset + m))))
        offset += m
    atom_perms = [
        [a for part in parts for a in part]
        for parts in itertools.product(*block_perms)
    ]
    col_perms = _group_col_perms(n_atoms, atom_perms)

    rows = []
    segs = []
    for orb_id, edge_map in enumerate(seeds):
        e0 = np.zeros(num_dist, dtype=np.uint8)
        for (u, v), p in edge_map.items():
            e0[tri[u, v]] = p
        orb = np.unique(e0[col_perms], axis=0)
        rows.append(orb)
        segs.append(np.full(orb.shape[0], orb_id, dtype=np.int32))
    return np.vstack(rows), np.concatenate(segs)


def _flat_eval_np(B, s, xyz, alpha=1.2, kernel="morse"):
    """Reference flat monomial evaluator in float64 for (N, 3) or (B, N, 3)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    batched = xyz.ndim == 3
    if not batched:
        xyz = xyz[None, :, :]
    n_atoms = xyz.shape[1]
    iu, ju = np.triu_indices(n_atoms, k=1)
    diff = xyz[:, iu, :] - xyz[:, ju, :]
    r = np.linalg.norm(diff, axis=-1)
    if kernel == "morse":
        y = np.exp(-r / alpha)
    elif kernel == "reciprocal":
        y = alpha / (r + 1e-12) if np.any(r == 0.0) else alpha / r
    else:
        raise ValueError(kernel)
    logy = np.log(y)
    B_f64 = B.astype(np.float64)
    n_orbs = int(s.max()) + 1
    out = np.empty((xyz.shape[0], n_orbs), dtype=np.float64)
    for b in range(xyz.shape[0]):
        mono = np.exp(B_f64 @ logy[b])
        out[b] = np.bincount(s, weights=mono, minlength=n_orbs)
    return out if batched else out[0]


def _flat_eval_jax(B, s, xyz, alpha=1.2, kernel="morse"):
    """Exact pure-JAX flat evaluator for AD / Hessian reference."""
    n_atoms = xyz.shape[-2]
    iu, ju = np.triu_indices(n_atoms, k=1)
    diff = xyz[..., iu, :] - xyz[..., ju, :]
    r = jnp.linalg.norm(diff, axis=-1)
    y = jnp.exp(-r / alpha) if kernel == "morse" else jnp.asarray(alpha, dtype=xyz.dtype) / r
    logy = jnp.log(y)
    B_j = jnp.asarray(B, dtype=xyz.dtype)
    s_j = jnp.asarray(s, dtype=jnp.int32)
    n_orbs = int(s.max()) + 1
    mono = jnp.exp(jnp.einsum("...d,md->...m", logy, B_j))
    if mono.ndim == 1:
        return jax.ops.segment_sum(mono, s_j, num_segments=n_orbs)
    return jax.vmap(lambda m: jax.ops.segment_sum(m, s_j, num_segments=n_orbs))(mono)


def _s5_s3_all_six_families_seeds():
    """Constant + deg-1 + 15 irreducible seeds spanning all 6 star-chord families on (5, 3)."""
    return [
        {},
        {(0, 1): 1},
        {(0, 5): 1},
        {(5, 6): 1},
        # k2_e1 (same-block + cross-block)
        {(0, 1): 2},
        {(0, 5): 2},
        {(0, 5): 3},
        # k3_e2 (same-block + mixed + B1 hub)
        {(0, 1): 1, (0, 2): 1},
        {(0, 1): 2, (0, 5): 1},
        {(5, 0): 1, (5, 1): 1},
        # k3_e3 (same-block + mixed symmetric + mixed asymmetric)
        {(0, 1): 1, (1, 2): 1, (0, 2): 1},
        {(0, 1): 2, (1, 5): 1, (0, 5): 1},
        {(0, 5): 1, (1, 5): 2, (0, 1): 1},
        # k4_e3 (same-block + mixed)
        {(0, 1): 1, (0, 2): 1, (0, 3): 1},
        {(0, 1): 1, (0, 2): 2, (0, 5): 1},
        # k4_e4 (paw: same-block + mixed)
        {(0, 1): 1, (1, 2): 1, (0, 2): 1, (0, 3): 1},
        {(0, 1): 1, (1, 5): 1, (0, 5): 1, (0, 2): 1},
        # k4_e5 (diamond: same-block + mixed)
        {(0, 1): 1, (0, 2): 1, (1, 2): 1, (0, 3): 1, (1, 3): 1},
        {(0, 5): 1, (0, 1): 1, (5, 1): 1, (0, 6): 1, (5, 6): 1},
    ]


@pytest.mark.parametrize("kernel", ["morse", "reciprocal"])
def test_star_chord_all_six_families_and_exactness(kernel, monkeypatch):
    """All 6 star-chord families compile with n_rem == 0 and match flat FP64/FP32 reference."""
    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    B, s = _block_group_flat((5, 3), _s5_s3_all_six_families_seeds())
    desc = PolynomialDescriptor.from_flat(
        B, s, alpha=1.2, decay_kernel=kernel, dtype=jnp.float64
    )
    plan = desc._plan
    assert plan.chosen_irred_backend == "star_chord"
    assert plan.star_chord_plan is not None
    assert plan.star_chord_plan.n_rem == 0
    assert set(plan.star_chord_plan.family_counts) == {
        "k2_e1",
        "k3_e2",
        "k3_e3",
        "k4_e3",
        "k4_e4",
        "k4_e5",
    }

    rng = np.random.default_rng(101)
    xyz_b = rng.uniform(0.8, 2.5, size=(4, 8, 3))
    xyz_1 = xyz_b[0]

    ref_1 = _flat_eval_np(B, s, xyz_1, alpha=1.2, kernel=kernel)
    ref_b = _flat_eval_np(B, s, xyz_b, alpha=1.2, kernel=kernel)
    got_1 = np.asarray(desc(jnp.asarray(xyz_1, dtype=jnp.float64)))
    got_b = np.asarray(jax.vmap(desc)(jnp.asarray(xyz_b, dtype=jnp.float64)))
    np.testing.assert_allclose(got_1, ref_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_b, ref_b, rtol=1e-12, atol=1e-12)

    desc_f32 = PolynomialDescriptor.from_flat(
        B, s, alpha=1.2, decay_kernel=kernel, dtype=jnp.float32
    )
    assert desc_f32._plan.chosen_irred_backend == "star_chord"
    got_f32 = desc_f32(jnp.asarray(xyz_1, dtype=jnp.float32))
    assert got_f32.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got_f32), ref_1.astype(np.float32), rtol=1e-5, atol=1e-5)


def test_star_chord_hybrid_k5_fallback(monkeypatch):
    """Uncompiled 5-body K5 orbits route to star_chord+<fallback> with exact E/F/H parity."""
    import itertools

    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    seeds = _s5_s3_all_six_families_seeds() + [
        # K5 complete 5-clique on AAAAA (5 vertices, 10 edges -> uncompiled remainder)
        {(u, v): 1 for u in range(5) for v in range(u + 1, 5)},
        # Mixed-block K5 on AAAAB (5 vertices, 10 edges -> uncompiled remainder)
        {(u, v): 1 for u, v in itertools.combinations((0, 1, 2, 3, 5), 2)},
    ]
    B, s = _block_group_flat((5, 3), seeds)
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)
    plan = desc._plan
    assert plan.chosen_irred_backend.startswith("star_chord+")
    assert plan.star_chord_plan is not None
    assert plan.star_chord_plan.n_rem >= 2

    rng = np.random.default_rng(202)
    xyz = jnp.asarray(rng.uniform(0.9, 2.6, size=(8, 3)), dtype=jnp.float64)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.6, size=(3, 8, 3)), dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(desc(xyz)),
        _flat_eval_np(B, s, np.asarray(xyz), alpha=1.2),
        rtol=1e-12,
        atol=1e-12,
    )

    coeffs = jnp.asarray(rng.normal(0.0, 0.15, size=desc.feature_dim), dtype=jnp.float64)
    lin = PolynomialLinearModel(desc, coeffs=coeffs)

    def lin_e_ref(x):
        return jnp.dot(_flat_eval_jax(B, s, x, alpha=1.2), coeffs)

    e_lin, f_lin = lin.get_energy_and_forces(xyz)
    h_lin = lin.get_hessian(xyz)
    e_ref, g_ref = jax.value_and_grad(lin_e_ref)(xyz)
    h_ref = jax.hessian(lin_e_ref)(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_lin), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_lin), np.asarray(-g_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_lin), np.asarray(h_ref), rtol=1e-12, atol=1e-12)

    nn = PolynomialNeuralNetwork(desc, [12, 8], key=jax.random.PRNGKey(7))
    nn = nn.update_scaler(
        jax.vmap(desc)(xyz_b), jnp.linspace(-0.5, 0.5, 3, dtype=jnp.float64)
    )

    def nn_e_ref(x):
        feats = _flat_eval_jax(B, s, x, alpha=1.2)
        scaled = nn.scaler.rescale_p(feats[1:])
        return nn.scaler.unscale_V(nn.layers(scaled)[0])

    e_nn, f_nn = nn.get_energy_and_forces(xyz)
    h_nn = nn.get_hessian(xyz)
    e_nn_ref, g_nn_ref = jax.value_and_grad(nn_e_ref)(xyz)
    h_nn_ref = jax.hessian(nn_e_ref)(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_nn), np.asarray(e_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_nn), np.asarray(-g_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_nn), np.asarray(h_nn_ref), rtol=1e-12, atol=1e-12)


def test_star_chord_k4_clique_exact_parity_fp64_fp32_hessian(monkeypatch):
    """Native 6-edge K4 contraction compiles with n_rem==0, cond==1, exact FP64/FP32/E/F/H."""
    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    seeds = _s5_s3_all_six_families_seeds() + [
        # All-A K4 (d=6)
        {(0, 1): 1, (0, 2): 1, (0, 3): 1, (1, 2): 1, (1, 3): 1, (2, 3): 1},
        # Mixed AAAB K4 (d=6)
        {(0, 1): 1, (0, 2): 1, (0, 5): 1, (1, 2): 1, (1, 5): 1, (2, 5): 1},
        # Mixed AABB K4 with higher powers (d=8)
        {(0, 1): 2, (0, 5): 1, (0, 6): 1, (1, 5): 1, (1, 6): 1, (5, 6): 2},
        # All-A K4 (d=7)
        {(0, 1): 2, (0, 2): 1, (0, 3): 1, (1, 2): 1, (1, 3): 1, (2, 3): 1},
    ]
    B, s = _block_group_flat((5, 3), seeds)
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.3, dtype=jnp.float64)
    plan = desc._plan
    assert plan.chosen_irred_backend == "star_chord"
    assert plan.star_chord_plan is not None
    assert plan.star_chord_plan.n_rem == 0
    assert plan.star_chord_plan.family_counts.get("k4_e6", 0) == 4

    rng = np.random.default_rng(406)
    xyz = jnp.asarray(rng.uniform(0.9, 2.5, size=(8, 3)), dtype=jnp.float64)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.5, size=(3, 8, 3)), dtype=jnp.float64)
    ref = _flat_eval_np(B, s, np.asarray(xyz), alpha=1.3)
    np.testing.assert_allclose(np.asarray(desc(xyz)), ref, rtol=1e-12, atol=1e-12)

    # FP32 parity (zero subtraction -> condition number 1.0)
    desc_f32 = PolynomialDescriptor.from_flat(B, s, alpha=1.3, dtype=jnp.float32)
    assert desc_f32._plan.chosen_irred_backend == "star_chord"
    assert desc_f32._plan.star_chord_plan.n_rem == 0
    got_f32 = np.asarray(desc_f32(xyz.astype(jnp.float32)))
    np.testing.assert_allclose(got_f32, ref.astype(np.float32), rtol=1e-5, atol=1e-5)

    # Analytical E, F, H parity
    nn = PolynomialNeuralNetwork(desc, [12, 8], key=jax.random.PRNGKey(46))
    nn = nn.update_scaler(
        jax.vmap(desc)(xyz_b), jnp.linspace(-0.4, 0.4, 3, dtype=jnp.float64)
    )

    def nn_e_ref(x):
        feats = _flat_eval_jax(B, s, x, alpha=1.3)
        return nn.scaler.unscale_V(nn.layers(nn.scaler.rescale_p(feats[1:]))[0])

    e_nn, f_nn = nn.get_energy_and_forces(xyz)
    h_nn = nn.get_hessian(xyz)
    e_ref, g_ref = jax.value_and_grad(nn_e_ref)(xyz)
    h_ref = jax.hessian(nn_e_ref)(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_nn), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_nn), np.asarray(-g_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_nn), np.asarray(h_ref), rtol=1e-11, atol=1e-11)


def test_star_chord_partial_group_and_corrupted_orbit_rejection(monkeypatch):
    """Partial-symmetry groups and corrupted/incomplete orbits yield zero false compilations."""
    from jaxpip.descriptor._plan import CompiledBasisPlan
    from jaxpip.descriptor._star_chord import compile_star_chord_irred

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)

    # 1. Partial group G_2 = {id, (0<->1)(2<->3)} on 4 atoms (CO+CO dimer swap).
    tri4, _, _ = _pair_tri(4)
    g2_col_perms = _group_col_perms(4, [[0, 1, 2, 3], [1, 0, 3, 2]])
    g2_seeds = [
        {},
        {(0, 2): 1},
        {(0, 3): 1},
        {(0, 1): 1},
        {(2, 3): 1},
        {(0, 2): 2},
        {(0, 3): 2},
        {(0, 1): 1, (0, 2): 1},
        {(0, 2): 1, (0, 3): 1, (2, 3): 1},
    ]
    rows, segs = [], []
    for k, emap in enumerate(g2_seeds):
        e0 = np.zeros(6, dtype=np.uint8)
        for (u, v), p in emap.items():
            e0[tri4[u, v]] = p
        orb = np.unique(e0[g2_col_perms], axis=0)
        rows.append(orb)
        segs.append(np.full(orb.shape[0], k, dtype=np.int32))
    B_g2 = np.vstack(rows)
    s_g2 = np.concatenate(segs)
    orb_lens_g2 = np.bincount(s_g2).astype(np.int32)
    # Every length-2 irreducible orbit under G_2 must be rejected (cannot match S_block).
    irr_mask = s_g2 >= 5
    sc_g2 = compile_star_chord_irred(
        B_g2, orb_lens_g2, B_g2[irr_mask], orb_lens_g2[5:], dtype=jnp.float64
    )
    assert sc_g2 is None

    rng = np.random.default_rng(303)
    xyz4 = rng.uniform(0.8, 2.2, size=(4, 3))
    desc_g2 = PolynomialDescriptor.from_flat(B_g2, s_g2, alpha=1.2, dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(desc_g2(jnp.asarray(xyz4, dtype=jnp.float64))),
        _flat_eval_np(B_g2, s_g2, xyz4, alpha=1.2),
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Corrupted orbits on (5, 3): one missing a member (completeness check) and one
    # with a mutated row preserving orbit length (mandatory FP64 identity check).
    B_base, s_base = _block_group_flat((5, 3), _s5_s3_all_six_families_seeds())
    n_orbs = int(s_base.max()) + 1
    orbs = [B_base[s_base == k].copy() for k in range(n_orbs)]
    # Drop 1 row from orbit 7 (k3_e2, len 30 -> 29).
    orbs[7] = orbs[7][:-1]
    # Mutate the last row of orbit 10 (k3_e3, len 10) while keeping orbit_len == 10.
    orbs[10][-1] = 0
    orbs[10][-1, 0] = 3
    B_bad = np.vstack(orbs)
    s_bad = np.concatenate([np.full(o.shape[0], k, dtype=np.int32) for k, o in enumerate(orbs)])

    desc_bad = PolynomialDescriptor.from_flat(B_bad, s_bad, alpha=1.2, dtype=jnp.float64)
    plan_bad = desc_bad._plan
    # Both corrupted orbits must be rejected (either via hybrid fallback or full fallback).
    if plan_bad.star_chord_plan is not None:
        assert plan_bad.star_chord_plan.n_rem >= 2
    xyz8 = rng.uniform(0.8, 2.5, size=(8, 3))
    np.testing.assert_allclose(
        np.asarray(desc_bad(jnp.asarray(xyz8, dtype=jnp.float64))),
        _flat_eval_np(B_bad, s_bad, xyz8, alpha=1.2),
        rtol=1e-12,
        atol=1e-12,
    )


def test_star_chord_ad_hessian_jacfwd_and_onnx(monkeypatch):
    """Star-chord backend supports Linear/NN E, F, Hessian, jacfwd(vmap), and dynamic-batch ONNX."""
    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    B, s = _block_group_flat((5, 3), _s5_s3_all_six_families_seeds())
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)
    assert desc._plan.chosen_irred_backend == "star_chord"

    rng = np.random.default_rng(404)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.4, size=(4, 8, 3)), dtype=jnp.float64)
    xyz = xyz_b[0]

    # Forward-mode AD over vmap vs reverse-mode AD.
    jf = jax.jacfwd(jax.vmap(desc))(xyz_b)
    jr = jax.vmap(jax.jacrev(desc))(xyz_b)
    jf_diag = jnp.stack([jf[i, :, i] for i in range(4)], axis=0)
    np.testing.assert_allclose(np.asarray(jf_diag), np.asarray(jr), rtol=1e-12, atol=1e-12)

    # Linear & PIP-NN E, F, Hessian vs exact flat-basis reference.
    coeffs = jnp.asarray(rng.normal(0.0, 0.2, size=desc.feature_dim), dtype=jnp.float64)
    lin = PolynomialLinearModel(desc, coeffs=coeffs)

    def lin_e_ref(x):
        return jnp.dot(_flat_eval_jax(B, s, x, alpha=1.2), coeffs)

    e_lin = lin.get_energy(xyz)
    e_lin2, f_lin = lin.get_energy_and_forces(xyz)
    h_lin = lin.get_hessian(xyz)
    e_ref, g_ref = jax.value_and_grad(lin_e_ref)(xyz)
    h_ref = jax.hessian(lin_e_ref)(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_lin), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_lin2), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_lin), np.asarray(-g_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_lin), np.asarray(h_ref), rtol=1e-12, atol=1e-12)

    nn = PolynomialNeuralNetwork(desc, [12, 8], key=jax.random.PRNGKey(13))
    nn = nn.update_scaler(
        jax.vmap(desc)(xyz_b), jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float64)
    )

    def nn_e_ref(x):
        feats = _flat_eval_jax(B, s, x, alpha=1.2)
        scaled = nn.scaler.rescale_p(feats[1:])
        return nn.scaler.unscale_V(nn.layers(scaled)[0])

    e_nn = nn.get_energy(xyz)
    e_nn2, f_nn = nn.get_energy_and_forces(xyz)
    h_nn = nn.get_hessian(xyz)
    e_nn_ref, g_nn_ref = jax.value_and_grad(nn_e_ref)(xyz)
    h_nn_ref = jax.hessian(nn_e_ref)(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_nn), np.asarray(e_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_nn2), np.asarray(e_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_nn), np.asarray(-g_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_nn), np.asarray(h_nn_ref), rtol=1e-12, atol=1e-12)

    # Strict FP64 single & dynamic-batch ONNX export parity (desc, Linear E+F, NN E+F).
    try:
        import jax2onnx
        import onnxruntime as ort
    except ImportError:
        return

    xyz_np = np.asarray(xyz, dtype=np.float64)
    xyz_b_np = np.asarray(xyz_b, dtype=np.float64)
    onnx_cases = [
        (desc, [(8, 3)], [xyz_np]),
        (jax.vmap(desc), [("B", 8, 3)], [xyz_b_np[:1], xyz_b_np]),
        (lin.get_energy_and_forces, [(8, 3)], [xyz_np]),
        (jax.vmap(lin.get_energy_and_forces), [("B", 8, 3)], [xyz_b_np[:1], xyz_b_np]),
        (nn.get_energy_and_forces, [(8, 3)], [xyz_np]),
        (jax.vmap(nn.get_energy_and_forces), [("B", 8, 3)], [xyz_b_np[:1], xyz_b_np]),
    ]
    for fn, inp_spec, test_xs in onnx_cases:
        refs = [
            tuple(np.asarray(t) for t in r) if isinstance(r, tuple) else (np.asarray(r),)
            for r in (fn(jnp.asarray(x, dtype=jnp.float64)) for x in test_xs)
        ]
        proto = jax2onnx.to_onnx(
            eqx.filter_jit(lambda x, _f=fn: _f(x)),
            inp_spec,
            enable_double_precision=True,
        )
        _assert_strict_fp64_onnx(proto)
        sess = ort.InferenceSession(proto.SerializeToString())
        in_name = sess.get_inputs()[0].name
        for x_np, ref in zip(test_xs, refs):
            out_ort = sess.run(None, {in_name: x_np})
            assert len(out_ort) == len(ref)
            for o, r in zip(out_ort, ref):
                assert o.dtype == np.float64
                np.testing.assert_allclose(o, r, rtol=1e-12, atol=1e-12)


def test_gpu_adaptive_star_chord_batch_dispatch(monkeypatch):
    """Default 20k threshold keeps tiny bases on scan/xla; GPU adaptive wrapper splits small vs large batches."""
    from jaxpip.descriptor._plan import CompiledBasisPlan, _build_gpu_adaptive_star_chord

    B, s = _block_group_flat((5, 3), _s5_s3_all_six_families_seeds())
    # Default threshold (20_000) keeps small (M < 20k) bases on flat scan/xla.
    desc_default = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)
    assert desc_default._plan.chosen_irred_backend != "star_chord"

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    desc_sc = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)
    sc_fn = desc_sc._plan.star_chord_plan.eval_fn

    seen = {"fwd_batches": [], "bwd_batches": []}

    class _MockSmallEval:
        def eval_2d_fwd(self, y_2d):
            seen["fwd_batches"].append(int(y_2d.shape[0]))
            return sc_fn(y_2d)

        def eval_2d_bwd(self, y_2d, gp_2d):
            seen["bwd_batches"].append(int(y_2d.shape[0]))
            _, vjp_fn = jax.vjp(sc_fn, y_2d)
            return vjp_fn(gp_2d)[0]

        def __call__(self, y):
            seen["fwd_batches"].append(int(y.shape[0]))
            return sc_fn(y)

    adaptive = _build_gpu_adaptive_star_chord(sc_fn, _MockSmallEval(), min_sc_batch=8)
    rng = np.random.default_rng(505)
    y_all = jnp.asarray(rng.uniform(0.25, 0.9, size=(12, B.shape[1])), dtype=jnp.float64)
    w = jnp.asarray(rng.normal(0.0, 0.2, size=desc_sc._plan.n_irr_orbits), dtype=jnp.float64)

    # B = 1 and B = 4 (< 8) route through small_eval; B = 12 (>= 8) routes through sc_fn directly.
    v1, g1 = jax.value_and_grad(lambda y: jnp.dot(adaptive(y), w))(y_all[0])
    v4, g4 = jax.vmap(jax.value_and_grad(lambda y: jnp.dot(adaptive(y), w)))(y_all[:4])
    assert 1 in seen["fwd_batches"] and 1 in seen["bwd_batches"]
    assert 4 in seen["fwd_batches"] and 4 in seen["bwd_batches"]

    v12, g12 = jax.vmap(jax.value_and_grad(lambda y: jnp.dot(adaptive(y), w)))(y_all)
    assert 12 not in seen["fwd_batches"] and 12 not in seen["bwd_batches"]
    p12_direct = adaptive(y_all)
    assert 12 not in seen["fwd_batches"]
    np.testing.assert_allclose(np.asarray(p12_direct), np.asarray(sc_fn(y_all)), rtol=1e-12, atol=1e-12)

    v_ref, g_ref = jax.vmap(jax.value_and_grad(lambda y: jnp.dot(sc_fn(y), w)))(y_all)
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v_ref[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g_ref[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(v4), np.asarray(v_ref[:4]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(g4), np.asarray(g_ref[:4]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(v12), np.asarray(v_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(g12), np.asarray(g_ref), rtol=1e-12, atol=1e-12)

_ETHANOL_NPZ = os.path.expanduser("~/SC-PIP-NN/rmd17_bases/ethanol_d4k4.npz")


def _mock_gpu_plan(backend, m, n_atoms, num_dist, m_irr=None, steps=1):
    """A real small plan whose bookkeeping is patched to a synthetic GPU-sized basis."""
    plan = PolynomialDescriptor.from_flat(*_flat_form(generate((3, 2), 4)))._plan
    plan._gpu_1wave_E_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    plan._gpu_1wave_seg = jnp.zeros((1,), dtype=jnp.int32)
    plan.chosen_irred_backend = backend
    plan.basis_info = BasisInfo(
        num_atoms=n_atoms, num_flat_mono=m, num_poly=plan.num_poly, max_degree=4
    )
    plan.num_atoms = n_atoms
    plan.num_dist = num_dist
    plan.m_irr_total = m // 2 if m_irr is None else m_irr
    plan.compiled_steps = [None] * steps
    return plan


@pytest.mark.parametrize(
    "dtype,m,n_atoms,num_dist,expected",
    [
        (jnp.float64, 61_601, 12, 66, False),  # benzene keeps Star-Chord in FP64
        (jnp.float32, 61_601, 12, 66, True),  # benzene: 36 * 61_601 * 66 = 1.46e8
        (jnp.float32, 261_268, 12, 66, False),  # 36 * 261_268 * 66 = 6.2e8 > 5e8
        (jnp.float32, 2_000_000, 21, 210, False),  # aspirin-like
    ],
)
def test_gpu_1wave_hessian_routing_star_chord(dtype, m, n_atoms, num_dist, expected):
    plan = _mock_gpu_plan("star_chord", m, n_atoms, num_dist)
    assert plan._should_use_gpu_1wave_hessian(dtype) is expected


def test_gpu_1wave_hessian_routing_other_backends():
    """pallas follows the 512 MB tangent guard, xla delegates, CPU (no 1-wave arrays) is False."""
    # a5b2c_full_d5-like (N = 8, D = 28 > 3N = 24): 24 * 237_336 * 4 = 22.8 MB / 45.6 MB.
    a5 = _mock_gpu_plan("pallas", 237_336, 8, 28)
    assert a5._should_use_gpu_1wave_hessian(jnp.float32) is True
    assert a5._should_use_gpu_1wave_hessian(jnp.float64) is True
    # ch4-like (N = 5, D = 10 <= 3N): n_cols = D = 10.  uracil (N = 12, D = 66 > 3N) clips to n_cols = 36.
    small_d = _mock_gpu_plan("pallas", 5_521, 5, 10)
    assert small_d._should_use_gpu_1wave_hessian(jnp.float64) is True
    uracil_like = _mock_gpu_plan("pallas", 17_130, 12, 66)
    assert uracil_like._should_use_gpu_1wave_hessian(jnp.float64) is True
    assert uracil_like._should_use_gpu_1wave_hessian(jnp.float32) is True
    # Huge basis: 24 * 6_000_000 * 4 = 576 MB > 512 MB.
    huge = _mock_gpu_plan("pallas", 6_000_000, 8, 28)
    assert huge._should_use_gpu_1wave_hessian(jnp.float32) is False
    assert huge._should_use_gpu_1wave_hessian(jnp.float64) is False
    # Hybrid Star-Chord + pallas remainder with no SC savings falls through to the tangent guard.
    hybrid = _mock_gpu_plan("star_chord+pallas", 237_336, 8, 28)
    assert hybrid._should_use_gpu_1wave_hessian(jnp.float32) is True
    # Hybrid Star-Chord + pallas with real SC elimination (rem_m <= M/2) keeps
    # the compressed Star-Chord + GPU u-space remainder path instead of 1-wave.
    hybrid_sc = _mock_gpu_plan("star_chord+pallas", 749_398, 9, 36, m_irr=300_000)
    hybrid_sc.star_chord_plan = object()
    hybrid_sc.m_sc_saved = 293_000  # rem_m = 7_000 <= M/2
    assert hybrid_sc._should_use_gpu_1wave_hessian(jnp.float64) is False
    # If Star-Chord eliminated little and rem_m > M/2, 1-wave still wins (within 512 MB guard).
    hybrid_low = _mock_gpu_plan("star_chord+pallas", 1_344_904, 8, 28, m_irr=1_200_000)
    hybrid_low.star_chord_plan = object()
    hybrid_low.m_sc_saved = 70_000  # rem_m = 1_130_000 > M/2
    assert hybrid_low._should_use_gpu_1wave_hessian(jnp.float64) is True
    # xla delegates to _should_use_gpu_1wave(1, dt).
    xla_plan = _mock_gpu_plan("xla", 1_001, 5, 10, m_irr=311)
    for dt in (jnp.float64, jnp.float32):
        assert (
            xla_plan._should_use_gpu_1wave_hessian(dt)
            is xla_plan._should_use_gpu_1wave(1, dt)
        )
    # Plan without 1-wave arrays (e.g. CPU or M > 400k) -> False whatever the backend.
    no_1wave = PolynomialDescriptor.from_flat(*_flat_form(generate((3, 2), 4)))._plan
    no_1wave._gpu_1wave_E_u8 = None
    for backend in ("star_chord", "pallas", "xla"):
        no_1wave.chosen_irred_backend = backend
        assert no_1wave._should_use_gpu_1wave_hessian(jnp.float64) is False
        assert no_1wave._should_use_gpu_1wave_hessian(jnp.float32) is False


@pytest.mark.parametrize("kernel", ["morse", "reciprocal"])
@pytest.mark.parametrize(
    "atom_counts,degree", [((3, 2), 4), ((2, 1, 1, 1, 1, 1, 1), 2)], ids=["D_le_3N", "D_gt_3N"]
)
def test_gpu_1wave_hessian_numerical_parity(kernel, atom_counts, degree):
    """B = 1 Hessian on the simulated 1-wave path matches the pure-LAX Hessian for both models.

    ``(3, 2)`` has N = 5, D = 10 <= 3N (Jacobian-projection branch of
    ``energy_forces_and_hessian_from_u_1wave``).  ``(2, 1, 1, 1, 1, 1, 1)`` has N = 8, D = 28 > 3N,
    the generic ``jax.hessian`` branch used by ``a5b2c_full_d5`` (D = 28 > 24) and ``benzene``
    (D = 66 > 36).
    """
    rng = np.random.default_rng(777)
    B, s = _flat_form(generate(atom_counts, degree))
    n_atoms = sum(atom_counts)
    xyz_np = rng.uniform(0.9, 2.2, (4, n_atoms, 3))
    with jax.default_matmul_precision("highest"):
        for dt in (jnp.float64, jnp.float32):
            desc = PolynomialDescriptor.from_flat(
                B, s, alpha=1.2, decay_kernel=kernel, dtype=dt
            )
            plan = desc._plan
            xyz = jnp.asarray(xyz_np[0]).astype(dt)
            xb = jnp.asarray(xyz_np).astype(dt)
            coeffs = jnp.asarray(rng.normal(0, 0.2, desc.feature_dim)).astype(dt)
            lin = PolynomialLinearModel(desc, coeffs=coeffs)
            nn = PolynomialNeuralNetwork(desc, [8], key=jax.random.PRNGKey(6))
            nn = nn.update_scaler(jax.vmap(desc)(xb), jnp.linspace(-1.0, 1.0, 4).astype(dt))

            # Independent flat-basis reference energies (no plan readout involved).
            def lin_e(x):
                return jnp.dot(_flat_eval_jax(B, s, x, alpha=1.2, kernel=kernel), coeffs)

            def nn_e(x):
                feats = _flat_eval_jax(B, s, x, alpha=1.2, kernel=kernel)
                return nn.scaler.unscale_V(nn.layers(nn.scaler.rescale_p(feats[1:]))[0])

            n_dof = 3 * n_atoms
            h_lin_ref = jax.hessian(lin_e)(xyz).reshape(n_dof, n_dof)
            h_nn_ref = jax.hessian(nn_e)(xyz).reshape(n_dof, n_dof)

            plan._gpu_1wave_E_u8 = jnp.asarray(B, dtype=jnp.uint8)
            plan._gpu_1wave_seg = jnp.asarray(s, dtype=jnp.int32)
            plan._gpu_1wave_E_dtype = None
            assert plan._should_use_gpu_1wave_hessian(dt) is True
            try:
                h_lin = lin.get_hessian(xyz)
                h_nn = nn.get_hessian(xyz)
            finally:
                plan._gpu_1wave_E_u8 = None
                plan._gpu_1wave_seg = None

            tol = 1e-13 if dt == jnp.float64 else 1e-4
            assert np.asarray(h_lin).shape == (n_dof, n_dof)
            np.testing.assert_allclose(
                np.asarray(h_lin), np.asarray(h_lin_ref), rtol=tol, atol=tol
            )
            np.testing.assert_allclose(
                np.asarray(h_nn), np.asarray(h_nn_ref), rtol=tol, atol=tol
            )


@pytest.mark.skipif(not os.path.exists(_ETHANOL_NPZ), reason="ethanol_d4k4.npz basis not available")
def test_lazy_star_chord_hessian_ethanol():
    """Bases with 1_024 <= M_irr < 20_000 compile Star-Chord lazily on first pure-LAX use."""
    from jaxpip.descriptor._plan import _pallas_triton_supported

    desc = PolynomialDescriptor.from_file(_ETHANOL_NPZ)
    plan = desc._plan
    expected_backend = "pallas" if (plan.platform == "gpu" and _pallas_triton_supported()) else "cpu_scan"
    # Zero eager Init overhead: nothing is compiled until a Hessian / jacfwd / ONNX call asks.
    assert plan.chosen_irred_backend == expected_backend
    assert plan.star_chord_plan is None
    assert plan._eval_irred_pure_fn_cache is None
    assert plan.m_irr_total == 4_686

    rng = np.random.default_rng(808)
    xyz_np = rng.uniform(1.0, 2.0, (4, plan.num_atoms, 3))
    xyz = jnp.asarray(xyz_np[0])
    coeffs = jnp.asarray(rng.normal(0.0, 0.2, desc.feature_dim))
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    nn = PolynomialNeuralNetwork(desc, [8], key=jax.random.PRNGKey(9))
    nn = nn.update_scaler(jax.vmap(desc)(jnp.asarray(xyz_np)), jnp.linspace(-1.0, 1.0, 4))

    B, s = plan.raw_flat_u8, np.repeat(np.arange(plan.raw_orbit_len.size), plan.raw_orbit_len)
    n_dof = 3 * plan.num_atoms

    def lin_e(x):
        return jnp.dot(_flat_eval_jax(B, s, x, alpha=desc.alpha), coeffs)

    def nn_e(x):
        feats = _flat_eval_jax(B, s, x, alpha=desc.alpha)
        return nn.scaler.unscale_V(nn.layers(nn.scaler.rescale_p(feats[1:]))[0])

    # 1e-12 is the round-off floor of the flat reference on this basis: the previous
    # chunked-scan evaluator deviates from it by the same amount.
    h_lin = lin.get_hessian(xyz)
    if plan.platform != "gpu":
        assert plan._eval_irred_pure_fn_cache is not None
    else:
        # On GPU, B=1 Hessian takes the 1-wave fast path; also verify lazy Star-Chord pure-LAX.
        pure_fn = plan.eval_irred_pure_fn
        assert pure_fn is not None and plan._eval_irred_pure_fn_cache is pure_fn
        y = plan.coords_to_y(xyz)
        np.testing.assert_allclose(
            np.asarray(plan.eval_y(y, pure_lax=True)),
            np.asarray(_flat_eval_jax(B, s, xyz, alpha=desc.alpha)),
            rtol=1e-12, atol=1e-12,
        )
    np.testing.assert_allclose(
        np.asarray(h_lin), np.asarray(jax.hessian(lin_e)(xyz).reshape(n_dof, n_dof)),
        rtol=1e-12, atol=1e-12,
    )

    h_nn = nn.get_hessian(xyz)
    np.testing.assert_allclose(
        np.asarray(h_nn), np.asarray(jax.hessian(nn_e)(xyz).reshape(n_dof, n_dof)),
        rtol=1e-12, atol=1e-12,
    )
    # The lazy compile only fills the pure-LAX cache; the Init-time backend label is unchanged.
    assert plan.chosen_irred_backend == expected_backend
    assert plan.star_chord_plan is None


def test_eval_irred_pure_fn_eager_hybrid_branch(monkeypatch):
    """An eager ``star_chord+<fallback>`` plan (sc_fn already set) builds its pure-LAX remainder
    on first use instead of raising, and the stitched evaluator is exact."""
    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    seeds = _s5_s3_all_six_families_seeds() + [
        # K5 5-clique: not compiled by Star-Chord, so it lands in the remainder.
        {(u, v): 1 for u in range(5) for v in range(u + 1, 5)},
    ]
    B, s = _block_group_flat((5, 3), seeds)
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)
    plan = desc._plan
    assert plan.chosen_irred_backend.startswith("star_chord+")
    sc = plan.star_chord_plan
    assert sc is not None and sc.n_rem >= 1
    # Force the deferred eager-hybrid path (sc_fn already set, rem_pure built lazily).
    if plan._irr_pure_build_args is None:
        n_orb = int(s.max()) + 1
        orb_lens_all = np.bincount(s, minlength=n_orb).astype(np.int32)
        offs_all = np.zeros(n_orb + 1, dtype=np.int64)
        np.cumsum(orb_lens_all, out=offs_all[1:])
        irr_slices = [B[offs_all[k] : offs_all[k + 1]] for k in range(n_orb) if int(B[offs_all[k]].sum()) >= 2]
        irr_lens = np.array([sl.shape[0] for sl in irr_slices], dtype=np.int32)
        irr_exps = np.vstack(irr_slices)
        rem_exps = irr_exps[sc.rem_rows]
        rem_lens = irr_lens[sc.rem_slots]
        rem_max_d = max(1, int(rem_exps.sum(axis=1).max()))
        plan._eval_irred_pure_fn_cache = None
        plan._irr_pure_build_args = (
            "cpu_scan",
            (rem_exps, rem_lens, rem_max_d, int(rem_lens.sum())),
            sc.eval_fn,
            jnp.asarray(sc.stitch_perm, dtype=jnp.int32),
        )

    args = plan._irr_pure_build_args
    assert args is not None and args[2] is not None  # eager hybrid arrives with sc_fn already set
    assert plan._eval_irred_pure_fn_cache is None

    rem_backend, (exps_u8, orb_lens, max_deg, m_tot), sc_fn, stitch_j = args
    assert rem_backend in ("cpu_scan", "pallas") and m_tot == int(orb_lens.sum()) == exps_u8.shape[0]
    pure = plan.eval_irred_pure_fn
    assert pure is not None and pure is plan.eval_irred_pure_fn  # built once, then cached
    assert plan._eval_irred_pure_fn_cache is pure

    # Reference in irreducible-orbit order: Star-Chord slots, then remainder slots, then the
    # plan's own stitch permutation puts everything back into the plan's orbit order.
    rng = np.random.default_rng(818)
    y = jnp.asarray(rng.uniform(0.3, 0.9, B.shape[1]))
    offs = np.zeros(orb_lens.size + 1, dtype=np.int64)
    np.cumsum(orb_lens, out=offs[1:])
    logy = np.log(np.asarray(y, dtype=np.float64))
    rem_ref = np.array(
        [
            np.exp(exps_u8[offs[k] : offs[k + 1]].astype(np.float64) @ logy).sum()
            for k in range(orb_lens.size)
        ]
    )
    ref = np.asarray(jnp.concatenate([sc_fn(y), jnp.asarray(rem_ref)], axis=-1))[np.asarray(stitch_j)]
    np.testing.assert_allclose(np.asarray(pure(y)), ref, rtol=1e-12, atol=1e-12)

    # Downstream: the stitched evaluator drives an exact linear Hessian.
    coeffs = jnp.asarray(rng.normal(0.0, 0.15, desc.feature_dim))
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    xyz = jnp.asarray(rng.uniform(0.9, 2.6, (8, 3)))
    h_ref = jax.hessian(
        lambda x: jnp.dot(_flat_eval_jax(B, s, x, alpha=1.2), coeffs)
    )(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(lin.get_hessian(xyz)), np.asarray(h_ref), rtol=1e-12, atol=1e-12)



def test_pure_lax_chunked_irred_flat_small_basis(monkeypatch):
    """For 0 < M <= 32_768 the pure-LAX evaluator is scan-free (flat gather-product + sorted
    segment_sum) and matches the chunked scan on value / grad / Hessian, including y = 0."""
    from jaxpip.descriptor import _plan as plan_mod

    rng = np.random.default_rng(909)
    B, s = _flat_form(generate((4, 2), 4))
    # Drop the constant orbit: every remaining orbit depends on y, so y = 0 is a real edge
    # case (all degree >= 2 monomials are exactly 0 and only degree-1 monomials survive).
    keep = s != 0
    B, s = B[keep], s[keep] - 1
    n_orb = int(s.max()) + 1
    orb_lens = np.bincount(s, minlength=n_orb).astype(np.int32)
    max_deg = int(B.sum(axis=1).max())
    assert 0 < B.shape[0] <= 32_768

    flat_fn = build_pure_lax_chunked_irred(B, orb_lens, max_deg, jnp.float64)
    zero = jnp.zeros(B.shape[1])
    flat_prims = [e.primitive.name for e in jax.make_jaxpr(flat_fn)(zero).jaxpr.eqns]
    assert "scan" not in flat_prims and "scatter-add" in flat_prims

    # The same basis forced down the chunked lax.scan branch kept for M > 32_768.
    monkeypatch.setattr(plan_mod, "_PURE_LAX_FLAT_MAX_MONOS", 0)
    scan_fn = build_pure_lax_chunked_irred(B, orb_lens, max_deg, jnp.float64)
    monkeypatch.undo()
    scan_prims = [e.primitive.name for e in jax.make_jaxpr(scan_fn)(zero).jaxpr.eqns]
    assert scan_prims.count("scan") == 1

    def ref_np(y):
        # Direct exponentiation (no logarithms), so y = 0 is exact.
        y = np.asarray(y, dtype=np.float64)
        mono = np.ones(B.shape[0])
        for d in range(B.shape[1]):
            mono = mono * np.power(y[d], B[:, d])
        return np.bincount(s, weights=mono, minlength=n_orb)

    w = jnp.asarray(rng.normal(0.0, 1.0, n_orb))
    for y in (jnp.asarray(rng.uniform(0.3, 0.9, B.shape[1])), zero):
        got = np.asarray(flat_fn(y))
        np.testing.assert_allclose(got, ref_np(y), rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(got, np.asarray(scan_fn(y)), rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(
            np.asarray(jax.jacfwd(flat_fn)(y)), np.asarray(jax.jacfwd(scan_fn)(y)), rtol=1e-13, atol=1e-15
        )
        g_flat = jax.grad(lambda v: jnp.dot(flat_fn(v), w))(y)
        g_scan = jax.grad(lambda v: jnp.dot(scan_fn(v), w))(y)
        np.testing.assert_allclose(np.asarray(g_flat), np.asarray(g_scan), rtol=1e-13, atol=1e-15)
        h_flat = jax.hessian(lambda v: jnp.dot(flat_fn(v), w))(y)
        h_scan = jax.hessian(lambda v: jnp.dot(scan_fn(v), w))(y)
        np.testing.assert_allclose(np.asarray(h_flat), np.asarray(h_scan), rtol=1e-13, atol=1e-14)
    # y = 0: only the degree-1 part of each orbit survives and the Hessian is finite.
    np.testing.assert_array_equal(np.asarray(flat_fn(zero)), ref_np(zero))
    assert np.all(np.isfinite(np.asarray(jax.hessian(lambda v: jnp.dot(flat_fn(v), w))(zero))))

    # Batched leading axes (as produced by vmap / jax.hessian) are reduced along the last axis.
    xb = jnp.asarray(rng.uniform(0.3, 0.9, (5, B.shape[1])))
    np.testing.assert_allclose(
        np.asarray(jax.vmap(flat_fn)(xb)), np.asarray(jax.vmap(scan_fn)(xb)), rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        np.asarray(jax.jacfwd(flat_fn)(xb)), np.asarray(jax.jacfwd(scan_fn)(xb)), rtol=1e-13, atol=1e-15
    )

    # m_total == 0 is safe.
    fn0 = build_pure_lax_chunked_irred(
        np.zeros((0, B.shape[1]), dtype=np.uint8), np.zeros(0, dtype=np.int32), 0, jnp.float64
    )
    assert np.asarray(fn0(zero)).shape == (0,)
    # M > 32_768 still takes the chunked scan and stays exact.
    n_big = 32_769
    exps_big = np.zeros((n_big, 2), dtype=np.uint8)
    exps_big[:, 0] = 1
    big_fn = build_pure_lax_chunked_irred(
        exps_big, np.array([n_big], dtype=np.int32), 1, jnp.float64
    )
    big_prims = [e.primitive.name for e in jax.make_jaxpr(big_fn)(jnp.zeros(2)).jaxpr.eqns]
    assert big_prims.count("scan") == 1
    np.testing.assert_allclose(
        np.asarray(big_fn(jnp.asarray([0.5, 0.7]))), np.array([n_big * 0.5]), rtol=1e-14
    )


# ----------------------------------------------------------------------
# TF32 guard: invariant-ring / readout / 1-wave matmuls pin Precision.HIGHEST
# ----------------------------------------------------------------------


def _dot_general_precisions(root):
    """Precision params of every dot_general, recursing into nested sub-jaxprs."""
    found = []

    def visit(obj):
        if hasattr(obj, "jaxpr") and hasattr(obj, "consts"):  # ClosedJaxpr
            visit(obj.jaxpr)
        elif hasattr(obj, "eqns"):  # Jaxpr
            for eqn in obj.eqns:
                if eqn.primitive.name == "dot_general":
                    found.append(eqn.params["precision"])
                for v in eqn.params.values():
                    visit(v)
        elif isinstance(obj, (tuple, list)):
            for v in obj:
                visit(v)

    visit(root)
    return found


def test_highest_precision_dot_general_in_jaxpr():
    """_eval_core / eval_y / readout_from_y_prepared / _eval_p_from_u_1wave must emit
    Precision.HIGHEST on every dot_general so TF32 cannot silently trigger on GPU."""
    from jaxpip.descriptor._plan import build_xla_scatter_free_irred

    basis = generate((4, 1), 5)
    desc = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)
    plan = desc._plan
    assert len(plan.compiled_steps) >= 1

    rng = np.random.default_rng(123)
    y = jnp.asarray(rng.uniform(0.3, 0.9, plan.num_dist))
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)

    def assert_all_highest(fn, *args):
        precs = _dot_general_precisions(jax.make_jaxpr(fn)(*args))
        assert precs, "expected at least one dot_general in the jaxpr"
        assert all(p == highest for p in precs), precs

    assert_all_highest(lambda v: plan._eval_core(v)[0], y)
    assert_all_highest(plan.eval_y, y)

    # Folded readout (p_run @ A_pre + top_info[0] @ A_top) and direct readout.
    coeffs = jnp.asarray(rng.normal(0, 0.2, desc.feature_dim))
    prep_folded = plan.prepare_readout_weights(coeffs)
    assert prep_folded[0] == "folded"
    assert_all_highest(lambda v: plan.readout_from_y_prepared(v, prep_folded), y)
    n_sol_top = plan.compiled_steps[-1][4].shape[1]
    prep_direct = plan.prepare_readout_weights(
        jnp.asarray(rng.normal(0, 0.2, (desc.feature_dim, n_sol_top)))
    )
    assert prep_direct[0] == "direct"
    assert_all_highest(lambda v: plan.readout_from_y_prepared(v, prep_direct), y)

    # Simulated GPU 1-wave arrays: both E @ u and E @ u.T must stay HIGHEST.
    plan._gpu_1wave_E_u8 = jnp.asarray(desc.basis_matrix)
    plan._gpu_1wave_seg = jnp.asarray(desc.poly_seg_ids)
    xyz_b = jnp.asarray(rng.uniform(0.7, 2.2, (4, 5, 3)))
    u_b = plan._coords_to_u(xyz_b)
    assert_all_highest(plan._eval_p_from_u_1wave, u_b[0])
    assert_all_highest(plan._eval_p_from_u_1wave, u_b)

    # XLA scatter-free evaluator: forward orbit sum and its JVP-rule matmul.
    exps = np.asarray([m for orb in basis for m in orb], dtype=np.uint8)
    lens = np.asarray([len(orb) for orb in basis], dtype=np.int32)
    xla_fn = build_xla_scatter_free_irred(exps, lens, max_deg=5, dtype=jnp.float64)
    assert_all_highest(xla_fn, y)
    assert_all_highest(lambda v: jax.jvp(xla_fn, (v,), (jnp.ones_like(v),))[1], y)

    # Full Linear and PIP-NN E / E+F / Hessian paths (including hidden layers & S_inc).
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    nn = PolynomialNeuralNetwork(desc, [12, 8], key=jax.random.PRNGKey(29))
    xyz1 = xyz_b[0]
    assert_all_highest(lin.get_energy_and_forces, xyz1)
    assert_all_highest(lin.get_hessian, xyz1)
    assert_all_highest(nn.get_energy, xyz1)
    assert_all_highest(nn.get_energy_and_forces, xyz1)
    assert_all_highest(nn.get_hessian, xyz1)


def test_checkpoint_basis_fingerprint_match_mismatch_legacy(tmp_path):
    """save() records basis_sha256; from_file verifies it across .json.gz / .npz,
    rejects mismatched or reordered bases, and still loads legacy checkpoints."""
    import hashlib

    basis = generate((3, 2), 3)
    B, s = _flat_form(basis)
    npz_path = _write_npz(tmp_path / "basis.npz", B=B, s=s)
    json_path = str(tmp_path / "basis.json.gz")
    with gzip.open(json_path, "wt") as f:
        json.dump(basis, f)

    desc = PolynomialDescriptor.from_file(json_path)
    plan = desc._plan
    # Lazy: nothing computed until requested, then cached on the plan.
    assert plan._basis_fingerprint is None
    fp = plan.basis_fingerprint()
    assert plan._basis_fingerprint == fp
    assert plan.basis_fingerprint() == fp

    # Exact digest format: shape header | uint8 B bytes | int32 orbit lengths.
    h = hashlib.sha256()
    orbit_len = np.asarray([len(orb) for orb in basis], dtype=np.int32)
    h.update(f"{B.shape[0]}:{B.shape[1]}:{orbit_len.shape[0]}|".encode("ascii"))
    h.update(np.ascontiguousarray(B, dtype=np.uint8).tobytes())
    h.update(np.ascontiguousarray(orbit_len, dtype=np.int32).tobytes())
    assert fp == h.hexdigest()
    # The same basis loaded from .npz has the identical fingerprint.
    assert PolynomialDescriptor.from_file(npz_path)._plan.basis_fingerprint() == fp

    rng = np.random.default_rng(5)
    coeffs = jnp.asarray(rng.normal(0, 0.2, desc.feature_dim))
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    nn = PolynomialNeuralNetwork(desc, [8], key=jax.random.PRNGKey(1))
    lin_file = lin.save(str(tmp_path / "lin.eqx"))
    nn_file = nn.save(str(tmp_path / "nn.eqx"))
    for path in (lin_file, nn_file):
        with open(path, "rb") as f:
            hp = json.loads(f.readline().decode("utf-8"))
        assert hp["basis_sha256"] == fp

    # Matching basis reloads identically from both .json.gz and .npz.
    xyz = jnp.asarray(rng.uniform(0.7, 2.2, (5, 3)))
    for basis_file in (json_path, npz_path):
        lin_l = PolynomialLinearModel.from_file(basis_file, lin_file)
        nn_l = PolynomialNeuralNetwork.from_file(basis_file, nn_file)
        np.testing.assert_allclose(
            np.asarray(lin_l.get_energy(xyz)), np.asarray(lin.get_energy(xyz)),
            rtol=1e-13, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(nn_l.get_energy(xyz)), np.asarray(nn.get_energy(xyz)),
            rtol=1e-13, atol=1e-13,
        )

    # Mismatched basis (different degree) and reordered basis both raise ValueError.
    other_path = str(tmp_path / "other.json.gz")
    with gzip.open(other_path, "wt") as f:
        json.dump(generate((3, 2), 4), f)
    reorder_path = str(tmp_path / "reorder.json.gz")
    with gzip.open(reorder_path, "wt") as f:
        json.dump(basis[::-1], f)
    for bad_path in (other_path, reorder_path):
        with pytest.raises(ValueError, match="basis mismatch"):
            PolynomialLinearModel.from_file(bad_path, lin_file)
        with pytest.raises(ValueError, match="basis mismatch"):
            PolynomialNeuralNetwork.from_file(bad_path, nn_file)

    # Legacy checkpoints without basis_sha256 still load (backward compatible).
    for src, legacy_name, cls, ref in (
        (lin_file, "lin_legacy.eqx", PolynomialLinearModel, lin),
        (nn_file, "nn_legacy.eqx", PolynomialNeuralNetwork, nn),
    ):
        with open(src, "rb") as f:
            hp = json.loads(f.readline().decode("utf-8"))
            rest = f.read()
        del hp["basis_sha256"]
        legacy_file = str(tmp_path / legacy_name)
        with open(legacy_file, "wb") as f:
            f.write((json.dumps(hp) + "\n").encode("utf-8"))
            f.write(rest)
        model_l = cls.from_file(json_path, legacy_file)
        np.testing.assert_allclose(
            np.asarray(model_l.get_energy(xyz)), np.asarray(ref.get_energy(xyz)),
            rtol=1e-13, atol=1e-13,
        )


def test_lazy_properties_inside_jit_vmap_jacfwd_no_tracer_leak(monkeypatch):
    """First-touch lazy pure-LAX Star-Chord / chunked / basis_matrix caches inside
    jax.jit must never leak DynamicJaxprTracer across calls."""
    from jaxpip.descriptor._plan import CompiledBasisPlan, _pallas_triton_supported

    # Build a fast, self-contained S6 x S4 basis with m_irr > 8192 (so CPU picks
    # cpu_scan with deferred lazy eval_irred_pure_fn) and M < 20_000 (so eager
    # Star-Chord is skipped at __init__, matching benzene/ethanol-class bases).
    n = 10
    tri, iu, ju = _pair_tri(n)
    swaps = [(i, i + 1) for i in range(5)] + [(i, i + 1) for i in range(6, 9)]
    col_swaps = []
    for u, v in swaps:
        p = np.arange(n)
        p[u], p[v] = v, u
        col_swaps.append(tri[p[iu], p[ju]])

    def bfs_orbit(edge_map):
        e0 = np.zeros(iu.size, dtype=np.uint8)
        for (a, b), val in edge_map.items():
            e0[tri[a, b]] = val
        seen = {e0.tobytes(): e0}
        q = [e0]
        while q:
            cur = q.pop()
            for cs in col_swaps:
                nxt = cur[cs]
                k = nxt.tobytes()
                if k not in seen:
                    seen[k] = nxt
                    q.append(nxt)
        return np.stack(list(seen.values()), axis=0)

    seeds = [
        {},
        {(0, 1): 1}, {(0, 6): 1}, {(6, 7): 1},
        # 4-body paws / stars / diamonds with distinct powers (each 720-1440 rows)
        {(0, 1): 1, (0, 2): 1, (0, 6): 1, (1, 6): 1},
        {(0, 1): 2, (0, 2): 1, (0, 6): 1, (1, 6): 1},
        {(0, 1): 1, (0, 2): 2, (0, 6): 1, (1, 6): 1},
        {(0, 1): 1, (0, 2): 1, (0, 6): 2, (1, 6): 1},
        {(0, 1): 1, (0, 2): 1, (0, 6): 1, (1, 6): 2},
        {(0, 1): 1, (0, 6): 1, (0, 7): 1, (1, 6): 1},
        {(0, 1): 2, (0, 6): 1, (0, 7): 1, (1, 6): 1},
        {(0, 1): 1, (0, 6): 2, (0, 7): 1, (1, 6): 1},
        {(0, 1): 1, (0, 6): 1, (0, 7): 2, (1, 6): 1},
        {(0, 1): 1, (0, 6): 1, (0, 7): 1, (1, 6): 2},
        {(0, 1): 1, (0, 2): 2, (0, 6): 1, (0, 7): 1},
        {(0, 1): 1, (0, 2): 1, (0, 6): 2, (0, 7): 1},
        {(0, 1): 1, (0, 2): 1, (0, 6): 1, (1, 2): 1, (1, 6): 1},
        {(0, 1): 1, (0, 6): 1, (0, 7): 1, (1, 6): 1, (6, 7): 1},
        {(0, 1): 3, (0, 2): 1, (0, 6): 1, (1, 6): 1},
        {(0, 1): 1, (0, 2): 3, (0, 6): 1, (1, 6): 1},
        {(0, 1): 1, (0, 2): 1, (0, 6): 3, (1, 6): 1},
        {(0, 1): 1, (0, 2): 1, (0, 6): 1, (1, 6): 3},
        {(0, 1): 3, (0, 6): 1, (0, 7): 1, (1, 6): 1},
        {(0, 1): 1, (0, 6): 3, (0, 7): 1, (1, 6): 1},
    ]
    rows, segs = [], []
    for sid, sd in enumerate(seeds):
        orb = bfs_orbit(sd)
        rows.append(orb)
        segs.append(np.full(len(orb), sid, dtype=np.int32))
    B, s = np.vstack(rows), np.concatenate(segs)

    rng = np.random.default_rng(2026)
    x1 = jnp.asarray(rng.uniform(0.8, 2.2, (3, n, 3)), dtype=jnp.float64)
    x2 = jnp.asarray(rng.uniform(0.8, 2.2, (3, n, 3)), dtype=jnp.float64)

    # 1. Lazy Star-Chord pure-LAX path (m_tot >= _PURE_LAX_STAR_CHORD_MIN_MONOS,
    #    but M < _STAR_CHORD_MIN_MONOS so Star-Chord is compiled lazily inside jit).
    desc_sc = PolynomialDescriptor.from_flat(B, s, alpha=1.1, dtype=jnp.float64)
    expected_backend = "pallas" if (desc_sc._plan.platform == "gpu" and _pallas_triton_supported()) else "cpu_scan"
    assert desc_sc._plan.chosen_irred_backend == expected_backend
    assert desc_sc._plan._eval_irred_pure_fn_cache is None
    assert desc_sc._plan._irr_pure_build_args is not None

    jf_sc = jax.jit(jax.vmap(jax.jacfwd(lambda x: desc_sc(x)[1:])))
    jr_sc = jax.vmap(jax.jacrev(lambda x: desc_sc(x)[1:]))
    with jax.checking_leaks():
        j1 = jf_sc(x1)
        j2 = jf_sc(x2)
    assert desc_sc._plan._eval_irred_pure_fn_cache is not None
    np.testing.assert_allclose(np.asarray(j1), np.asarray(jr_sc(x1)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(j2), np.asarray(jr_sc(x2)), rtol=1e-12, atol=1e-12)

    # 2. Lazy chunked pure-LAX path (m_tot below Star-Chord threshold).
    monkeypatch.setattr(CompiledBasisPlan, "_PURE_LAX_STAR_CHORD_MIN_MONOS", 10**9)
    desc_ch = PolynomialDescriptor.from_flat(B, s, alpha=1.1, dtype=jnp.float64)
    assert desc_ch._plan._eval_irred_pure_fn_cache is None
    assert desc_ch._plan._irr_pure_build_args is not None
    jf_ch = jax.jit(jax.vmap(jax.jacfwd(lambda x: desc_ch(x)[1:])))
    with jax.checking_leaks():
        j1_ch = jf_ch(x1)
        j2_ch = jf_ch(x2)
    assert desc_ch._plan._eval_irred_pure_fn_cache is not None
    np.testing.assert_allclose(np.asarray(j1_ch), np.asarray(j1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(j2_ch), np.asarray(j2), rtol=1e-12, atol=1e-12)

    # 3. Lazy basis_matrix and poly_seg_ids accessed first inside jax.jit.
    desc_bm = PolynomialDescriptor.from_flat(B, s, alpha=1.1, dtype=jnp.float64)
    assert desc_bm._basis_matrix_cache is None and desc_bm._poly_seg_ids_cache is None

    @jax.jit
    def use_lazy_arrays(v):
        return desc_bm.basis_matrix.astype(v.dtype).sum() + desc_bm.poly_seg_ids.sum() + v

    with jax.checking_leaks():
        a1 = use_lazy_arrays(jnp.array(1.0, dtype=jnp.float64))
        a2 = use_lazy_arrays(jnp.array(2.0, dtype=jnp.float64))
    np.testing.assert_allclose(float(a2 - a1), 1.0, rtol=1e-14, atol=1e-14)


def _s5_s3_cavity_and_ring_seeds():
    """Seeds over S5 x S3 covering extended stars, directed cavity bridges, 2-hop
    arms, chord cores (C4, Bull, Banner), C5, and multi-component ring closures."""
    return [
        {},
        {(0, 1): 1},
        {(0, 5): 1},
        {(5, 6): 1},
        # 5-atom 4-star (S4)
        {(0, 1): 1, (0, 2): 1, (0, 3): 1, (0, 5): 1},
        # 4-atom bridge (P4, same-block and mixed-block)
        {(0, 1): 1, (1, 2): 1, (2, 3): 1},
        {(0, 5): 1, (5, 1): 1, (1, 6): 1},
        # 5-atom forked bridge (Tree5-fork)
        {(0, 1): 1, (0, 2): 1, (0, 3): 1, (3, 5): 1},
        # 6-atom double-star bridge & 3-leaf fork
        {(0, 1): 1, (0, 2): 1, (0, 5): 1, (5, 6): 1, (5, 7): 1},
        {(0, 1): 1, (0, 2): 1, (0, 3): 1, (0, 5): 1, (5, 6): 1},
        # 4-cycle (C4), Bull (K3 + 2 leaves on 2 hubs), Banner (C4 + leaf)
        {(0, 1): 1, (1, 2): 1, (2, 3): 1, (3, 0): 1},
        {(0, 1): 1, (1, 5): 1, (5, 0): 1, (0, 2): 1, (1, 6): 1},
        {(0, 5): 1, (5, 1): 1, (1, 6): 1, (6, 0): 1, (0, 2): 1},
        # 5-atom 2-hop path (P5), 6-atom fork-on-path, 6-atom star-plus-path2
        {(0, 1): 1, (1, 2): 1, (2, 3): 1, (3, 4): 1},
        {(0, 1): 1, (0, 2): 1, (0, 5): 1, (5, 3): 1, (3, 6): 1},
        {(0, 1): 1, (1, 5): 1, (5, 6): 1, (5, 2): 1, (2, 3): 1},
        # 5-cycle (C5)
        {(0, 1): 1, (1, 2): 1, (2, 3): 1, (3, 5): 1, (5, 0): 1},
        # Incremental ring products: 2-component (K2+K2, K2+P4, P3+P3) and 3-component (3K2)
        {(0, 1): 1, (2, 5): 1},
        {(0, 1): 1, (2, 3): 1, (3, 5): 1, (5, 6): 1},
        {(0, 1): 1, (1, 2): 1, (3, 5): 1, (5, 6): 1},
        {(0, 1): 1, (2, 3): 1, (5, 6): 1},
    ]


@pytest.mark.parametrize("kernel", ["morse", "reciprocal"])
def test_cavity_bridge_2hop_cycle_and_incremental_ring_exactness(kernel, monkeypatch):
    """Extended cavity bridges, 2-hop arms, C4/C5/Bull/Banner, incremental ring
    closure, and end-to-end contraction readout folding match flat oracles to
    machine precision in FP64 and stay accurate in FP32."""
    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    B, s = _block_group_flat((5, 3), _s5_s3_cavity_and_ring_seeds())
    desc = PolynomialDescriptor.from_flat(B, s, decay_kernel=kernel, alpha=1.3, dtype=jnp.float64)
    plan = desc._plan
    assert plan.chosen_irred_backend == "star_chord"
    assert plan.star_chord_plan is not None
    assert plan.star_chord_plan.n_rem == 0
    fams = set(plan.star_chord_plan.family_counts)
    assert any(f.endswith("_star") for f in fams), fams
    assert any(f.endswith("_bridge") for f in fams), fams
    assert any(f.endswith("_chord") for f in fams), fams
    assert any(f.endswith("_2hop") for f in fams), fams
    assert any(f.endswith("_cycle") for f in fams), fams
    assert any(f.startswith("ring_c2_") for f in fams), fams
    assert any(f.startswith("ring_c3_") for f in fams), fams

    rng = np.random.default_rng(707)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.5, size=(4, 8, 3)), dtype=jnp.float64)
    xyz = xyz_b[0]

    # Descriptor single, batched, and jacfwd(vmap) parity
    ref_1 = _flat_eval_np(B, s, np.asarray(xyz), alpha=1.3, kernel=kernel)
    ref_b = np.stack(
        [_flat_eval_np(B, s, np.asarray(x), alpha=1.3, kernel=kernel) for x in xyz_b],
        axis=0,
    )
    np.testing.assert_allclose(np.asarray(desc(xyz)), ref_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.vmap(desc)(xyz_b)), ref_b, rtol=1e-12, atol=1e-12)
    jf = jax.jacfwd(jax.vmap(desc))(xyz_b)
    jr = jax.vmap(jax.jacrev(desc))(xyz_b)
    jf_diag = jnp.stack([jf[i, :, i] for i in range(4)], axis=0)
    np.testing.assert_allclose(np.asarray(jf_diag), np.asarray(jr), rtol=1e-12, atol=1e-12)

    # Contraction readout folding for Linear (E, E+F, H) and NN (E, E+F, H, param grad)
    coeffs = jnp.asarray(rng.normal(0.0, 0.2, size=desc.feature_dim), dtype=jnp.float64)
    assert plan.prepare_readout_weights(coeffs)[0] == "sc_folded"
    lin = PolynomialLinearModel(desc, coeffs=coeffs)

    def lin_e_ref(x):
        return jnp.dot(_flat_eval_jax(B, s, x, alpha=1.3, kernel=kernel), coeffs)

    e_lin = lin.get_energy(xyz)
    e_lin2, f_lin = lin.get_energy_and_forces(xyz)
    h_lin = lin.get_hessian(xyz)
    e_ref, g_ref = jax.value_and_grad(lin_e_ref)(xyz)
    h_ref = jax.hessian(lin_e_ref)(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_lin), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_lin2), np.asarray(e_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_lin), np.asarray(-g_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_lin), np.asarray(h_ref), rtol=1e-12, atol=1e-12)

    nn = PolynomialNeuralNetwork(desc, [8, 6], key=jax.random.PRNGKey(31))
    nn = nn.update_scaler(
        jax.vmap(desc)(xyz_b), jnp.linspace(-0.8, 0.8, 4, dtype=jnp.float64)
    )
    assert nn._prepare_first_layer_readout(jnp.float64)[0][0] == "sc_folded"

    def nn_e_ref(model, x):
        feats = _flat_eval_jax(B, s, x, alpha=1.3, kernel=kernel)
        scaled = model.scaler.rescale_p(feats[1:])
        return model.scaler.unscale_V(model.layers(scaled)[0])

    e_nn = nn.get_energy(xyz)
    e_nn2, f_nn = nn.get_energy_and_forces(xyz)
    h_nn = nn.get_hessian(xyz)
    e_nn_ref, g_nn_ref = jax.value_and_grad(lambda x: nn_e_ref(nn, x))(xyz)
    h_nn_ref = jax.hessian(lambda x: nn_e_ref(nn, x))(xyz).reshape(24, 24)
    np.testing.assert_allclose(np.asarray(e_nn), np.asarray(e_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_nn2), np.asarray(e_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_nn), np.asarray(-g_nn_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_nn), np.asarray(h_nn_ref), rtol=1e-12, atol=1e-12)

    # Parameter gradient through folded NN readout matches direct flat reference
    loss_got, grads_got = eqx.filter_value_and_grad(
        lambda m: jnp.mean(jax.vmap(m.get_energy)(xyz_b) ** 2)
    )(nn)
    loss_ref, grads_ref = eqx.filter_value_and_grad(
        lambda m: jnp.mean(jax.vmap(lambda x: nn_e_ref(m, x))(xyz_b) ** 2)
    )(nn)
    np.testing.assert_allclose(np.asarray(loss_got), np.asarray(loss_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(grads_got.layers.layers[0].weight),
        np.asarray(grads_ref.layers.layers[0].weight),
        rtol=1e-11,
        atol=1e-11,
    )

    if kernel == "morse":
        # Precision.HIGHEST TF32 guard across desc, folded Linear E+F, folded NN E+F
        highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
        for fn in (desc, lin.get_energy_and_forces, nn.get_energy_and_forces):
            precs = _dot_general_precisions(jax.make_jaxpr(fn)(xyz))
            assert precs and all(p == highest for p in precs), precs

        # FP32 parity (with conditioning guard)
        desc_f32 = PolynomialDescriptor.from_flat(
            B, s, decay_kernel=kernel, alpha=1.3, dtype=jnp.float32
        )
        got_f32 = desc_f32(xyz.astype(jnp.float32))
        assert got_f32.dtype == jnp.float32
        np.testing.assert_allclose(
            np.asarray(got_f32), ref_1.astype(np.float32), rtol=1e-5, atol=1e-5
        )
        lin_f32 = PolynomialLinearModel(desc_f32, coeffs=coeffs.astype(jnp.float32))
        e32, f32 = lin_f32.get_energy_and_forces(xyz.astype(jnp.float32))
        np.testing.assert_allclose(np.asarray(e32), np.asarray(e_ref), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(f32), np.asarray(-g_ref), rtol=1e-4, atol=1e-4)

        # Zero tracer leaks under jit
        jit_ef = jax.jit(jax.vmap(nn.get_energy_and_forces))
        with jax.checking_leaks():
            eb1, fb1 = jit_ef(xyz_b)
            eb2, fb2 = jit_ef(xyz_b * 1.02)
        np.testing.assert_allclose(np.asarray(eb1[0]), np.asarray(e_nn_ref), rtol=1e-12, atol=1e-12)
        assert fb2.shape == xyz_b.shape


def test_cavity_and_incremental_ring_strict_fp64_onnx(monkeypatch):
    """Strict FP64 single & dynamic-batch ONNX export for cavity bridges, 2-hop arms,
    C5, incremental ring layers, and folded Linear/NN readouts."""
    try:
        import jax2onnx
        import onnxruntime as ort
    except ImportError:
        pytest.skip("jax2onnx / onnxruntime not installed")

    from jaxpip.descriptor._plan import CompiledBasisPlan

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    B, s = _block_group_flat((5, 3), _s5_s3_cavity_and_ring_seeds())
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.3, dtype=jnp.float64)
    assert desc._plan.chosen_irred_backend == "star_chord"
    assert desc._plan.star_chord_plan.n_rem == 0

    rng = np.random.default_rng(808)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.4, size=(4, 8, 3)), dtype=jnp.float64)
    xyz = xyz_b[0]

    coeffs = jnp.asarray(rng.normal(0.0, 0.2, size=desc.feature_dim), dtype=jnp.float64)
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    nn = PolynomialNeuralNetwork(desc, [8, 6], key=jax.random.PRNGKey(41))
    nn = nn.update_scaler(
        jax.vmap(desc)(xyz_b), jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float64)
    )

    xyz_np = np.asarray(xyz, dtype=np.float64)
    xyz_b_np = np.asarray(xyz_b, dtype=np.float64)
    onnx_cases = [
        (desc, [(8, 3)], [xyz_np]),
        (jax.vmap(desc), [("B", 8, 3)], [xyz_b_np[:1], xyz_b_np]),
        (lin.get_energy_and_forces, [(8, 3)], [xyz_np]),
        (jax.vmap(lin.get_energy_and_forces), [("B", 8, 3)], [xyz_b_np[:1], xyz_b_np]),
        (nn.get_energy_and_forces, [(8, 3)], [xyz_np]),
        (jax.vmap(nn.get_energy_and_forces), [("B", 8, 3)], [xyz_b_np[:1], xyz_b_np]),
    ]
    for fn, inp_spec, test_xs in onnx_cases:
        refs = [
            tuple(np.asarray(t) for t in r) if isinstance(r, tuple) else (np.asarray(r),)
            for r in (fn(jnp.asarray(x, dtype=jnp.float64)) for x in test_xs)
        ]
        proto = jax2onnx.to_onnx(
            eqx.filter_jit(lambda x, _f=fn: _f(x)),
            inp_spec,
            enable_double_precision=True,
        )
        _assert_strict_fp64_onnx(proto)
        sess = ort.InferenceSession(proto.SerializeToString())
        in_name = sess.get_inputs()[0].name
        for x_np, ref in zip(test_xs, refs):
            out_ort = sess.run(None, {in_name: x_np})
            assert len(out_ort) == len(ref)
            for o, r in zip(out_ort, ref):
                assert o.dtype == np.float64
                np.testing.assert_allclose(o, r, rtol=1e-12, atol=1e-12)



def test_gpu_1wave_hessian_lazy_buffers_and_small_fp64_star_chord():
    """Fix 1: lazy 1-wave Hessian buffers for 400k<m<=2M do not alter E/E+F routing,
    and small FP64 Star-Chord bases (ethanol-like) take 1-wave while benzene stays Star-Chord."""
    # Small FP64 Star-Chord (ethanol_conn_d5: m=33_907, N=9, D=36 -> 33M <= 50M).
    eth = _mock_gpu_plan("star_chord", 33_907, 9, 36)
    assert eth._should_use_gpu_1wave_hessian(jnp.float64) is True
    # Medium FP64 Star-Chord (benzene_hub_d5: m=61_601, N=12, D=66 -> 146M > 50M).
    ben = _mock_gpu_plan("star_chord", 61_601, 12, 66)
    assert ben._should_use_gpu_1wave_hessian(jnp.float64) is False

    # Hybrid/Pallas basis with 400k < m <= 2M (PIP_A5B2C_d6: m=1.34M, N=8, D=28):
    # Starts with _gpu_1wave_E_u8=None; lazy Hessian materializes it without
    # flipping _should_use_gpu_1wave or _should_use_gpu_1wave_desc.
    plan = PolynomialDescriptor.from_flat(*_flat_form(generate((3, 2), 4)))._plan
    plan.platform = "gpu"
    plan._gpu_1wave_E_u8 = None
    plan._gpu_1wave_seg = None
    plan._gpu_1wave_E_dtype = None
    plan.chosen_irred_backend = "pallas"
    plan.num_atoms = 8
    plan.num_dist = 28
    plan.basis_info = BasisInfo(
        num_atoms=8, num_flat_mono=1_344_904, num_poly=12_925, max_degree=6
    )
    plan.m_irr_total = 1_300_000
    plan.n_irr_orbits = 12_900
    assert plan._should_use_gpu_1wave(1, jnp.float64) is False
    assert plan._should_use_gpu_1wave_desc(1) is False
    assert plan._should_use_gpu_1wave_hessian(jnp.float64) is True
    assert plan._gpu_1wave_E_u8 is not None
    # E / E+F / desc routing remains False for m > 400k even after Hessian materialization.
    assert plan._should_use_gpu_1wave(1, jnp.float64) is False
    assert plan._should_use_gpu_1wave_desc(1) is False


def test_cpu_scan_logexp_and_large_b1_gemv_backward_with_zero_y():
    """Fix 2: compact low-symmetry log-exp path and B=1 chunked GEMV backward match
    direct polynomial evaluation to FP64 precision, including exact y == 0 derivatives."""
    from jaxpip.descriptor._backends import build_cpu_chunked_scan_irred

    rng = np.random.default_rng(2026)

    # Case A: zero-symmetry singleton orbits (avg_orbit_len == 1.0 -> use_logexp=True).
    B_sing, s_sing = _flat_form(generate((1, 1, 1, 1, 1), 3))
    n_orb_s = int(s_sing.max()) + 1
    orb_lens_s = np.bincount(s_sing, minlength=n_orb_s).astype(np.int32)
    fn_sing = build_cpu_chunked_scan_irred(
        B_sing, orb_lens_s, int(B_sing.sum(axis=1).max()), jnp.float64
    )

    def ref_fn(y, exps, seg, n_orb):
        vals = jnp.prod(y[..., None, :] ** exps[None, :, :], axis=-1)
        if y.ndim == 1:
            return jax.ops.segment_sum(vals[0], seg, num_segments=n_orb, indices_are_sorted=True)
        return jax.vmap(
            lambda row: jax.ops.segment_sum(row, seg, num_segments=n_orb, indices_are_sorted=True)
        )(vals)

    y_pos = jnp.asarray(rng.uniform(0.2, 0.9, (4, B_sing.shape[1])), dtype=jnp.float64)
    y_zero = y_pos[0].at[2].set(0.0)
    w_s = jnp.asarray(rng.normal(0.0, 0.3, n_orb_s), dtype=jnp.float64)

    for y_in in (y_pos[0], y_pos, y_zero):
        got = fn_sing(y_in)
        exp_val = ref_fn(y_in, B_sing, s_sing, n_orb_s)
        np.testing.assert_allclose(got, exp_val, rtol=1e-13, atol=1e-13)
        if y_in.ndim == 1:
            g_got = jax.grad(lambda yy: jnp.dot(fn_sing(yy), w_s))(y_in)
            g_ref = jax.grad(lambda yy: jnp.dot(ref_fn(yy, B_sing, s_sing, n_orb_s), w_s))(y_in)
            assert np.all(np.isfinite(g_got))
            np.testing.assert_allclose(g_got, g_ref, rtol=1e-12, atol=1e-12)

    # Case B: m_total > 16_384 with non-singleton orbits -> B=1 chunked GEMV backward + y==0 fallback.
    m_big, d_big, n_orb_b = 18_000, 10, 900
    exps_b = np.zeros((m_big, d_big), dtype=np.uint8)
    for r_idx in range(m_big):
        cols = rng.integers(0, d_big, size=3)
        for c in cols:
            exps_b[r_idx, c] += 1
    orb_lens_b = np.full(n_orb_b, m_big // n_orb_b, dtype=np.int32)
    seg_b = np.repeat(np.arange(n_orb_b, dtype=np.int32), orb_lens_b)
    fn_big = build_cpu_chunked_scan_irred(exps_b, orb_lens_b, 3, jnp.float64)
    w_b = jnp.asarray(rng.normal(0.0, 0.1, n_orb_b), dtype=jnp.float64)
    y_b_pos = jnp.asarray(rng.uniform(0.3, 0.8, d_big), dtype=jnp.float64)
    y_b_zero = y_b_pos.at[4].set(0.0)

    for y_in in (y_b_pos, y_b_zero):
        g_got = jax.grad(lambda yy: jnp.dot(fn_big(yy), w_b))(y_in)
        g_ref = jax.grad(lambda yy: jnp.dot(ref_fn(yy, exps_b, seg_b, n_orb_b), w_b))(y_in)
        assert np.all(np.isfinite(g_got))
        np.testing.assert_allclose(g_got, g_ref, rtol=1e-12, atol=1e-12)


def test_bare_descriptor_dense_ring_bypass_cpu_and_gpu():
    """Fix 3: bare desc(xyz) bypasses dense ring reconstruction when ring FLOPs exceed flat,
    preserving exact FP64 parity with eval_y while keeping NN readout folding intact."""
    B, s = _flat_form(generate((3, 2), 4))
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.3, dtype=jnp.float64)
    plan = desc._plan
    assert len(plan.compiled_steps) > 0

    rng = np.random.default_rng(303)
    xyz = jnp.asarray(rng.uniform(0.8, 2.2, (5, 3)), dtype=jnp.float64)
    xyz_b = jnp.asarray(rng.uniform(0.8, 2.2, (4, 5, 3)), dtype=jnp.float64)
    ref_1 = plan.eval_y(plan.coords_to_y(xyz))
    ref_b = plan.eval_y(plan.coords_to_y(xyz_b))

    orig_elems = plan._ring_dense_elems
    orig_platform = plan.platform
    plan._ring_dense_elems = plan.basis_info.num_flat_mono * max(4, plan.num_dist) + 1
    try:
        assert plan._ring_desc_is_more_expensive_than_flat() is True
        # Exercise the active platform bypass (GPU 1-wave on GPU, flat scan on CPU).
        got_1 = desc(xyz)
        got_b = jax.vmap(desc)(xyz_b)
        np.testing.assert_allclose(got_1, ref_1, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got_b, ref_b, rtol=1e-13, atol=1e-13)

        # Also explicitly exercise the CPU flat-scan bypass even when running on GPU.
        plan.platform = "cpu"
        got_cpu_1 = desc(xyz)
        got_cpu_b = jax.vmap(desc)(xyz_b)
        assert plan._cpu_flat_desc_fn is not None
        np.testing.assert_allclose(got_cpu_1, ref_1, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got_cpu_b, ref_b, rtol=1e-13, atol=1e-13)

        gpu_p = _mock_gpu_plan("pallas", 65_780, 7, 21, m_irr=10_000, steps=3)
        gpu_p._ring_dense_elems = 65_780 * 21 + 10
        assert gpu_p._should_use_gpu_1wave_desc(1) is True
        assert gpu_p._should_use_gpu_1wave_desc(512) is True
    finally:
        plan.platform = orig_platform
        plan._ring_dense_elems = orig_elems


def test_nn_get_energy_vmap_and_direct_batched_1wave_parity():
    """Fix 4: PolynomialNeuralNetwork.get_energy matches across single, direct batched,
    jax.vmap, and jax.grad on both ring and mocked GPU 1-wave paths."""
    B, s = _flat_form(generate((3, 2), 4))
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.2, dtype=jnp.float64)
    rng = np.random.default_rng(404)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.1, (6, 5, 3)), dtype=jnp.float64)
    nn = PolynomialNeuralNetwork(desc, [12, 8], key=jax.random.PRNGKey(9))
    nn = nn.update_scaler(jax.vmap(desc)(xyz_b), jnp.linspace(-1.0, 1.0, 6, dtype=jnp.float64))

    e_ref = jnp.stack([nn.get_energy(xyz_b[i]) for i in range(6)])
    g_ref = jax.grad(nn.get_energy)(xyz_b[0])

    np.testing.assert_allclose(nn.get_energy(xyz_b), e_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(jax.vmap(nn.get_energy)(xyz_b), e_ref, rtol=1e-13, atol=1e-13)

    plan = desc._plan
    plan._gpu_1wave_E_u8 = jnp.asarray(B, dtype=jnp.uint8)
    plan._gpu_1wave_seg = jnp.asarray(s, dtype=jnp.int32)
    plan._gpu_1wave_E_dtype = None
    try:
        np.testing.assert_allclose(nn.get_energy(xyz_b[0]), e_ref[0], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(nn.get_energy(xyz_b), e_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(jax.vmap(nn.get_energy)(xyz_b), e_ref, rtol=1e-13, atol=1e-13)
        g_1wave = jax.grad(nn.get_energy)(xyz_b[0])
        np.testing.assert_allclose(g_1wave, g_ref, rtol=1e-12, atol=1e-12)
    finally:
        plan._gpu_1wave_E_u8 = None
        plan._gpu_1wave_seg = None
        plan._gpu_1wave_E_dtype = None


@pytest.mark.parametrize("kernel", ["morse", "reciprocal"])
def test_cpu_1wave_low_sym_and_hessian_routing_parity_and_no_leaks(kernel):
    """CPU 1-wave routing for low-symmetry zero-compression bases (including M == P
    singleton fast path) and scan-backed CPU Hessians must match y-space FP64
    exactly with zero JAX tracer leaks and without mutating GPU 1-wave buffers."""
    # Singleton basis (M == P, no symmetry compression) to exercise both _is_cpu_low_sym_1wave
    # and the folded M == P skip in _energy_from_u_1wave.
    B_sing, s_sing = _flat_form(generate((1, 1, 1, 1, 1), 3))
    desc = PolynomialDescriptor.from_flat(
        B_sing, s_sing, alpha=1.2, decay_kernel=kernel, dtype=jnp.float64
    )
    plan = desc._plan
    rng = np.random.default_rng(515)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.3, (4, 5, 3)), dtype=jnp.float64)
    xyz = xyz_b[0]

    nn = PolynomialNeuralNetwork(desc, [12, 8], key=jax.random.PRNGKey(17))
    nn = nn.update_scaler(
        jax.vmap(desc)(xyz_b), jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float64)
    )
    coeffs = jnp.asarray(rng.normal(0.0, 0.2, desc.feature_dim), dtype=jnp.float64)
    lin = PolynomialLinearModel(desc, coeffs=coeffs)

    # Reference outputs via pure y-space path.
    p_ref_1 = plan.eval_y(plan.coords_to_y(xyz))
    p_ref_b = plan.eval_y(plan.coords_to_y(xyz_b))
    pb = nn._prepare_first_layer_readout(jnp.float64)
    nn_e_ref_b = nn._energy_from_y_ring(plan.coords_to_y(xyz_b), pb)
    nn_e_ref_1, nn_f_ref_1 = plan.energy_and_forces(
        xyz, lambda yv: nn._energy_from_y_ring(yv, pb)
    )
    _, _, nn_h_ref = plan.energy_forces_and_hessian_from_y(
        xyz, lambda yv: nn._energy_from_y_ring(yv, pb, pure_lax=True)
    )
    lin_prep = plan.prepare_readout_weights(coeffs)
    lin_e_ref_1, lin_f_ref_1 = plan.energy_and_forces(
        xyz, lambda yv: plan.readout_from_y_prepared(yv, lin_prep)
    )
    _, _, lin_h_ref = plan.energy_forces_and_hessian_from_y(
        xyz, lambda yv: plan.readout_from_y_prepared(yv, lin_prep, pure_lax=True)
    )

    # Force CPU low-sym 1-wave and CPU 1-wave Hessian eligibility on this small basis.
    orig_platform = plan.platform
    orig_gpu_e = plan._gpu_1wave_E_u8
    orig_gpu_s = plan._gpu_1wave_seg
    orig_gpu_d = plan._gpu_1wave_E_dtype
    orig_be = plan.chosen_irred_backend
    orig_bi = plan.basis_info
    orig_m_irr = plan.m_irr_total
    orig_is_low_sym = plan._is_cpu_low_sym_1wave
    try:
        plan.platform = "cpu"
        plan._gpu_1wave_E_u8 = None
        plan._gpu_1wave_seg = None
        plan._gpu_1wave_E_dtype = None
        plan.chosen_irred_backend = "cpu_scan"
        plan._is_cpu_low_sym_1wave = lambda: True

        # Lazy CPU 1-wave buffer creation inside jax.jit must not leak tracers.
        with jax.checking_leaks():
            p_got_1 = jax.jit(lambda x: desc(x))(xyz)
            p_got_b = jax.jit(lambda xb: jax.vmap(desc)(xb))(xyz_b)
            nn_e_1 = jax.jit(lambda x: nn.get_energy(x))(xyz)
            nn_e_direct_b = jax.jit(lambda xb: nn.get_energy(xb))(xyz_b)
            nn_e_vmap_b = jax.jit(lambda xb: jax.vmap(nn.get_energy)(xb))(xyz_b)
            nn_ef_1 = jax.jit(lambda x: nn.get_energy_and_forces(x))(xyz)
            nn_ef_b = jax.jit(lambda xb: jax.vmap(nn.get_energy_and_forces)(xb))(xyz_b)
            lin_e_1 = jax.jit(lambda x: lin.get_energy(x))(xyz)
            lin_ef_1 = jax.jit(lambda x: lin.get_energy_and_forces(x))(xyz)

        assert plan._cpu_1wave_E_u8 is not None
        assert plan._gpu_1wave_E_u8 is None  # GPU buffers stay untouched on CPU

        np.testing.assert_allclose(p_got_1, p_ref_1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p_got_b, p_ref_b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nn_e_1, nn_e_ref_1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nn_e_direct_b, nn_e_ref_b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nn_e_vmap_b, nn_e_ref_b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nn_ef_1[0], nn_e_ref_1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nn_ef_1[1], nn_f_ref_1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nn_ef_b[0], nn_e_ref_b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lin_e_1, lin_e_ref_1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lin_ef_1[0], lin_e_ref_1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lin_ef_1[1], lin_f_ref_1, rtol=1e-12, atol=1e-12)

        # CPU 1-wave Hessian routing checks + FP64 parity for both NN and Linear.
        plan.m_irr_total = 40_000
        assert plan._should_use_cpu_1wave_hessian(jnp.float64) is True
        assert plan._should_use_1wave_hessian(jnp.float64) is True
        nn_h_got = jax.jit(lambda x: nn.get_hessian(x))(xyz)
        lin_h_got = jax.jit(lambda x: lin.get_hessian(x))(xyz)
        np.testing.assert_allclose(nn_h_got, nn_h_ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(lin_h_got, lin_h_ref, rtol=1e-11, atol=1e-11)

        # Non-scan backends and small cpu_scan bases stay off CPU 1-wave Hessian.
        plan.chosen_irred_backend = "star_chord"
        assert plan._should_use_cpu_1wave_hessian(jnp.float64) is False
        plan.chosen_irred_backend = "xla"
        assert plan._should_use_cpu_1wave_hessian(jnp.float64) is False
        plan.chosen_irred_backend = "cpu_scan"
        plan.m_irr_total = 16_000
        assert plan._should_use_cpu_1wave_hessian(jnp.float64) is False
        plan.m_irr_total = 40_000
        plan.basis_info = BasisInfo(
            num_atoms=5, num_flat_mono=2_500_000, num_poly=plan.raw_num_poly, max_degree=3
        )
        assert plan._should_use_cpu_1wave_hessian(jnp.float64) is False
    finally:
        plan.platform = orig_platform
        plan._gpu_1wave_E_u8 = orig_gpu_e
        plan._gpu_1wave_seg = orig_gpu_s
        plan._gpu_1wave_E_dtype = orig_gpu_d
        plan.chosen_irred_backend = orig_be
        plan.basis_info = orig_bi
        plan.m_irr_total = orig_m_irr
        plan._is_cpu_low_sym_1wave = orig_is_low_sym


def test_roofline_opt_sparse_linear_ell_and_coo_and_lazy_readout_w():
    """ELLPACK, 2-bucket ELLPACK (ell2), and COO sparse linear ops match dense GEMM on fwd, VJP, jacfwd, and right-fold."""
    from jaxpip.descriptor._star_chord import (
        _apply_sparse_linear_jax,
        _apply_sparse_right_jax,
        _compile_sparse_linear,
        _reconstruct_dense_from_sparse,
    )

    rng = np.random.default_rng(999)
    # 1. Single-bucket ELLPACK case: (60, 40) with <= 3 nnz per col/row
    w_ell = np.zeros((60, 40), dtype=np.float64)
    for col in range(40):
        rows = rng.choice(60, size=3, replace=False)
        w_ell[rows, col] = rng.normal(0.0, 1.0, size=3)
    sp_ell = _compile_sparse_linear(w_ell)
    assert sp_ell is not None and sp_ell[0][0] == "ell"

    # 2. Two-bucket ELLPACK (ell2) case: (120, 40) with skewed column (25 nnz, <= 128, exercises K>8 chunked sum)
    w_ell2 = np.zeros((120, 40), dtype=np.float64)
    w_ell2[:25, 0] = rng.normal(0.0, 1.0, size=25)
    for col in range(1, 40):
        rows = rng.choice(120, size=2, replace=False)
        w_ell2[rows, col] = rng.normal(0.0, 1.0, size=2)
    sp_ell2 = _compile_sparse_linear(w_ell2)
    assert sp_ell2 is not None and sp_ell2[0][0] == "ell2"

    # 3. COO fallback case: (220, 40) with one very dense column (140 nnz > 128)
    w_coo = np.zeros((220, 40), dtype=np.float64)
    w_coo[:140, 0] = rng.normal(0.0, 1.0, size=140)
    for col in range(1, 40):
        rows = rng.choice(220, size=2, replace=False)
        w_coo[rows, col] = rng.normal(0.0, 1.0, size=2)
    sp_coo = _compile_sparse_linear(w_coo)
    assert sp_coo is not None and sp_coo[0][0] == "coo"

    def to_j(obj):
        if isinstance(obj, np.ndarray):
            return jnp.asarray(obj)
        if isinstance(obj, tuple):
            return tuple(to_j(x) for x in obj)
        return obj

    for w_np, sp_np in [(w_ell, sp_ell), (w_ell2, sp_ell2), (w_coo, sp_coo)]:
        sp_j = to_j(sp_np)
        w_j = jnp.asarray(w_np)
        x1 = jnp.asarray(rng.normal(size=(w_np.shape[0],)))
        xb = jnp.asarray(rng.normal(size=(7, w_np.shape[0])))
        g_out = jnp.asarray(rng.normal(size=(w_np.shape[1],)))
        a_2d = jnp.asarray(rng.normal(size=(w_np.shape[1], 5)))

        # Forward 1D & batched + vmap
        np.testing.assert_allclose(_apply_sparse_linear_jax(x1, sp_j), x1 @ w_j, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(_apply_sparse_linear_jax(xb, sp_j), xb @ w_j, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            jax.vmap(lambda v: _apply_sparse_linear_jax(v, sp_j))(xb), xb @ w_j, rtol=1e-13, atol=1e-13
        )
        # VJP (grad) & jacfwd & Hessian
        g_sp = jax.grad(lambda v: jnp.dot(_apply_sparse_linear_jax(v, sp_j), g_out))(x1)
        g_dn = jax.grad(lambda v: jnp.dot(v @ w_j, g_out))(x1)
        np.testing.assert_allclose(g_sp, g_dn, rtol=1e-13, atol=1e-13)
        jf_sp = jax.jacfwd(lambda v: _apply_sparse_linear_jax(v, sp_j))(x1)
        np.testing.assert_allclose(jf_sp, w_j.T, rtol=1e-13, atol=1e-13)
        # Right-fold W @ a_mat (1D and 2D) + parameter gradient through right-fold
        np.testing.assert_allclose(_apply_sparse_right_jax(g_out, sp_j), w_j @ g_out, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(_apply_sparse_right_jax(a_2d, sp_j), w_j @ a_2d, rtol=1e-13, atol=1e-13)
        ga_sp = jax.grad(lambda a: jnp.sum(_apply_sparse_right_jax(a, sp_j) ** 2))(a_2d)
        ga_dn = jax.grad(lambda a: jnp.sum((w_j @ a) ** 2))(a_2d)
        np.testing.assert_allclose(ga_sp, ga_dn, rtol=1e-12, atol=1e-12)
        # Lazy dense reconstruction
        np.testing.assert_allclose(_reconstruct_dense_from_sparse(sp_np, jnp.float64), w_np, rtol=0, atol=0)


def test_roofline_opt_batch_tiling_and_direct_jax_hessian(monkeypatch):
    """CPU/GPU batch tiling matches untiled results on non-multiple batches (B=37)
    and direct jax.hessian(lin.get_energy) cleanly unwraps LinearizeTracer(JVPTracer)."""
    from jaxpip.descriptor._plan import CompiledBasisPlan, _build_gpu_vram_tiled_sc

    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    B_mat, seg = _block_group_flat((5, 3), _s5_s3_all_six_families_seeds())
    desc = PolynomialDescriptor.from_flat(B_mat, seg, alpha=1.2, dtype=jnp.float64)
    plan = desc._plan
    assert plan.chosen_irred_backend == "star_chord"

    rng = np.random.default_rng(1234)
    xb = jnp.asarray(rng.uniform(0.9, 2.3, size=(37, 8, 3)), dtype=jnp.float64)
    coeffs = jnp.asarray(rng.normal(0.0, 0.1, size=(desc.feature_dim,)), dtype=jnp.float64)
    lin = PolynomialLinearModel(desc, coeffs=coeffs)
    nn = PolynomialNeuralNetwork(desc, [8, 8], key=jax.random.PRNGKey(21))
    nn = nn.update_scaler(jax.vmap(desc)(xb[:4]), jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float64))

    # Reference untiled
    p_ref = jax.vmap(lambda x: plan.eval_y(plan.coords_to_y(x)))(xb)
    e_ref, f_ref = jax.vmap(
        lambda x: plan.energy_and_forces(x, lambda y: jnp.dot(plan.eval_y(y), coeffs))
    )(xb)

    # Force tight CPU cache budget so B=37 triggers 8-frame scan tiling + 5-frame tail!
    orig_plat = plan.platform
    orig_budget = plan._CPU_CACHE_BUDGET_BYTES
    try:
        plan.platform = "cpu"
        monkeypatch.setattr(plan, "_CPU_CACHE_BUDGET_BYTES", 1024)
        assert plan._choose_batch_tile(37, jnp.float64, is_ef=True) == 8
        with jax.checking_leaks():
            p_got = jax.jit(jax.vmap(lambda x: desc(x)))(xb)
            e_got, f_got = jax.jit(jax.vmap(lambda x: lin.get_energy_and_forces(x)))(xb)
            ne_got, nf_got = jax.jit(jax.vmap(lambda x: nn.get_energy_and_forces(x)))(xb)
        np.testing.assert_allclose(p_got, p_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(e_got, e_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f_got, f_ref, rtol=1e-12, atol=1e-12)
        assert ne_got.shape == (37,) and nf_got.shape == (37, 8, 3)
    finally:
        plan.platform = orig_plat
        monkeypatch.setattr(plan, "_CPU_CACHE_BUDGET_BYTES", orig_budget)

    # GPU VRAM-budget tiled Star-Chord wrapper: force tiling on B=300 (non-multiple of 128)
    y_300 = plan.coords_to_y(jnp.asarray(rng.uniform(0.9, 2.3, size=(300, 8, 3)), dtype=jnp.float64))
    sc = plan.star_chord_plan
    w_sc = jnp.asarray(rng.normal(size=(sc.n_sc,)), dtype=jnp.float64)
    tiled_sc = _build_gpu_vram_tiled_sc(sc.eval_fn, peak_elems_per_frame=10_000, vram_bytes=100_000_000)
    v_t, g_t = jax.jit(jax.vmap(jax.value_and_grad(lambda y: jnp.dot(tiled_sc(y), w_sc))))(y_300)
    v_r, g_r = jax.jit(jax.vmap(jax.value_and_grad(lambda y: jnp.dot(sc.eval_fn(y), w_sc))))(y_300)
    np.testing.assert_allclose(v_t, v_r, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_t, g_r, rtol=1e-12, atol=1e-12)

    # Direct jax.hessian(lin.get_energy) matches lin.get_hessian on both star_chord and cpu_scan
    h_direct = jax.jit(jax.hessian(lambda x: lin.get_energy(x)))(xb[0]).reshape(24, 24)
    h_method = jax.jit(lambda x: lin.get_hessian(x))(xb[0])
    np.testing.assert_allclose(h_direct, h_method, rtol=1e-11, atol=1e-11)
