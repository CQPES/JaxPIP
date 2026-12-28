"""Comprehensive tests for the Unified Pure-JAX Schur-Block Bilinear Linear PIP engine."""

from __future__ import annotations

import numpy as np
import pytest
import equinox as eqx
import jax
import jax.numpy as jnp

from jaxpip.basis.msa import generate
from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.descriptor._schur_linear import (
    compile_schur_linear_plan,
    detect_symmetry_atom_blocks,
)
from jaxpip.model import PolynomialLinearModel


def _flat_from_nested(basis):
    rows = [m for orb in basis for m in orb]
    lens = [len(orb) for orb in basis]
    B = np.asarray(rows, dtype=np.uint8)
    s = np.repeat(np.arange(len(lens), dtype=np.int32), lens)
    return B, s


def _permute_basis_atoms(B: np.ndarray, n_atoms: int, atom_perm: list[int]) -> np.ndarray:
    """Reorder columns of flat exponent matrix B under an arbitrary atom permutation."""
    tri_i, tri_j = np.triu_indices(n_atoms, k=1)
    pair_to_col = {}
    for idx, (i, j) in enumerate(zip(tri_i.tolist(), tri_j.tolist())):
        pair_to_col[(i, j)] = idx
        pair_to_col[(j, i)] = idx
    col_map = [
        pair_to_col[(atom_perm[i], atom_perm[j])]
        for i, j in zip(tri_i.tolist(), tri_j.tolist())
    ]
    B_out = np.empty_like(B)
    B_out[:, col_map] = B
    return B_out


def _dot_general_precisions(closed_jaxpr):
    """Collect every dot_general precision in a ClosedJaxpr recursively."""
    out = []

    def _visit(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "dot_general":
                out.append(eqn.params.get("precision"))
            for val in eqn.params.values():
                if hasattr(val, "eqns"):
                    _visit(val)
                elif hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns"):
                    _visit(val.jaxpr)
                elif isinstance(val, (tuple, list)):
                    for item in val:
                        if hasattr(item, "eqns"):
                            _visit(item)
                        elif hasattr(item, "jaxpr") and hasattr(item.jaxpr, "eqns"):
                            _visit(item.jaxpr)

    _visit(closed_jaxpr.jaxpr)
    return out


def _eval_flat_reference(
    B: np.ndarray,
    s: np.ndarray,
    coeffs: np.ndarray,
    xyz: np.ndarray,
    alpha: float,
    decay_kernel: str,
) -> float:
    n_atoms = xyz.shape[0]
    i, j = np.triu_indices(n_atoms, k=1)
    r = np.linalg.norm(xyz[i] - xyz[j], axis=-1)
    y = np.exp(-r / alpha) if decay_kernel == "morse" else alpha / r
    # Evaluate exact monomials in FP64
    row_c = coeffs[s]
    total = 0.0
    for row, c in zip(B, row_c):
        if c == 0.0:
            continue
        nz = np.nonzero(row)[0]
        val = float(c)
        for col in nz:
            val *= float(y[col]) ** int(row[col])
        total += val
    return total


# ------------------------------------------------------------------
# 1. Exact FP64 parity for d=3 & d=4, morse & reciprocal, CPU & GPU lowerings
# ------------------------------------------------------------------
@pytest.mark.parametrize("counts,max_deg", [((3, 2, 1), 3), ((2, 2, 1, 1), 4), ((1, 1, 1, 1, 1), 3)])
@pytest.mark.parametrize("decay_kernel", ["morse", "reciprocal"])
def test_schur_linear_exact_fp64_parity_e_f_h(counts, max_deg, decay_kernel, monkeypatch):
    basis = generate(counts, max_deg)
    B, s = _flat_from_nested(basis)
    n_atoms = sum(counts)
    desc = PolynomialDescriptor.from_flat(
        B, s, alpha=1.7, decay_kernel=decay_kernel, dtype=jnp.float64
    )
    rng = np.random.default_rng(100 + max_deg + len(counts))
    coeffs = rng.normal(0.0, 0.3, size=desc.feature_dim)
    xyz_b = rng.uniform(0.8, 2.4, size=(6, n_atoms, 3))
    xyz_j = jnp.asarray(xyz_b[0], dtype=jnp.float64)
    xyz_bj = jnp.asarray(xyz_b, dtype=jnp.float64)

    # Reference model with Schur disabled
    model_ref = PolynomialLinearModel(desc, coeffs=jnp.asarray(coeffs, dtype=jnp.float64))
    monkeypatch.setattr(desc._plan, "_SCHUR_LINEAR_MIN_MONOS", 10**9)
    e_ref_1, f_ref_1 = model_ref.get_energy_and_forces(xyz_j)
    h_ref_1 = model_ref.get_hessian(xyz_j)
    e_ref_b, f_ref_b = jax.vmap(model_ref.get_energy_and_forces)(xyz_bj)

    # Also cross-check against independent direct NumPy evaluation
    e_np = _eval_flat_reference(B, s, coeffs, xyz_b[0], 1.7, decay_kernel)
    np.testing.assert_allclose(float(e_ref_1), e_np, rtol=1e-12, atol=1e-12)

    # Now enable Schur on this basis
    monkeypatch.setattr(desc._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)
    desc._plan._schur_cache.clear()
    schur = desc._plan._get_schur_linear_plan(model_ref.coeffs)
    assert schur is not None
    assert schur.degree == (3 if max_deg <= 3 else 4)

    # Verify BOTH CPU and GPU lowerings directly
    for plat in ("cpu", "gpu"):
        evs = schur.get_evaluators(jnp.float64, plat)
        e1 = jax.jit(evs["eval_1d_e"])(xyz_j)
        e1_ef, f1 = jax.jit(evs["eval_1d_ef"])(xyz_j)
        eb = jax.jit(evs["eval_batch_e"])(xyz_bj)
        eb_ef, fb = jax.jit(evs["eval_batch_ef"])(xyz_bj)
        np.testing.assert_allclose(np.asarray(e1), np.asarray(e_ref_1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(e1_ef), np.asarray(e_ref_1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(f1), np.asarray(f_ref_1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(eb), np.asarray(e_ref_b), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(eb_ef), np.asarray(e_ref_b), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(fb), np.asarray(f_ref_b), rtol=1e-12, atol=1e-12)

    # Verify full PolynomialLinearModel routing (single, direct batch, vmap, Hessian)
    e_s1 = jax.jit(lambda x: model_ref.get_energy(x))(xyz_j)
    e_sf1, f_s1 = jax.jit(lambda x: model_ref.get_energy_and_forces(x))(xyz_j)
    e_sb_dir = jax.jit(lambda xb: model_ref.get_energy(xb))(xyz_bj)
    e_sb_vmap = jax.jit(jax.vmap(lambda x: model_ref.get_energy(x)))(xyz_bj)
    e_sfb_dir, f_sfb_dir = jax.jit(lambda xb: model_ref.get_energy_and_forces(xb))(xyz_bj)
    e_sfb_vmap, f_sfb_vmap = jax.jit(jax.vmap(lambda x: model_ref.get_energy_and_forces(x)))(xyz_bj)
    h_s1 = jax.jit(lambda x: model_ref.get_hessian(x))(xyz_j)

    np.testing.assert_allclose(np.asarray(e_s1), np.asarray(e_ref_1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_sf1), np.asarray(e_ref_1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_s1), np.asarray(f_ref_1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_sb_dir), np.asarray(e_ref_b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_sb_vmap), np.asarray(e_ref_b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_sfb_dir), np.asarray(e_ref_b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_sfb_dir), np.asarray(f_ref_b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(e_sfb_vmap), np.asarray(e_ref_b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(f_sfb_vmap), np.asarray(f_ref_b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_s1), np.asarray(h_ref_1), rtol=1e-11, atol=1e-11)


# ------------------------------------------------------------------
# 2. Non-contiguous Fragment Atom Ordering & Auto-Symmetry Detection
# ------------------------------------------------------------------
def test_non_contiguous_fragment_auto_symmetry_detection(monkeypatch):
    """Scattered identical atoms (e.g. fragment ordering) must be auto-detected accurately."""
    basis = generate((3, 2, 1), 4)
    B, s = _flat_from_nested(basis)
    # Scatter atoms [0,1,2] -> [5,1,3], [3,4] -> [0,4], [5] -> [2]
    atom_perm = [5, 1, 3, 0, 4, 2]
    B_scat = _permute_basis_atoms(B, 6, atom_perm)

    desc = PolynomialDescriptor.from_flat(B_scat, s, alpha=2.0, dtype=jnp.float64)
    rng = np.random.default_rng(77)
    coeffs = rng.normal(0.0, 0.2, size=desc.feature_dim)
    model = PolynomialLinearModel(desc, coeffs=jnp.asarray(coeffs, dtype=jnp.float64))

    monkeypatch.setattr(desc._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)
    schur = desc._plan._get_schur_linear_plan(model.coeffs)
    assert schur is not None
    assert schur.group_order == 12  # 3! * 2! * 1!
    assert sorted(sorted(b) for b in schur.atom_blocks) == [[0, 4], [1, 3, 5], [2]]

    xyz = jnp.asarray(rng.uniform(0.8, 2.3, size=(6, 3)), dtype=jnp.float64)
    e_schur, f_schur = model.get_energy_and_forces(xyz)
    e_ref = _eval_flat_reference(B_scat, s, coeffs, np.asarray(xyz), 2.0, "morse")
    np.testing.assert_allclose(float(e_schur), e_ref, rtol=1e-12, atol=1e-12)
    # Net force is zero
    np.testing.assert_allclose(np.asarray(f_schur).sum(axis=0), 0.0, atol=1e-12)


# ------------------------------------------------------------------
# 3. Transforms: grad, jacfwd(vmap), hessian, nested vmap, eqx.filter_value_and_grad
# ------------------------------------------------------------------
@pytest.mark.parametrize("counts,max_deg", [((3, 2, 1), 3), ((2, 2, 1), 4)])
def test_schur_linear_transforms_ad_nested_vmap_and_filter_grad(counts, max_deg, monkeypatch):
    basis = generate(counts, max_deg)
    B, s = _flat_from_nested(basis)
    n_atoms = sum(counts)
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.5, dtype=jnp.float64)
    rng = np.random.default_rng(202 + max_deg)
    coeffs = jnp.asarray(rng.normal(0.0, 0.25, size=desc.feature_dim), dtype=jnp.float64)
    model = PolynomialLinearModel(desc, coeffs=coeffs)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.2, size=(4, n_atoms, 3)), dtype=jnp.float64)
    xyz = xyz_b[0]

    monkeypatch.setattr(desc._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)
    assert desc._plan._get_schur_linear_plan(coeffs) is not None

    # 1. jax.value_and_grad(get_energy) matches get_energy_and_forces
    e_ad, g_ad = jax.jit(jax.value_and_grad(lambda x: model.get_energy(x)))(xyz)
    e_ef, f_ef = jax.jit(lambda x: model.get_energy_and_forces(x))(xyz)
    np.testing.assert_allclose(np.asarray(e_ad), np.asarray(e_ef), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(-g_ad), np.asarray(f_ef), rtol=1e-12, atol=1e-12)

    # 2. jax.hessian(get_energy) matches get_hessian
    h_ad = jax.jit(jax.hessian(lambda x: model.get_energy(x)))(xyz).reshape(
        (3 * n_atoms, 3 * n_atoms)
    )
    h_an = jax.jit(lambda x: model.get_hessian(x))(xyz)
    np.testing.assert_allclose(np.asarray(h_ad), np.asarray(h_an), rtol=1e-11, atol=1e-11)

    # 3. Nested BatchTracer(JVPTracer): jacfwd(vmap(get_energy_and_forces))
    jac_f = jax.jit(jax.jacfwd(jax.vmap(lambda x: model.get_energy_and_forces(x)[1])))(xyz_b)
    for b_i in range(xyz_b.shape[0]):
        h_i = model.get_hessian(xyz_b[b_i])
        np.testing.assert_allclose(
            np.asarray(jac_f[b_i, :, :, b_i, :, :]).reshape((3 * n_atoms, 3 * n_atoms)),
            -np.asarray(h_i),
            rtol=1e-11,
            atol=1e-11,
        )

    # 4. Nested vmap(vmap(get_energy_and_forces))
    xyz_2d = xyz_b.reshape((2, 2, n_atoms, 3))
    e_2d, f_2d = jax.jit(
        jax.vmap(jax.vmap(lambda x: model.get_energy_and_forces(x)))
    )(xyz_2d)
    e_flat, f_flat = jax.vmap(model.get_energy_and_forces)(xyz_b)
    np.testing.assert_allclose(np.asarray(e_2d).reshape(-1), np.asarray(e_flat), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(f_2d).reshape(xyz_b.shape), np.asarray(f_flat), rtol=1e-12, atol=1e-12
    )

    # 5. eqx.filter_value_and_grad wrt model.coeffs (coeffs is a tracer -> clean fallback!)
    val_c, grad_m = eqx.filter_value_and_grad(lambda m, x: m.get_energy(x))(model, xyz)
    p_ref = desc(xyz)
    np.testing.assert_allclose(float(val_c), float(e_ef), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(grad_m.coeffs), np.asarray(p_ref), rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------
# 4. Zero Tracer Leaks & Precision.HIGHEST TF32 Guard
# ------------------------------------------------------------------
@pytest.mark.parametrize("counts,max_deg", [((3, 2, 1), 3), ((2, 2, 1), 4)])
def test_schur_linear_no_tracer_leaks_and_highest_precision(counts, max_deg, monkeypatch):
    basis = generate(counts, max_deg)
    B, s = _flat_from_nested(basis)
    n_atoms = sum(counts)
    desc = PolynomialDescriptor.from_flat(B, s, alpha=1.6, dtype=jnp.float64)
    rng = np.random.default_rng(303 + max_deg)
    coeffs = jnp.asarray(rng.normal(0.0, 0.2, size=desc.feature_dim), dtype=jnp.float64)
    model = PolynomialLinearModel(desc, coeffs=coeffs)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.2, size=(5, n_atoms, 3)), dtype=jnp.float64)
    xyz = xyz_b[0]

    monkeypatch.setattr(desc._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)
    desc._plan._schur_cache.clear()

    # Lazy compilation + evaluator caching inside jit must have zero tracer leaks
    with jax.checking_leaks():
        _ = jax.jit(lambda x: model.get_energy(x))(xyz)
        _ = jax.jit(lambda x: model.get_energy_and_forces(x))(xyz)
        _ = jax.jit(jax.vmap(lambda x: model.get_energy(x)))(xyz_b)
        _ = jax.jit(jax.vmap(lambda x: model.get_energy_and_forces(x)))(xyz_b)
        _ = jax.jit(lambda x: model.get_hessian(x))(xyz)

    # Every dot_general on both CPU & GPU lowerings must carry (HIGHEST, HIGHEST)
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
    schur = desc._plan._get_schur_linear_plan(coeffs)
    assert schur is not None
    for plat in ("cpu", "gpu"):
        evs = schur.get_evaluators(jnp.float64, plat)
        for fn, arg in (
            (evs["eval_1d_e"], xyz),
            (evs["eval_1d_ef"], xyz),
            (evs["eval_batch_e"], xyz_b),
            (evs["eval_batch_ef"], xyz_b),
        ):
            precs = _dot_general_precisions(jax.make_jaxpr(fn)(arg))
            assert precs, f"expected dot_general in {plat}"
            assert all(p == highest for p in precs), (plat, precs)
    h_precs = _dot_general_precisions(jax.make_jaxpr(model.get_hessian)(xyz))
    assert h_precs and all(p == highest for p in h_precs), h_precs


# ------------------------------------------------------------------
# 5. Edge Cases: zero coeffs, deg <= 2, update_coeffs, FP32, tiling, save/load, from_reps
# ------------------------------------------------------------------
def test_schur_linear_edge_cases_and_cache_invalidation(monkeypatch, tmp_path):
    # Pure degree-2 & zero-coeffs handling
    basis2 = generate((2, 2), 2)
    B2, s2 = _flat_from_nested(basis2)
    desc2 = PolynomialDescriptor.from_flat(B2, s2, alpha=1.4, dtype=jnp.float64)
    monkeypatch.setattr(desc2._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)
    rng = np.random.default_rng(404)
    xyz = jnp.asarray(rng.uniform(0.9, 2.1, size=(4, 3)), dtype=jnp.float64)
    xyz_b = jnp.asarray(rng.uniform(0.9, 2.1, size=(6, 4, 3)), dtype=jnp.float64)

    m_zero = PolynomialLinearModel(desc2, coeffs=jnp.zeros(desc2.feature_dim, dtype=jnp.float64))
    e0, f0 = m_zero.get_energy_and_forces(xyz)
    np.testing.assert_allclose(float(e0), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(f0), 0.0, atol=1e-15)
    eb0, fb0 = jax.vmap(m_zero.get_energy_and_forces)(xyz_b)
    np.testing.assert_allclose(np.asarray(eb0), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(fb0), 0.0, atol=1e-15)

    # update_coeffs & eqx.tree_at must invalidate cache and match exact linear delta
    c1 = jnp.asarray(rng.normal(0.0, 0.4, size=desc2.feature_dim), dtype=jnp.float64)
    c2 = jnp.asarray(rng.normal(0.0, 0.4, size=desc2.feature_dim), dtype=jnp.float64)
    m1 = m_zero.update_coeffs(c1)
    m2 = eqx.tree_at(lambda m: m.coeffs, m1, c2)
    p = desc2(xyz)
    np.testing.assert_allclose(float(m1.get_energy(xyz)), float(jnp.dot(c1, p)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(m2.get_energy(xyz)), float(jnp.dot(c2, p)), rtol=1e-12, atol=1e-12)

    # Save / from_file checkpoint compatibility (PyTree leaf layout unchanged)
    basis_npz = tmp_path / "b2.npz"
    np.savez(basis_npz, B=B2, s=s2)
    ckpt = m2.save(str(tmp_path / "m2.eqx"))
    loaded = PolynomialLinearModel.from_file(str(basis_npz), ckpt)
    np.testing.assert_allclose(
        float(loaded.get_energy(xyz)), float(m2.get_energy(xyz)), rtol=1e-13, atol=1e-13
    )

    # Forced batch tiling path matches untiled
    monkeypatch.setattr(desc2._plan, "_choose_schur_batch_tile", lambda schur, bs, dt: 2)
    eb_tile, fb_tile = jax.vmap(m2.get_energy_and_forces)(xyz_b)
    for i in range(xyz_b.shape[0]):
        ei, fi = m2.get_energy_and_forces(xyz_b[i])
        np.testing.assert_allclose(float(eb_tile[i]), float(ei), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(fb_tile[i]), np.asarray(fi), rtol=1e-12, atol=1e-12)


def test_schur_linear_fp32_dtype_fidelity(monkeypatch):
    basis = generate((3, 2), 3)
    B, s = _flat_from_nested(basis)
    desc64 = PolynomialDescriptor.from_flat(B, s, alpha=1.5, dtype=jnp.float64)
    desc32 = PolynomialDescriptor.from_flat(B, s, alpha=1.5, dtype=jnp.float32)
    monkeypatch.setattr(desc64._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)
    monkeypatch.setattr(desc32._plan, "_SCHUR_LINEAR_MIN_MONOS", 1)

    rng = np.random.default_rng(505)
    c64 = rng.normal(0.0, 0.2, size=desc64.feature_dim)
    m64 = PolynomialLinearModel(desc64, coeffs=jnp.asarray(c64, dtype=jnp.float64))
    m32 = PolynomialLinearModel(desc32, coeffs=jnp.asarray(c64, dtype=jnp.float32))
    xyz64 = jnp.asarray(rng.uniform(0.9, 2.2, size=(4, 5, 3)), dtype=jnp.float64)
    xyz32 = xyz64.astype(jnp.float32)

    e64, f64 = jax.vmap(m64.get_energy_and_forces)(xyz64)
    e32, f32 = jax.vmap(m32.get_energy_and_forces)(xyz32)
    assert e32.dtype == jnp.float32
    assert f32.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(e32), np.asarray(e64), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f32), np.asarray(f64), rtol=1e-5, atol=1e-5)


def test_schur_linear_skips_zero_materialization_from_scpip():
    desc = PolynomialDescriptor.from_scpip((3, 2), d_max=3, k_max=3, rule="connected")
    coeffs = jnp.ones(desc.feature_dim, dtype=jnp.float64)
    assert desc._plan.raw_flat_u8 is None
    assert desc._plan._get_schur_linear_plan(coeffs, force=True) is None
    model = PolynomialLinearModel(desc, coeffs=coeffs)
    xyz = jnp.asarray(np.random.default_rng(606).uniform(0.9, 2.2, (5, 3)), dtype=jnp.float64)
    e, f = model.get_energy_and_forces(xyz)
    assert np.isfinite(float(e)) and np.all(np.isfinite(np.asarray(f)))


def test_schur_linear_tiny_asymmetric_coeff_not_misclassified():
    """Pure relative tolerance must reject tiny asymmetric coefficients (no false symmetry)."""
    # 3 atoms, D=3 pairs: (0,1)=0, (0,2)=1, (1,2)=2
    monos = {((0, 1),): 1e-12, ((1, 1),): 0.0, ((2, 1),): 1.0}
    blocks = detect_symmetry_atom_blocks(3, monos)
    # Atoms 0 and 1 are NOT interchangeable because (0,2)=1e-12 vs (1,2)=1.0,
    # and atoms 1 and 2 are NOT interchangeable because (0,1)=1e-12 vs (0,2)=0.0!
    assert all(len(b) == 1 for b in blocks), blocks
