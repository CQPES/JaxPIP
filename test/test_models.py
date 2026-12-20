import os

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpip.model import PolynomialLinearModel, PolynomialNeuralNetwork

from conftest import WATER_BASIS, WATER_XYZ


@pytest.fixture
def lin_model(water_desc):
    rng = np.random.default_rng(3)
    coeffs = rng.normal(0, 0.5, water_desc.feature_dim)
    return PolynomialLinearModel(descriptor=water_desc, coeffs=jnp.asarray(coeffs))


@pytest.fixture
def nn_model(water_desc):
    model = PolynomialNeuralNetwork(
        descriptor=water_desc, hidden_layers=[4],
        key=jax.random.PRNGKey(0), activation="tanh")
    # give the scaler a non-degenerate range from a few geometries
    rng = np.random.default_rng(5)
    xyzs = jnp.asarray(WATER_XYZ[None] + rng.normal(0, 0.1, (16, 3, 3)))
    p_all = jax.vmap(water_desc)(xyzs)
    v_all = jnp.linspace(-1.0, 1.0, 16)
    return model.update_scaler(p_all, v_all)


# ------------------------------------------------------------------
# forces
# ------------------------------------------------------------------
def test_forces_match_finite_differences(lin_model):
    xyz = jnp.asarray(WATER_XYZ)
    _, f = lin_model.get_energy_and_forces(xyz)
    h = 1.0e-5
    fd = np.zeros_like(np.asarray(xyz))
    for a in range(3):
        for c in range(3):
            xp = xyz.at[a, c].add(h)
            xm = xyz.at[a, c].add(-h)
            fd[a, c] = float((lin_model.get_energy(xm) - lin_model.get_energy(xp))
                             / (2 * h))
    np.testing.assert_allclose(np.asarray(f), fd, atol=1e-8)


def test_forces_match_finite_differences_nn(nn_model):
    xyz = jnp.asarray(WATER_XYZ)
    _, f = nn_model.get_energy_and_forces(xyz)
    h = 1.0e-5
    fd = np.zeros_like(np.asarray(xyz))
    for a in range(3):
        for c in range(3):
            xp = xyz.at[a, c].add(h)
            xm = xyz.at[a, c].add(-h)
            fd[a, c] = float((nn_model.get_energy(xm) - nn_model.get_energy(xp))
                             / (2 * h))
    np.testing.assert_allclose(np.asarray(f), fd, atol=1e-7)


def test_net_force_is_zero(lin_model, nn_model):
    for model in (lin_model, nn_model):
        _, f = model.get_energy_and_forces(jnp.asarray(WATER_XYZ))
        np.testing.assert_allclose(np.asarray(f).sum(axis=0), 0.0, atol=1e-14)


# ------------------------------------------------------------------
# hessian
# ------------------------------------------------------------------
def test_hessian_symmetric(lin_model):
    h = np.asarray(lin_model.get_hessian(jnp.asarray(WATER_XYZ)))
    assert h.shape == (9, 9)
    np.testing.assert_allclose(h, h.T, atol=1e-12)


def test_hessian_matches_finite_difference_of_forces(lin_model):
    xyz = jnp.asarray(WATER_XYZ)
    h = np.asarray(lin_model.get_hessian(xyz))
    hfd = np.zeros_like(h)
    eps = 1.0e-5
    for i in range(9):
        a, c = divmod(i, 3)
        fp = np.asarray(lin_model.get_energy_and_forces(
            xyz.at[a, c].add(eps))[1]).reshape(-1)
        fm = np.asarray(lin_model.get_energy_and_forces(
            xyz.at[a, c].add(-eps))[1]).reshape(-1)
        hfd[:, i] = -(fp - fm) / (2 * eps)     # dF/dx = -d2E/dx2
    np.testing.assert_allclose(h, hfd, atol=1e-6)


# ------------------------------------------------------------------
# serialization roundtrip
# ------------------------------------------------------------------
def test_linear_save_load_roundtrip(lin_model, water_desc, tmp_path):
    import json

    basis_file = tmp_path / "basis.json"
    basis_file.write_text(json.dumps(WATER_BASIS))
    model_file = lin_model.save(str(tmp_path / "lin.eqx"))
    assert os.path.isabs(model_file)

    loaded = PolynomialLinearModel.from_file(
        basis_file=str(basis_file), model_file=model_file)
    rng = np.random.default_rng(11)
    xyzs = jnp.asarray(WATER_XYZ[None] + rng.normal(0, 0.1, (4, 3, 3)))
    e1 = jax.vmap(lin_model.get_energy)(xyzs)
    e2 = jax.vmap(loaded.get_energy)(xyzs)
    chex.assert_trees_all_close(e1, e2)


def test_nn_save_load_roundtrip(nn_model, tmp_path):
    import json

    basis_file = tmp_path / "basis.json"
    basis_file.write_text(json.dumps(WATER_BASIS))
    model_file = nn_model.save(str(tmp_path / "nn.eqx"))

    loaded = PolynomialNeuralNetwork.from_file(
        basis_file=str(basis_file), model_file=model_file)
    rng = np.random.default_rng(12)
    xyzs = jnp.asarray(WATER_XYZ[None] + rng.normal(0, 0.1, (4, 3, 3)))
    e1 = jax.vmap(nn_model.get_energy)(xyzs)
    e2 = jax.vmap(loaded.get_energy)(xyzs)
    chex.assert_trees_all_close(e1, e2)


def test_update_coeffs_changes_energy_linearly(lin_model):
    xyz = jnp.asarray(WATER_XYZ)
    p = lin_model.descriptor(xyz)
    new_coeffs = jnp.zeros_like(lin_model.coeffs)
    m2 = lin_model.update_coeffs(new_coeffs)
    np.testing.assert_allclose(float(m2.get_energy(xyz)), 0.0, atol=1e-15)
    # E(new) - E(old) = dc . p
    dc = jnp.asarray(np.random.default_rng(9).normal(0, 0.3, p.shape))
    m3 = lin_model.update_coeffs(lin_model.coeffs + dc)
    expected = float(lin_model.get_energy(xyz)) + float(jnp.dot(dc, p))
    np.testing.assert_allclose(float(m3.get_energy(xyz)), expected, atol=1e-12)


# ------------------------------------------------------------------
# batching
# ------------------------------------------------------------------
def test_batched_energy_matches_loop(lin_model, water_batch):
    batched = jax.vmap(lin_model.get_energy)(water_batch)
    for i in range(water_batch.shape[0]):
        chex.assert_trees_all_close(batched[i], lin_model.get_energy(water_batch[i]))


def test_batched_forces_match_loop(lin_model, water_batch):
    batched = jax.vmap(lin_model.get_energy_and_forces)(water_batch)
    for i in range(water_batch.shape[0]):
        _, f_single = lin_model.get_energy_and_forces(water_batch[i])
        chex.assert_trees_all_close(batched[1][i], f_single)


def test_nn_custom_activation_save_load_roundtrip(water_desc, tmp_path):
    import json
    import equinox as eqx

    basis_file = tmp_path / "basis.json"
    basis_file.write_text(json.dumps(WATER_BASIS))
    rng = np.random.default_rng(21)
    xyzs = jnp.asarray(WATER_XYZ[None] + rng.normal(0, 0.1, (8, 3, 3)))
    p_all = jax.vmap(water_desc)(xyzs)
    v_all = jnp.linspace(-1.0, 1.0, 8)

    class ScaledSwish(eqx.Module):
        beta: jax.Array

        def __call__(self, x):
            return x * jax.nn.sigmoid(self.beta * x)

    for tag, act_factory in (
        ("callable", lambda: jax.nn.silu),
        ("lambda", lambda: eqx.nn.Lambda(jax.nn.gelu)),
        ("module", lambda: ScaledSwish(beta=jnp.asarray(1.75))),
    ):
        model = PolynomialNeuralNetwork(
            descriptor=water_desc,
            hidden_layers=[4, 4],
            key=jax.random.PRNGKey(7),
            activation=act_factory(),
        ).update_scaler(p_all, v_all)
        assert model._activation_name == "custom"

        ckpt = model.save(str(tmp_path / f"nn_{tag}.eqx"))

        # Omitting activation on a custom checkpoint must raise a clear ValueError.
        with pytest.raises(ValueError, match="custom activation"):
            PolynomialNeuralNetwork.from_file(str(basis_file), ckpt)

        # Passing a built-in activation string to a custom checkpoint must fail.
        with pytest.raises(ValueError, match="activation mismatch"):
            PolynomialNeuralNetwork.from_file(str(basis_file), ckpt, activation="tanh")

        # Passing the matching custom activation restores weights & outputs exactly.
        loaded = PolynomialNeuralNetwork.from_file(
            str(basis_file),
            ckpt,
            activation=act_factory(),
        )
        e1, f1 = jax.vmap(model.get_energy_and_forces)(xyzs)
        e2, f2 = jax.vmap(loaded.get_energy_and_forces)(xyzs)
        chex.assert_trees_all_close(e1, e2, atol=1e-14)
        chex.assert_trees_all_close(f1, f2, atol=1e-14)

    # Built-in checkpoint rejects mismatched built-in string OR custom callable override.
    tanh_model = PolynomialNeuralNetwork(
        descriptor=water_desc,
        hidden_layers=[4],
        key=jax.random.PRNGKey(8),
        activation="tanh",
    ).update_scaler(p_all, v_all)
    tanh_ckpt = tanh_model.save(str(tmp_path / "nn_tanh.eqx"))
    with pytest.raises(ValueError, match="activation mismatch"):
        PolynomialNeuralNetwork.from_file(str(basis_file), tanh_ckpt, activation="isru")
    with pytest.raises(ValueError, match="activation mismatch"):
        PolynomialNeuralNetwork.from_file(str(basis_file), tanh_ckpt, activation=jax.nn.silu)
    with pytest.raises(ValueError, match="activation mismatch"):
        PolynomialNeuralNetwork.from_file(
            str(basis_file), tanh_ckpt, activation=eqx.nn.Lambda(jax.nn.tanh)
        )

    # Unknown built-in string raises ValueError (never bare KeyError).
    with pytest.raises(ValueError, match="Unsupported built-in activation"):
        PolynomialNeuralNetwork(
            descriptor=water_desc,
            hidden_layers=[4],
            key=jax.random.PRNGKey(9),
            activation="relu",
        )

    # Legacy header omitting the "activation" key defaults to "tanh" cleanly.
    with open(tanh_ckpt, "rb") as f:
        hdr = json.loads(f.readline().decode("utf-8"))
        body = f.read()
    hdr.pop("activation", None)
    legacy_ckpt = str(tmp_path / "nn_legacy_no_act.eqx")
    with open(legacy_ckpt, "wb") as f:
        f.write((json.dumps(hdr) + "\n").encode("utf-8"))
        f.write(body)
    loaded_legacy = PolynomialNeuralNetwork.from_file(str(basis_file), legacy_ckpt)
    e_ref = jax.vmap(tanh_model.get_energy)(xyzs)
    e_leg = jax.vmap(loaded_legacy.get_energy)(xyzs)
    chex.assert_trees_all_close(e_ref, e_leg, atol=1e-14)


# ------------------------------------------------------------------
# FeatureScaler exact zero-bias & zero-span AD safety
# ------------------------------------------------------------------
def test_feature_scaler_tiny_span_and_zero_span_ad_safety():
    from jaxpip.model import FeatureScaler

    # Includes a tiny non-zero span (1e-13, smaller than legacy eps=1e-12)
    # alongside a regular span and an exact zero-span (constant) feature.
    p_min = jnp.asarray([1.0e-14, 0.25, 3.0], dtype=jnp.float64)
    p_max = jnp.asarray([1.1e-13, 1.75, 3.0], dtype=jnp.float64)
    scaler = FeatureScaler(
        p_min=p_min,
        p_max=p_max,
        V_min=jnp.asarray(-1.0e-13, dtype=jnp.float64),
        V_max=jnp.asarray(1.0e-13, dtype=jnp.float64),
    )

    # Tiny span maps endpoints exactly to [-1, +1] (no eps=1e-12 shrinkage bias);
    # zero-span feature maps cleanly to 0.0 without division by zero.
    np.testing.assert_allclose(
        np.asarray(scaler.rescale_p(p_min)), [-1.0, -1.0, 0.0], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(scaler.rescale_p(p_max)), [1.0, 1.0, 0.0], rtol=1e-12, atol=1e-12
    )
    p_mid = 0.5 * (p_min + p_max)
    np.testing.assert_allclose(
        np.asarray(scaler.rescale_p(p_mid)), [0.0, 0.0, 0.0], rtol=1e-12, atol=1e-12
    )

    # AD through rescale_p and scale_and_offset is finite with zero NaN on zero-span entry.
    grad_p = jax.grad(lambda x: jnp.sum(scaler.rescale_p(x)))(p_mid)
    assert np.all(np.isfinite(np.asarray(grad_p)))
    np.testing.assert_allclose(
        np.asarray(grad_p), [2.0 / 1.0e-13, 2.0 / 1.5, 0.0], rtol=1e-12, atol=1e-12
    )

    # unscale_V maps [-1, +1] exactly to [V_min, V_max] even for tiny energy spans.
    np.testing.assert_allclose(
        float(scaler.unscale_V(jnp.asarray(-1.0, dtype=jnp.float64))),
        -1.0e-13,
        rtol=1e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        float(scaler.unscale_V(jnp.asarray(1.0, dtype=jnp.float64))),
        1.0e-13,
        rtol=1e-14,
        atol=0.0,
    )


def test_nn_folded_readout_matches_explicit_tiny_span_scaler(water_desc):
    import equinox as eqx
    from jaxpip.model import FeatureScaler

    model = PolynomialNeuralNetwork(
        descriptor=water_desc,
        hidden_layers=[4],
        key=jax.random.PRNGKey(42),
        activation="tanh",
    )
    p0 = water_desc(jnp.asarray(WATER_XYZ))[1:]
    # Give every non-constant feature a tiny 1e-13 span so legacy +1e-12 would fail.
    p_min = p0 - 0.5e-13
    p_max = p0 + 0.5e-13
    tiny_scaler = FeatureScaler(
        p_min=p_min,
        p_max=p_max,
        V_min=jnp.asarray(-0.5, dtype=jnp.float64),
        V_max=jnp.asarray(0.5, dtype=jnp.float64),
    )
    model = eqx.tree_at(lambda m: m.scaler, model, tiny_scaler)

    xyz = jnp.asarray(WATER_XYZ)
    e_folded, f_folded = model.get_energy_and_forces(xyz)
    e_explicit = model._eval_all_layers(model.scaler.rescale_p(p0))
    np.testing.assert_allclose(float(e_folded), float(e_explicit), rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(np.asarray(f_folded)))

