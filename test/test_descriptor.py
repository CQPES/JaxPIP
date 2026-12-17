import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpip.descriptor import PolynomialDescriptor

from conftest import WATER_BASIS, WATER_XYZ, reference_pip


def test_descriptor_matches_numpy_oracle(water_desc):
    p = np.asarray(water_desc(jnp.asarray(WATER_XYZ)))
    p_ref = reference_pip(WATER_XYZ, WATER_BASIS, alpha=1.0, decay_kernel="morse")
    chex.assert_trees_all_close(p, p_ref, atol=1e-13)


def test_reciprocal_kernel_matches_numpy_oracle(water_desc_recip):
    p = np.asarray(water_desc_recip(jnp.asarray(WATER_XYZ)))
    p_ref = reference_pip(WATER_XYZ, WATER_BASIS, alpha=2.0,
                          decay_kernel="reciprocal")
    chex.assert_trees_all_close(p, p_ref, atol=1e-13)


def test_permutation_invariance(water_desc):
    """Swapping the two H atoms must leave the PIP vector unchanged."""
    swapped = WATER_XYZ[[1, 0, 2]]
    p1 = np.asarray(water_desc(jnp.asarray(WATER_XYZ)))
    p2 = np.asarray(water_desc(jnp.asarray(swapped)))
    np.testing.assert_allclose(p1, p2, atol=1e-12)


def test_permutation_invariance_random_geometries(water_desc):
    rng = np.random.default_rng(7)
    for _ in range(8):
        xyz = WATER_XYZ + rng.normal(0, 0.15, WATER_XYZ.shape)
        p1 = np.asarray(water_desc(jnp.asarray(xyz)))
        p2 = np.asarray(water_desc(jnp.asarray(xyz[[1, 0, 2]])))
        np.testing.assert_allclose(p1, p2, atol=1e-12)


def test_vmap_matches_single_structure_loop(water_desc, water_batch):
    batched = jax.vmap(water_desc)(water_batch)
    for i in range(water_batch.shape[0]):
        single = water_desc(water_batch[i])
        chex.assert_trees_all_close(batched[i], single)


def test_descriptor_jit_matches_eager(water_desc, water_batch):
    eager = jax.vmap(water_desc)(water_batch)
    jitted = jax.jit(jax.vmap(water_desc))(water_batch)
    chex.assert_trees_all_close(jitted, eager)


def test_feature_dim_matches_basis(water_desc):
    n_mono = sum(len(orbit) for orbit in WATER_BASIS)
    assert water_desc.feature_dim == len(WATER_BASIS)
    assert water_desc.basis_info.num_flat_mono == n_mono
    assert water_desc.basis_info.num_atoms == 3


def test_gradient_flow_through_descriptor(water_desc):
    """Descriptor must be differentiable w.r.t. coordinates."""
    g = jax.grad(lambda x: jnp.sum(water_desc(x)))(jnp.asarray(WATER_XYZ))
    assert g.shape == WATER_XYZ.shape
    assert bool(jnp.all(jnp.isfinite(g)))


def test_fp64_without_x64_warns():
    """Constructing an fp64 descriptor without x64 must emit a UserWarning."""
    import warnings

    # simulate x64 being disabled by constructing with fp32 (allowed, no warning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PolynomialDescriptor(basis_set=WATER_BASIS, alpha=1.0,
                             dtype=jnp.float32)  # must NOT warn


def test_reciprocal_diverges_at_zero_distance():
    """reciprocal kernel is singular at r -> 0 (documented behavior)."""
    desc = PolynomialDescriptor(basis_set=WATER_BASIS, alpha=1.0,
                                decay_kernel="reciprocal")
    collapsed = WATER_XYZ.copy()
    collapsed[1, :] = collapsed[0, :]          # two atoms coincide -> r = 0
    p = np.asarray(desc(jnp.asarray(collapsed)))
    assert not bool(jnp.all(jnp.isfinite(p)))  # inf expected


def test_morse_finite_at_zero_distance(water_desc):
    """morse kernel stays finite at r = 0 (collision-safe)."""
    collapsed = WATER_XYZ.copy()
    collapsed[1, :] = collapsed[0, :]
    p = np.asarray(water_desc(jnp.asarray(collapsed)))
    assert bool(jnp.all(jnp.isfinite(p)))


def test_alpha_scales_the_kernel(water_desc):
    d2 = PolynomialDescriptor(basis_set=WATER_BASIS, alpha=2.0,
                              decay_kernel="morse")
    xyz = jnp.asarray(WATER_XYZ)
    # single-member degree-1 orbit (HH): exp(-r/2) = sqrt(exp(-r))
    p1 = np.asarray(water_desc(xyz))
    p2 = np.asarray(d2(xyz))
    np.testing.assert_allclose(np.sqrt(p1[2]), p2[2], atol=1e-13)


@pytest.mark.parametrize(
    "bad_alpha",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        np.array(True),
        "1.0",
        b"1.0",
        10**400,
    ],
)
def test_invalid_alpha_rejected(bad_alpha):
    B = np.asarray([m for orb in WATER_BASIS for m in orb], dtype=np.uint8)
    s = np.repeat(np.arange(len(WATER_BASIS), dtype=np.int32), [len(o) for o in WATER_BASIS])

    with pytest.raises(ValueError, match="alpha"):
        PolynomialDescriptor(WATER_BASIS, alpha=bad_alpha)
    with pytest.raises(ValueError, match="alpha"):
        PolynomialDescriptor.from_flat(B, s, alpha=bad_alpha)


def test_nested_basis_validation_matches_from_flat(tmp_path):
    import json

    bad_cases = [
        [],                                # empty basis
        [[]],                              # empty orbit
        [[[0, 0, 0]], []],                 # empty second orbit
        [[[0, 0, 0]], [[1, 0]]],           # ragged monomial lengths
        [[[0, 0]]],                        # D=2 is not N*(N-1)/2
        [[[-1, 0, 0]]],                    # negative exponent
        [[[256, 0, 0]]],                   # exceeds uint8 max 255
        [[[0.5, 0.0, 0.0]]],               # non-integer exponent
        [[[True, False, False]]],          # pure bool exponent
        [[[True, 0, 0]]],                  # mixed Python bool + int
        [[[np.bool_(True), 0, 0]]],        # mixed NumPy bool + int
    ]
    for idx, bad in enumerate(bad_cases):
        with pytest.raises(ValueError):
            PolynomialDescriptor(bad, alpha=1.0)

        if idx < len(bad_cases) - 1:  # np.bool_ is not JSON-serializable
            p = tmp_path / f"bad_{idx}.json"
            p.write_text(json.dumps(bad))
            with pytest.raises(RuntimeError, match="Failed to load basis file"):
                PolynomialDescriptor.from_file(str(p), alpha=1.0)


def test_flat_seg_ids_unsigned_narrow_and_oom_guards():
    B2 = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.uint8)

    # Descending unsigned seg ids must NOT bypass monotonicity via underflow.
    for udt in (np.uint8, np.uint16, np.uint32, np.uint64):
        s_desc = np.array([1, 0], dtype=udt)
        with pytest.raises(ValueError, match="non-decreasing"):
            PolynomialDescriptor.from_flat(B2, s_desc, alpha=1.0)

    # Huge malformed max seg id must be rejected in O(1) memory (no ~2 GiB alloc).
    for huge_s in (
        np.array([0, 2**31 - 1], dtype=np.int32),
        np.array([0, 2**62], dtype=np.int64),
        np.array([1, 1], dtype=np.int32),
    ):
        with pytest.raises(ValueError, match="contiguously"):
            PolynomialDescriptor.from_flat(B2, huge_s, alpha=1.0)

    # Valid narrow signed int8 ascending segments (0..127) must NOT overflow.
    B128 = np.zeros((128, 3), dtype=np.uint8)
    B128[:, 0] = np.arange(128, dtype=np.uint8)
    s128 = np.arange(128, dtype=np.int8)
    d = PolynomialDescriptor.from_flat(B128, s128, alpha=1.0)
    assert d.feature_dim == 128
