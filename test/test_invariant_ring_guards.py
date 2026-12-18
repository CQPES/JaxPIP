"""Regression tests for data-driven Pass 1 invariant-ring guards."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpip.basis.msa import generate
from jaxpip.descriptor import PolynomialDescriptor
import jaxpip.descriptor._plan as plan_mod

from conftest import reference_pip


def _assert_flat_parity(desc, basis, kernel):
    rng = np.random.default_rng(91)
    xyz = jnp.asarray(rng.uniform(0.7, 2.1, (desc.basis_info.num_atoms, 3)))
    actual = np.asarray(jax.jit(desc)(xyz))
    expected = reference_pip(np.asarray(xyz), basis, alpha=1.2, decay_kernel=kernel)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kernel", ["morse", "reciprocal"])
def test_singleton_orbits_skip_ring_before_product_enumeration(monkeypatch, kernel):
    """A large zero-symmetry basis must never build a product-relation matrix."""
    basis = generate((1, 1, 1, 1, 1), 5)

    def unexpected_pivot(*args, **kwargs):
        raise AssertionError("singleton orbits reached dense pivot selection")

    monkeypatch.setattr(plan_mod, "_select_pivots_sparse", unexpected_pivot)
    monkeypatch.setattr(plan_mod.CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 1)
    monkeypatch.setattr(plan_mod, "compile_star_chord_irred", unexpected_pivot)
    desc = PolynomialDescriptor(basis, alpha=1.2, decay_kernel=kernel, dtype=jnp.float64)
    assert desc.basis_info.num_flat_mono >= 512
    assert np.all(desc._plan.raw_orbit_len == 1)
    assert desc._plan.compiled_steps == []
    _ = desc._plan.eval_irred_pure_fn
    _assert_flat_parity(desc, basis, kernel)


def test_target_guard_keeps_small_degrees_and_skips_large_degrees(monkeypatch):
    """The target bound applies per degree, not to the whole basis."""
    basis = generate((4, 1), 5)
    monkeypatch.setattr(plan_mod, "_MAX_RING_TARGETS", 64)
    desc = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)
    # Degree 2 has 53 targets; degrees 3..5 exceed the patched bound.
    assert len(desc._plan.compiled_steps) == 1
    assert desc._plan.compiled_steps[0][4].shape[1] < 64
    _assert_flat_parity(desc, basis, "morse")


def test_matrix_memory_guard_keeps_small_degrees_and_skips_large_degrees(monkeypatch):
    """A dense temporary is bounded before bincount materializes it."""
    basis = generate((4, 1), 5)
    monkeypatch.setattr(plan_mod, "_MAX_RING_MATRIX_BYTES", 100_000)
    desc = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)
    # Degree 2 needs 68 * 53 * 8 bytes; degree 3 needs 246 * 125 * 8.
    assert len(desc._plan.compiled_steps) == 1
    assert desc._plan.compiled_steps[0][4].shape[1] == 43
    _assert_flat_parity(desc, basis, "morse")


def test_solve_work_guard_keeps_small_degrees_and_skips_large_degrees(monkeypatch):
    """The host solve is bounded independently of dense matrix storage."""
    basis = generate((4, 1), 5)
    monkeypatch.setattr(plan_mod, "_MAX_RING_SOLVE_FLOPS", 100_000)
    desc = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)
    # Degree 2 solves 43 columns; degree 3 would solve 118 columns.
    assert len(desc._plan.compiled_steps) == 1
    assert desc._plan.compiled_steps[0][4].shape[1] == 43
    _assert_flat_parity(desc, basis, "morse")


def test_unprofitable_ring_step_skipped_while_profitable_step_remains(monkeypatch):
    basis = generate((4, 1), 5)
    original = plan_mod._ring_step_is_profitable

    def reject_large_steps(n_sel, n_irr, n_sol, *args):
        return n_sol <= 50 and original(n_sel, n_irr, n_sol, *args)

    monkeypatch.setattr(plan_mod, "_ring_step_is_profitable", reject_large_steps)
    desc = PolynomialDescriptor(basis, alpha=1.2, dtype=jnp.float64)
    # The profitable degree-2 step survives; larger ring steps are rejected.
    assert len(desc._plan.compiled_steps) == 1
    assert desc._plan.compiled_steps[0][4].shape[1] == 43
    _assert_flat_parity(desc, basis, "morse")


def test_ring_profitability_uses_dense_and_nonzero_arithmetic():
    # Dense GEMM: (8 + 2) * 6 = 60 multiply-adds versus 10 * 4 = 40
    # saved factor operations.  The step is rejected.
    assert not plan_mod._ring_step_is_profitable(8, 2, 6, 10, 4, 48, 12)
    # Sparse arithmetic alone cannot bypass the FLOPs check for a mostly dense
    # matrix: 40 nonzeros are profitable, but 60 dense multiply-adds are not.
    assert not plan_mod._ring_step_is_profitable(8, 2, 6, 12, 4, 28, 12)
    # The same dense dimensions are allowed when nonzero arithmetic is small;
    # this preserves the measured sparse-BLAS ring wins.
    assert plan_mod._ring_step_is_profitable(8, 2, 6, 10, 4, 20, 10)
    # A genuinely profitable dense step needs no sparse exception.
    assert plan_mod._ring_step_is_profitable(8, 2, 6, 20, 4, 48, 12)


@pytest.mark.parametrize(
    "capability,expected",
    [("7.0", False), ("7.5", False), ("8.0", True), ("8.9", True),
     ("9.0", True), (None, False), ("malformed", False), (True, False), ((8, 0), True), (9, True)],
)
def test_pallas_triton_requires_sm80(monkeypatch, capability, expected):
    from types import SimpleNamespace

    device = SimpleNamespace(compute_capability=capability)
    monkeypatch.setattr(plan_mod, "_HAS_PALLAS_TRITON", True)
    monkeypatch.setattr(plan_mod.jax, "devices", lambda platform=None: [device])
    assert plan_mod._pallas_triton_supported() is expected
    assert plan_mod._pallas_triton_supported("gpu") is expected
    assert plan_mod._pallas_triton_supported("cpu") is False


def test_pallas_triton_fails_closed_without_gpu(monkeypatch):
    monkeypatch.setattr(plan_mod, "_HAS_PALLAS_TRITON", True)

    def no_gpu(platform=None):
        if platform == "gpu":
            raise RuntimeError("no GPU")
        return []

    monkeypatch.setattr(plan_mod.jax, "devices", no_gpu)
    assert not plan_mod._pallas_triton_supported()
    monkeypatch.setattr(plan_mod, "_HAS_PALLAS_TRITON", False)
    assert not plan_mod._pallas_triton_supported("gpu")


def test_mocked_volta_plan_uses_cpu_scan(monkeypatch):
    from types import SimpleNamespace

    real_devices = plan_mod.jax.devices
    gpu = SimpleNamespace(platform="gpu", compute_capability="7.0")
    monkeypatch.setattr(plan_mod, "_HAS_PALLAS_TRITON", True)
    monkeypatch.setattr(
        plan_mod.jax, "devices",
        lambda platform=None: [gpu] if platform in (None, "gpu") else real_devices(platform),
    )

    def unexpected_pallas(*args, **kwargs):
        raise AssertionError("Volta must not construct a Triton Pallas evaluator")

    monkeypatch.setattr(plan_mod, "PallasOrbitEvaluator", unexpected_pallas)
    basis = generate((1,) * 10, 4)
    desc = PolynomialDescriptor(basis, dtype=jnp.float64)
    assert desc._plan.platform == "gpu"
    assert desc._plan.m_irr_total > 4096
    assert desc._plan.chosen_irred_backend == "cpu_scan"


def test_mocked_volta_star_chord_skips_adaptive_pallas(monkeypatch):
    from types import SimpleNamespace
    from jaxpip.descriptor._plan import CompiledBasisPlan
    from test_inference_optimization import (
        _block_group_flat, _s5_s3_all_six_families_seeds,
    )

    real_devices = plan_mod.jax.devices
    gpu = SimpleNamespace(platform="gpu", compute_capability="7.0")
    monkeypatch.setattr(plan_mod, "_HAS_PALLAS_TRITON", True)
    monkeypatch.setattr(
        plan_mod.jax, "devices",
        lambda platform=None: [gpu] if platform in (None, "gpu") else real_devices(platform),
    )
    monkeypatch.setattr(CompiledBasisPlan, "_STAR_CHORD_MIN_MONOS", 512)
    # Distinct power-scaled seeds avoid ring reduction and exceed the Pallas
    # batch threshold without requiring an external basis file.
    seeds = []
    for power in range(1, 6):
        seeds.extend({edge: power * exponent for edge, exponent in seed.items()}
                     for seed in _s5_s3_all_six_families_seeds())
    B, s = _block_group_flat((5, 3), seeds)
    plan = CompiledBasisPlan.from_flat(
        B, s, dtype=jnp.float64, min_saved_monos=10**9
    )
    assert plan.platform == "gpu"
    assert plan.m_irr_total > 4096
    assert plan.chosen_irred_backend == "star_chord"
    assert plan._sc_gpu_pallas_small is None


def test_star_chord_profitability_rejects_tiny_orbits_and_huge_readout():
    from jaxpip.descriptor._star_chord import (
        _star_chord_compression_is_profitable,
        _star_chord_readout_is_profitable,
    )

    assert not _star_chord_compression_is_profitable(155_364, 15_438)
    assert not _star_chord_compression_is_profitable(231_787, 13_743)
    assert _star_chord_compression_is_profitable(60_274, 480)
    assert not _star_chord_readout_is_profitable(12_649, 10_526, 102_369, 7)
    assert not _star_chord_readout_is_profitable(12_405, 9_487, 148_895, 6)
    assert not _star_chord_readout_is_profitable(8_172, 6_227, 545_859, 6)
    # Measured winning A6B2C/FI/ethanol-class readouts remain profitable.
    assert _star_chord_readout_is_profitable(8_507, 6_568, 1_697_649, 6)
    assert _star_chord_readout_is_profitable(2_052, 1_424, 215_420, 5)
    assert _star_chord_readout_is_profitable(366, 309, 25_173, 5)


def test_low_compression_star_chord_rejected_eager_and_lazy(monkeypatch):
    def unexpected_compile(*args, **kwargs):
        raise AssertionError("low-compression basis reached Star-Chord compiler")

    monkeypatch.setattr(plan_mod, "compile_star_chord_irred", unexpected_compile)
    basis = generate((3, 2, 1), 7)
    eager = PolynomialDescriptor(basis, dtype=jnp.float64)._plan
    assert eager.m_irr_total / eager.n_irr_orbits < 32
    assert eager.star_chord_plan is None
    monkeypatch.setattr(eager, "_STAR_CHORD_MIN_MONOS", 10**9)
    lazy = PolynomialDescriptor(basis, dtype=jnp.float64)._plan
    assert lazy.star_chord_plan is None
    assert lazy.eval_irred_pure_fn is not None
    assert lazy.star_chord_plan is None


def test_fragmented_short_orbit_gpu_1wave_routing():
    """Short-orbit low-compression bases (avg_irr_orb < 32) route to GPU 1-wave within VRAM cap."""
    from types import SimpleNamespace

    plan = PolynomialDescriptor(generate((3, 2), 4), dtype=jnp.float64)._plan
    plan._gpu_1wave_E_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    plan._gpu_1wave_seg = jnp.zeros((1,), dtype=jnp.int32)
    plan.chosen_irred_backend = "pallas"

    # ABCDE d8: 43,758 singletons -> both b=1 and b=512 use 1-wave; b=4096 stays bounded on Pallas.
    plan.basis_info = SimpleNamespace(num_flat_mono=43_758)
    plan.m_irr_total = 43_758
    plan.n_irr_orbits = 43_758
    assert plan._should_use_gpu_1wave(1, jnp.float64) is True
    assert plan._should_use_gpu_1wave(512, jnp.float64) is True
    assert plan._should_use_gpu_1wave(4096, jnp.float64) is False
    assert plan._should_use_gpu_1wave_desc(512) is True

    # A4BCD d6: 296,010 monos, 13,743 short irr orbits (avg 16.9) -> b=1 uses 1-wave, b=512 stays on Pallas.
    plan.basis_info = SimpleNamespace(num_flat_mono=296_010)
    plan.m_irr_total = 231_787
    plan.n_irr_orbits = 13_743
    assert plan._should_use_gpu_1wave(1, jnp.float64) is True
    assert plan._should_use_gpu_1wave(1, jnp.float32) is True
    assert plan._should_use_gpu_1wave(512, jnp.float64) is False
    assert plan._should_use_gpu_1wave_desc(1) is True
    assert plan._should_use_gpu_1wave_desc(512) is False

    # Long-orbit low-compression basis (avg_irr_orb >= 32) stays on Pallas for M > 25k.
    plan.basis_info = SimpleNamespace(num_flat_mono=200_000)
    plan.m_irr_total = 199_000
    plan.n_irr_orbits = 1_000
    assert plan._should_use_gpu_1wave(1, jnp.float64) is False
    assert plan._should_use_gpu_1wave(512, jnp.float64) is False
    assert plan._should_use_gpu_1wave_desc(1) is False
