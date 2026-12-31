# AGENTS.md — Engineering Guidelines for JaxPIP

Read `SPEC.md` completely before designing, modifying, or reviewing any code in this repository.

---

## 1. Project Scope

JaxPIP is a data-driven, tensorized Permutation Invariant Polynomial (PIP / NR-PIP / FI / SC-PIP) evaluation library in JAX, with linear and neural-network PES models, analytical forces and Hessians, ASE integration, strict FP64 ONNX export, and C/C++/Fortran runtimes.

---

## 2. Hard Boundaries (DO / DO NOT)

### DO (Mandatory)

1. **Preserve Public API & Checkpoint Compatibility**
   - Keep `PolynomialDescriptor`, `PolynomialLinearModel`, `PolynomialNeuralNetwork`, `FeatureScaler`, `ISRU`, `JaxPIPCalculator`, `jaxpip.basis`, CLI commands, and `c_api/jaxpip.h` backward-compatible.
   - Never alter the Equinox PyTree leaf layout of `PolynomialLinearModel`, `PolynomialNeuralNetwork`, or `FeatureScaler`. Legacy `.eqx` checkpoints without `basis_sha256` must keep loading cleanly.
   - Keep `PolynomialDescriptor.basis_matrix` (`uint8`) and `poly_seg_ids` (`int32`) working as lazy `@property` accessors on flat/JSON plans, and keep the intentional `RuntimeError` guard on zero-materialization (`from_reps` / `from_scpip` / `from_nrpip`) plans so callers never accidentally expand gigabyte dense matrices.
2. **Pin `Precision.HIGHEST` Everywhere**
   - Every JAX matmul, dot product, and einsum must use `_mm_hi(...)` or explicit `precision=jax.lax.Precision.HIGHEST` so NVIDIA Tensor Core GPUs never silently downgrade FP32 to 10-bit TF32.
   - Use `_mm_hi` (calling the pre-monkeypatch `_ORIG_JNP_MATMUL`) rather than bare `jnp.matmul` so `jax2onnx`'s `JnpMatmulPlugin` cannot break `vmap` or reverse-mode AD.
3. **Prevent JAX Tracer Leaks in Lazy Caches**
   - Wrap any lazy creation of cached JAX arrays (such as `eval_irred_pure_fn`, `basis_matrix`, `poly_seg_ids`, or compiled Star-Chord constants) inside `with jax.ensure_compile_time_eval():`.
4. **Keep All Backends Exact & Transform-Complete**
   - Any algebraic rewrite must be verified exact at compile time (integer checks for invariant-ring steps; 2-point FP64 `rtol <= 1e-13` check for flat Star-Chord orbits; 3-point zero-memory FP64 `rtol <= 1e-12` check for `from_reps` Star-Chord orbits) with seamless fallback on rejection.
   - All evaluation paths must work under `jax.jit`, `jax.vmap`, `jax.value_and_grad`, `jax.jacfwd` (including nested `BatchTracer(JVPTracer)` in `jacfwd(vmap)`), `jax.hessian`, `eqx.filter_value_and_grad`, and strict FP64 `jax2onnx` export.
5. **Respect GPU / Pallas Hardware Rules**
   - Always pass `backend="triton"` to `pl.pallas_call` (do not fall back to Hopper `mosaic_gpu`, which rejects `f64` on Ada GPUs).
   - Place `N_tiles` on `grid[0]` and `grid_b` on `grid[1]` (CUDA limits `gridDim.y <= 65535`).
6. **Keep NN Layers Export-Differentiable**
   - Evaluate `PolynomialNeuralNetwork` layers through `_apply_layer` (which handles `eqx.nn.Linear` via `_mm_hi` and `eqx.nn.Lambda` via `layer.fn(h)`) so `jax2onnx`'s non-differentiable `eqx.nn.linear` / `eqx.nn.lambda` monkeypatches never break `get_energy_and_forces` export.
7. **Write Platform-Agnostic Tests**
   - Never hardcode `"cpu_scan"` where GPU selects `"pallas"`. Check `"pallas" if plan.platform == "gpu" else "cpu_scan"`.

### DO NOT (Strict Non-Goals)

1. **No New Mandatory Dependencies**: Core runtime dependencies in `pyproject.toml` are strictly `jax`, `equinox`, and `numpy`. Keep `ase`, `jax2onnx`, `pytest`, and `chex` optional. Do not add `scipy` to runtime code.
2. **No Basis-Family Special Flags**: Never add basis-family or molecule-specific switches. All acceleration (deduplication, invariant ring, Star-Chord, 1-wave) must be inferred automatically from generic `(B, s)`.
3. **No Export-Incompatible Primitives on the Export Path**: When `is_export_or_symbolic_tracing(x)` is True, never emit `custom_vmap`, `pallas_call`, `reverse=True` `lax.scan`, dynamic-batch `lax.slice` whose VJP becomes `lax.pad`, or 2D×2D `dot_general(..., lhs_contract=(0,))` (use `_mm_hi_export_safe` for two-variable matmuls during export without `JVPTracer`).
4. **No Floating-Point Atom-Count Recovery**: Always use `math.isqrt(1 + 8 * num_dist)`, never `int(... ** 0.5)`.
5. **No Silent Atom Reordering**: `B` columns bind 1:1 to `np.triu_indices(N, k=1)` in the caller's atom order.
6. **No Stale Benchmark Logs in Repo Root**: Keep ad-hoc profiling notes and benchmark artifacts out of tracked source commits.

---

## 3. Repository Map

```text
.
├── AGENTS.md                         # Engineering guardrails for contributors & agents
├── SPEC.md                           # Authoritative math, data, engine, and ABI spec
├── pyproject.toml                    # Package metadata, deps, extras, CLI entry point
├── jaxpip/
│   ├── basis/
│   │   ├── __init__.py               # load_basis, get_basis_info, flatten_basis, compress_*_to_reps, SC-PIP & NR-PIP exports
│   │   ├── msa.py                    # Pure-Python MSA 2.0.1 basis generator (zero jax import)
│   │   ├── nrpip.py                  # Pure-Python/NumPy Non-Redundant single-orbit PIP generator & Molien oracle (zero jax import)
│   │   ├── reps.py                   # Lossless PIP/SC-PIP/FI -> scpip_reps_v1 CSR compressor
│   │   └── scpip/                    # Built-in pure-Python/NumPy Global & Centered SC-PIP generator (zero jax import)
│   │       ├── __init__.py           # Public SC-PIP API exports
│   │       ├── filters.py            # Bitmask structural rules: hub_sc, connected, full
│   │       ├── schema.py             # Integer-partition micro-cluster template compiler & cache
│   │       ├── builder.py            # Dry-run planner, zero-duplicate scatter, & build_orbit_reps
│   │       ├── centered.py           # Centered local-cluster engine (expanded & CenteredOrbitRepBasis)
│   │       └── io.py                 # Atomic flat .npz, scpip_reps_v1, centered_scpip_reps_v1, & JSON I/O
│   ├── cli/entries.py                # `jaxpip` CLI: gen, scpip, nrpip, bas2json, convert, compress, show
│   ├── descriptor/
│   │   ├── polynomial_descriptor.py  # PolynomialDescriptor (JSON, flat .npz, from_flat, from_reps, from_scpip, from_nrpip)
│   │   ├── _validation.py            # Basis validation and exact orbit hashing
│   │   ├── _backends.py              # Tracing, HIGHEST matmul, XLA/scan evaluators
│   │   ├── _ring.py                  # Exact sparse invariant-ring reduction
│   │   ├── _schur_linear.py          # Unified Schur-block bilinear linear PIP compiler (d<=4)
│   │   ├── _pallas.py                # Pallas-Triton and adaptive GPU routing
│   │   ├── _star_chord_symbolic.py   # Atom blocks, symbolic orbit & K4 clique (k4_e6) classifiers
│   │   ├── _star_chord.py            # Contraction constants, sparse readout, K4 trace, flat & from_reps compilers
│   │   ├── _plan.py                  # CompiledBasisPlan orchestration, tiling, sparse N>64 forces & AD
│   │   └── kernel.py                 # Reference Morse / reciprocal kernels (HIGHEST precision)
│   ├── model/
│   │   ├── linear.py                 # PolynomialLinearModel + .eqx save/from_file
│   │   ├── network.py                # FeatureScaler, PolynomialNeuralNetwork + .eqx I/O
│   │   └── activation.py             # ISRU activation
│   ├── interface/calculator.py       # ASE JaxPIPCalculator (energy, forces, joint hessian)
│   ├── types/descriptor.py           # BasisInfo, InvariantBasis
│   └── utils/converter.py            # .BAS / .json / .json.gz / flat .npz converter
├── c_api/
│   ├── jaxpip.h                      # C/C++ header (init / eval / finalize)
│   ├── jaxpip_ort.cpp                # ONNX Runtime double-precision backend
│   ├── jaxpip_ov.cpp                 # OpenVINO double-precision backend
│   └── jaxpip_mod.f90                # Fortran ISO_C_BINDING module
├── .agents/skills/jaxpip/SKILL.md    # User-facing operational skill for using JaxPIP
└── test/
    ├── conftest.py                   # x64 setup, water oracle fixtures
    ├── test_basis.py                 # Basis I/O and metadata tests
    ├── test_basis_msa.py             # Pure-Python MSA generator oracle tests
    ├── test_basis_nrpip.py           # Built-in NR-PIP generator, Molien series, ring completeness/minimality, & CLI/AD tests
    ├── test_basis_scpip.py           # Built-in SC-PIP generator oracles, zero-jax import, global & centered reps
    ├── test_cli.py                   # CLI gen/scpip/show/convert/compress roundtrip tests
    ├── test_descriptor.py            # Descriptor invariance, kernels, AD tests
    ├── test_models.py                # Linear/NN forces, Hessian, save/load, batching
    ├── test_invariant_ring_guards.py # Invariant-ring & readout memory/FLOP safety guards
    ├── test_zero_mat_reps.py         # Zero-mat from_reps/from_scpip, FI compression, N>64 sparse forces
    ├── test_schur_linear.py          # Unified Schur-block bilinear linear PIP parity, AD, leaks, TF32
    └── test_inference_optimization.py# Ring, Star-Chord, 1-wave, .npz, precision, leaks, FP64 ONNX
```

---

## 4. Verification Workflow

Run the full regression suite after every change:

```bash
PYTHONPATH=. pytest test -v
```

Every PR modifying `jaxpip/descriptor/` or `jaxpip/model/` must verify all of the following:
1. **FP64 Exactness**: Descriptor, Linear, and PIP-NN `E`, `F`, `H` match independent flat evaluation within `rtol=1e-12, atol=1e-12` for both `"morse"` and `"reciprocal"`.
2. **Zero Tracer Leaks**: Lazy caches (`eval_irred_pure_fn`, `basis_matrix`, `poly_seg_ids`) pass under `with jax.checking_leaks():` inside `jax.jit`.
3. **TF32 Guard**: `test_highest_precision_dot_general_in_jaxpr` passes (every `dot_general` emits `(Precision.HIGHEST, Precision.HIGHEST)`), and on CUDA GPUs FP32 inference matches FP64 to IEEE-FP32 precision (`~1e-7`–`1e-5`) without setting global `jax_default_matmul_precision`.
4. **Strict FP64 ONNX Parity**: When `jax2onnx` and `onnxruntime` are installed, single `(N, 3)` and dynamic-batch `("B", N, 3)` exports for `desc`, `E`, and `E+F` contain only `DOUBLE` inputs/outputs, zero `FLOAT` tensors/casts, and match JAX FP64 to `1e-12`.
5. **GPU Hardware Verification**: Changes touching Pallas, GPU 1-wave, Star-Chord GPU dispatch, or matmul precision must also be verified on a CUDA GPU with `XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. pytest test -v`.
