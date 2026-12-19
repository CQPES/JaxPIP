# SPEC.md — Technical Specification for JaxPIP

This document is the authoritative specification for JaxPIP's mathematical definitions, data formats, public API contracts, multi-backend inference engine, serialization protocol, and numerical/AD/ONNX invariants.

---

## 1. Mission & Design Contract

JaxPIP evaluates arbitrary polynomial-based permutation invariant descriptors (MSA PIPs, Fundamental Invariants (FIs), Global SC-PIPs, etc.) and derived potential energy surface (PES) models in JAX from a single, basis-agnostic data representation: an exponent matrix $B$ and segment vector $s$.

Core invariants:
1. **Basis-agnostic, data-driven**: No per-molecule code generation and no basis-family flags. Any valid `(B, s)` or `InvariantBasis` feeds the same descriptor, model, AD, ASE, ONNX, and C/Fortran pipeline.
2. **Exact mathematical equivalence**: Every algebraic rewrite (orbit deduplication, invariant-ring reduction, top-degree readout folding, $O(N^3)$ Hub-Spoke-Chord contraction) and every execution backend (`xla`, `star_chord`, `pallas`, `cpu_scan`, `gpu_1wave`, `pure_lax`) must match direct flat evaluation to machine precision in FP64 (zero approximation).
3. **Stable public API & checkpoint compatibility**: Public signatures, Equinox PyTree leaf layouts, and legacy `.eqx` checkpoints remain backward-compatible.

---

## 2. Mathematical Definitions & Data Conventions

### 2.1 Geometry & Pair-Index Ordering

- Input Cartesian coordinates `xyz` have shape `(N, 3)` for a single configuration (or `(..., N, 3)` under `jax.vmap` / batched evaluation).
- Same-element atoms are grouped contiguously according to the basis definition; JaxPIP **never** silently reorders atoms.
- Internuclear distances $r \in \mathbb{R}^D$, with $D = \binom{N}{2} = N(N-1)/2$, are ordered strictly by `np.triu_indices(N, k=1)` (row-major upper triangle, $0 \le i < j < N$):
  $$\operatorname{col}(i, j) = i N - \frac{i(i+1)}{2} + (j - i - 1).$$
- Recovering $N$ from $D$ must use exact integer arithmetic (`math.isqrt(1 + 8 * D)`), never floating-point `sqrt`.

### 2.2 Decay Kernels

Distance variables $y \in \mathbb{R}^D$ (and log-space variables $u = \ln y$) are defined by `decay_kernel` and runtime parameter `alpha` ($\alpha > 0$, never stored inside basis files):

| `decay_kernel` | $y_d(r_d)$ | $u_d(r_d) = \ln y_d$ |
| :--- | :--- | :--- |
| `"morse"` (default) | $\exp(-r_d / \alpha)$ | $-r_d / \alpha$ |
| `"reciprocal"` | $\alpha / r_d$ | $\ln \alpha - \ln r_d$ |

### 2.3 Descriptor Semantics

Given an exponent matrix $B \in \mathbb{Z}_{\ge 0}^{M \times D}$ and segment IDs $s \in \{0, \dots, P - 1\}^M$:

$$p_k(y) = \sum_{\substack{0 \le m < M \\ s_m = k}} \prod_{d=0}^{D-1} y_d^{B_{m, d}} = \sum_{\substack{0 \le m < M \\ s_m = k}} \exp\!\left((B u)_m\right), \qquad k = 0, \dots, P - 1.$$

- `s = 0` is conventionally the degree-0 constant orbit (`B[0] = 0`, $p_0 \equiv 1$): `PolynomialLinearModel` uses $p_0$ as its energy offset, and `PolynomialNeuralNetwork` drops `p[0]` before scaling `p[1:]`.
- Duplicate orbits (identical exponent multisets across distinct segment IDs) are allowed: the engine deduplicates internally and restores the full $P$-vector / folded weights without altering output ordering.

---

## 3. Basis Formats & Validation

JaxPIP accepts two basis representations with identical mathematical meaning:

1. **Nested JSON (`InvariantBasis`)**: `.json` or `.json.gz`, type `List[List[List[int]]]` (`orbits -> monomials -> exponents`).
2. **Flat binary (`.npz` or in-memory `from_flat`)**:
   - Keys `("B", "s")` or `("basis_matrix", "poly_seg_ids")` loaded with `allow_pickle=False`.
   - `B`: 2-D integer array `(M, D)`, $M \ge 1$, values in `[0, 255]` (`uint8`), with $D = N(N-1)/2$ verified via exact perfect-square check `root * root == 8 * D + 1`.
   - `s`: 1-D integer array `(M,)` (`int32`), non-decreasing, covering `0 .. P - 1` contiguously with no empty segments.
   - Violations raise `ValueError` in `from_flat` and `RuntimeError` in `from_file`.
3. **Pure-Python MSA generator**: `jaxpip.basis.msa.generate(atom_counts, max_degree)` reproduces MSA 2.0.1 orbit partitioning and ordering without any external binary.

### 3.1 Basis Fingerprint

`CompiledBasisPlan.basis_fingerprint()` computes and lazily caches a SHA-256 hex digest over:
- ASCII header `f"{M}:{D}:{P}|"`,
- raw contiguous `uint8` bytes of `B`,
- raw contiguous `int32` bytes of `orbit_len`.

Any change to basis content, shape, or polynomial ordering alters the digest. Both `.json`/`.json.gz` and `.npz` representations of the same basis yield the exact same fingerprint.

---

## 4. Public API & Persistence Contracts

### 4.1 Core Python Classes

- **`PolynomialDescriptor`** (`jaxpip.descriptor`):
  - `__init__(basis_set, alpha=1.0, decay_kernel="morse", dtype=jnp.float64)`
  - `from_file(basis_file, decay_kernel="morse", alpha=1.0, dtype=jnp.float64)` (dispatches `.npz` through `from_flat`, JSON through `load_basis`)
  - `from_flat(basis_matrix, poly_seg_ids, decay_kernel="morse", alpha=1.0, dtype=jnp.float64)`
  - Rejects non-floating `dtype` (`ValueError`) and unknown `decay_kernel` (`KeyError`); warns if `dtype == jnp.float64` while `jax_enable_x64` is False.
  - `__call__(xyz) -> (P,)`
  - Properties: `feature_dim -> P`, `basis_info: BasisInfo`, plus lazy backward-compatible `@property` accessors `basis_matrix` (`uint8`) and `poly_seg_ids` (`int32`).
- **`PolynomialLinearModel(eqx.Module)`** (`jaxpip.model`):
  - Fields (frozen leaf layout): `descriptor` (static), `coeffs: jax.Array` `(P,)`, `dtype` (static).
  - Methods: `update_coeffs(new_coeffs)`, `get_energy(xyz)`, `get_energy_and_forces(xyz)`, `get_hessian(xyz)`, `save(model_file)`, `from_file(basis_file, model_file)`.
- **`PolynomialNeuralNetwork(eqx.Module)`** (`jaxpip.model`):
  - Fields (frozen leaf layout): `descriptor` (static), `layers: eqx.nn.Sequential`, `scaler: FeatureScaler`, `dtype` (static), `_hidden_layers` (static), `_activation_name` (static).
  - `FeatureScaler(eqx.Module)`: `p_min`, `p_max`, `V_min`, `V_max`, `eps=1e-12`; evaluates rescaling via pre-divided FMA (`p * scale + offset`).
  - Supported built-in activations: `"tanh"` (`eqx.nn.Lambda(jax.nn.tanh)`) and `"isru"` (`ISRU`).
  - Methods: `update_scaler(p_all, V_all)`, `get_energy(xyz)`, `get_energy_and_forces(xyz)`, `get_hessian(xyz)`, `save(model_file)`, `from_file(basis_file, model_file, activation=None)`. For checkpoints saved with a custom callable/module activation (`"custom"`), callers pass the matching `activation` to `from_file`.
- **`JaxPIPCalculator(ase.calculators.calculator.Calculator)`** (`jaxpip.interface`, optional `ase`):
  - `__init__(model, to_angstrom=1.0, to_eV=1.0, **kwargs)`
  - Implements `"energy"`, `"forces"`, and `"hessian"` (`get_hessian(atoms)`).
  - Uses `@jax.jit` kernels with precomputed unit factors; requesting `"hessian"` computes `(energy, forces, hessian)` in one joint pass.
- **CLI** (`jaxpip` entry point):
  - `jaxpip gen --mol COUNTS --degree D [OUT] [--gz | --npz]`
  - `jaxpip bas2json BAS_FILE [JSON_FILE] [--gz]`
  - `jaxpip convert INPUT_FILE OUTPUT_FILE` (`.BAS`/`.json`/`.json.gz`/`.npz` -> `.json`/`.json.gz`/`.npz`)
  - `jaxpip show BASIS_FILE` (`.json`, `.json.gz`, `.npz`)

### 4.2 Checkpoint Format (`.eqx`)

Both `PolynomialLinearModel.save` and `PolynomialNeuralNetwork.save` write:
1. Line 1: UTF-8 JSON object containing model hyperparameters (`alpha`, `decay_kernel`, `dtype`, `basis_sha256`, plus `hidden_layers` and `activation` for NN), terminated by `\n`.
2. Remaining bytes: `eqx.tree_serialise_leaves(f, self)`.

On `from_file(basis_file, model_file)`:
- Reconstructs `PolynomialDescriptor.from_file(basis_file, ...)`.
- If `basis_sha256` is present in the header, verifies it against `descriptor._plan.basis_fingerprint()` and raises `ValueError` on mismatch.
- Legacy checkpoints lacking `basis_sha256` continue to load unchanged.

---

## 5. Multi-Backend Inference Engine (`CompiledBasisPlan`)

`CompiledBasisPlan` (`jaxpip/descriptor/_plan.py`) compiles a validated `(raw_flat_u8, raw_orbit_len)` basis once at initialization and routes evaluation across compile-time-selected backends. Its private implementation is a strict dependency DAG: `_validation.py` and `_backends.py` are leaf helpers; `_ring.py`, `_pallas.py`, and `_star_chord_symbolic.py` build on them; `_star_chord.py` owns contraction compilation and evaluation; `_plan.py` orchestrates these stages and owns analytical forces/Hessians. `_plan.py` retains private-symbol re-exports for backward compatibility, while production consumers import the canonical helper modules directly.

### 5.1 Algebraic Compilation Pipeline

1. **Orbit deduplication**: Bucketed `(orbit_len, sum_hash)` + exact sorted-row comparison removes duplicate orbits and tracks `final_perm` / `raw_to_uniq_j`.
2. **Invariant-ring reduction**: For homogeneous bases with `max_deg >= 2`, builds exact integer product-relation matrices $M$ using single-representative hashing + `np.bincount`, solves column-prioritized sparse Gaussian elimination (preferring longest orbits as solved targets) in pure NumPy, and accepts a degree step only if it saves at least `min_saved_monos` (default `256`) monomials and passes strict integer & weight-magnitude conditioning checks (`<= 32.0` for FP32, `<= 1e4` for FP64). Each degree is guarded before dense allocation: singleton-only degrees are skipped without product enumeration, target counts are capped at 8,192, each dense FP64 temporary is capped at 512 MiB, and the estimated $2n^3/3$ solve work is capped at 32 billion FLOPs. After the solve, mostly dense weight matrices (more than half nonzero) must pass the exact dense-GEMM FLOPs check against saved monomial factor work; sparse matrices use nonzero arithmetic to preserve measured sparse-BLAS wins that a FLOPs-only model would incorrectly reject. Rejected degrees remain in the irreducible-orbit backend with no output reordering or approximation. Star-Chord compilation is also skipped when the entire irreducible remainder consists of singleton orbits or when average irreducible orbit size is below 32, since neither provides enough permutation compression to amortize contraction setup. Before allocating the dense `(n_feat, n_out)` readout, the compiler rejects plans whose readout element count exceeds 8 times the saved monomial-factor work (`saved_monos * max_irr_deg`); this guards both eager and lazy compilation against thousands of tiny orbits with huge sparse-in-practice readouts.
3. **Top-degree & contraction readout folding**: For linear energy ($H_1 = 1$) and PIP-NN first-layer projection ($H_1 \ll n_{\text{sol,top}}$ or $H_1 < n_{\text{sc}}$), folds top-degree ring weights ($W_{p,\text{top}}$, $W_{i,\text{top}}$) or contraction readout matrices ($W_{\text{sc}}$) directly into readout weights outside the batch loop so high-dimensional intermediate polynomial vectors are never materialized at runtime.

### 5.2 Irreducible-Orbit Backends

Remaining higher-degree irreducible orbits ($M_{\text{irr}}$ monomials across $N_{\text{irr}}$ orbits) are dispatched as follows:

| Backend | Selection Condition | Mechanism & Characteristics |
| :--- | :--- | :--- |
| **`star_chord`** / **`star_chord+<rem>`** | $M_{\text{irr}} \ge 20{,}000$, average irreducible orbit size $\ge 32$, readout work $n_{\text{feat}} n_{\text{out}} \le 8 M_{\text{saved}} d_{\text{max}}$, and Star-Chord compiles $\ge 20{,}000$ monomials (also lazily compiled for `pure_lax` when $M_{\text{irr}} \ge 1{,}024$) | Infers atom equivalence blocks and rewrites eligible irreducible orbits into $O(N^2)$–$O(N^3)$ 2D BLAS contractions via 1-hub arbitrary-arity stars ($S$), directed non-backtracking cavity bridges & two-hop arms ($E_{u \to v}$), two-path chord cores ($T$), and incremental injective ring-product closure (`_star_chord.py`). Every candidate orbit must pass a mandatory 2-point FP64 identity check (`rtol <= 1e-13`) plus a dtype-aware cancellation guard; rejected orbits fall back seamlessly via `stitch_perm`. |
| **GPU adaptive `star_chord`** | GPU + Pallas-Triton supported (`sm_80+`) + pure `star_chord` + $M_{\text{irr}} > 4{,}096$ | Uses single-launch `PallasOrbitEvaluator` for small batches ($B < 64$) and $O(N^3)$ Star-Chord for $B \ge 64$. Pre-Ampere GPUs (`sm_70` / `sm_75`) use pure Star-Chord. |
| **`pallas`** | GPU + Pallas-Triton supported (`sm_80+`) + $M_{\text{irr}} > 4{,}096$ | `pl.pallas_call(..., backend="triton")` fused orbit forward (`grid[0] = N_tiles`, `grid[1] = grid_b`) + `b1_kernel` for $B=1$; backward uses 3D multi-split privatized atomics (FP64 / large $D$) or chunked zero-atomic cuBLAS SGEMM (FP32, $B \ge 32$, $M_{\text{irr}} > 32{,}768$, $D \le 96$). Capability is queried at plan construction from device 0, consistently with platform detection; missing or malformed metadata fails closed to `cpu_scan` / `xla`. |
| **`cpu_scan`** | CPU (or non-Triton) with $M_{\text{irr}} > 8{,}192$ or $M_{\text{irr}} \cdot N_{\text{irr}} > 200{,}000$ | $B = 1$: flat gather-product + sorted `segment_sum` up to $M_{\text{irr}} \le 4{,}194{,}304$; backward reuses saved $B = 1$ monomials via `exp_chunks` (single BLAS GEMV for $M_{\text{irr}} \cdot D \le 6 \times 10^6$, L2-chunked GEMV above that, with exact $y = 0$ sparse fallback) for $16{,}384 < M_{\text{irr}} \le 4{,}194{,}304$ and flat prefix-suffix derivatives for smaller sets. $B > 1$: memory-bounded `(CHUNK_M, B)` batch-last SIMD `lax.scan`; backward switches from dense BLAS GEMM to sparse prefix-suffix `segment_sum` when $D > 36 K$. Compact low-symmetry sets ($M_{\text{irr}} \le 2 N_{\text{irr}}$, $D \le 32$) use a zero-copy singleton / saved-monomial BLAS log-exp path. |
| **`xla`** | Remaining small/medium irreducible sets | Zero-`exp` 1-based factor gather-product forward + Euler homogeneous-operator `@jax.custom_jvp` BLAS backward (zero `scatter_add`, native `jvp`/`vjp`/`hessian`/ONNX support). |
| **`pure_lax`** (lazy) | Constructed on first demand for `hessian`, `jacfwd` (including nested `BatchTracer(JVPTracer)`), or ONNX/symbolic export | Never allocated during `__init__`; created inside `jax.ensure_compile_time_eval()`. Uses lazy Star-Chord if beneficial; remainder uses scan-free flat sorted `segment_sum` for $M \le 32{,}768$, and chunked `lax.scan` (`acc.at[..., seg].add`) with forward-order export VJP for $M > 32{,}768$. |

### 5.3 Single-Wave (`1-wave`) Routing

- **GPU eager & lazy Hessian 1-wave**: For GPU bases with $M \le 400{,}000$, `CompiledBasisPlan` stores compact row-major `(M, D) uint8` (`_gpu_1wave_E_u8`, plus a pre-cast FP64 copy when $M \le 20{,}000$ and `dtype == float64`). Small-wavefront `E+F`, small low-compression descriptor calls, bare descriptors whose dense ring work exceeds flat evaluation, fragmented short-orbit low-compression bases (average irreducible orbit size $< 32$, bounded by $B \le 512$ and $B \cdot M \le 90{,}000{,}000$), and eligible $B = 1$ analytical Hessians (`_should_use_gpu_1wave_hessian`, lazily materializing buffers for $400{,}000 < M \le 2{,}000{,}000$ within a 512 MB tangent cap and routing small FP64 Star-Chord bases $\le 50\text{M}$ FLOPs) route to single-pass $u$-space evaluation (`exp(E @ u)`).
- **CPU lazy 1-wave**: On CPU, separate lazy buffers (`_cpu_1wave_*`, built inside `jax.ensure_compile_time_eval()`, pre-casting FP64 only when $M \cdot D \le 1{,}000{,}000$) serve (1) zero-compression low-symmetry `cpu_scan` bases ($8{,}192 < M \le 200{,}000$, $D \le 32$, $M \le 2 P$) directly in $u$-space without `exp`/`log` round-trips, and (2) $B = 1$ analytical Hessians (`_should_use_cpu_1wave_hessian`) whose irreducible remainder would otherwise execute pure-LAX `lax.scan` ($M_{\text{rem}} > 32{,}768$, $M \le 2{,}000{,}000$, tangent $\le 512\text{ MB}$). Both GPU and CPU NN 1-wave paths fold `FeatureScaler` into the first linear layer and skip the identity `segment_sum` when $M = P$.

### 5.4 Analytical Distance-Space Forces & Hessian

Let $S_{\text{inc}} \in \{-1, 0, +1\}^{N \times D}$ be the directed atom-bond incidence matrix ($(S_{\text{inc}})_{i, d} = +1$, $(S_{\text{inc}})_{j, d} = -1$).
- **Forces**: Evaluate `V, g_y = jax.value_and_grad(V_from_y)(y)` in $\mathbb{R}^D$, then $\nabla_x V = S_{\text{inc}} \big((g_y \cdot y'(r)/r) \odot \Delta x\big)$, $F = -\nabla_x V$. Because each column of $S_{\text{inc}}$ sums to zero, $\sum_a F_a = 0$ holds algebraically to machine precision.
- **Joint `(E, F, H)` Hessian**: When $0 < D \le 3 N$, computes `(H_y, (V, g_y))` in one `jax.jacfwd(value_and_grad, has_aux=True)` pass over $\mathbb{R}^D$ and maps to Cartesian Hessian via closed-form Jacobian + pair geometric curvature. When $D > 3 N$, falls back cleanly to Cartesian AD over the pure-LAX energy function.

---

## 6. Numerical, AD, Export & C-API Invariants

### 6.1 Matmul Precision & TF32 Guard

Every JAX matrix multiplication, dot product, and einsum across invariant-ring steps, readout folding, XLA scatter-free JVP, Star-Chord contractions, GPU 1-wave kernels, Pallas/CPU scan backwards, distance-space force/Hessian projections, `kernel_morse`/`kernel_reciprocal`, and all `PolynomialNeuralNetwork` linear layers **must** pin `jax.lax.Precision.HIGHEST` (via `_mm_hi` or explicit `precision=jax.lax.Precision.HIGHEST`). On NVIDIA Tensor Core GPUs (Ampere/Ada/Hopper), FP32 inference must achieve IEEE-FP32 accuracy (`~1e-7`–`1e-5`), never silently degrading to 10-bit TF32 (`~1e-3`–`1e-2`).

### 6.2 Tracer-Leak Freedom

Every lazy cache creating JAX arrays (`eval_irred_pure_fn`, `PolynomialDescriptor.basis_matrix`, `PolynomialDescriptor.poly_seg_ids`) must construct arrays inside `with jax.ensure_compile_time_eval():` so first-touch access inside `jax.jit` / `jax.vmap` / `jax.jacfwd` never leaks a `DynamicJaxprTracer` across calls (verified under `jax.checking_leaks()`).

### 6.3 Strict FP64 ONNX Export & C/C++/Fortran ABI

- Production ONNX export uses `jax2onnx.to_onnx(..., enable_double_precision=True)` and must produce a **strictly `TensorProto.DOUBLE` graph** (no `TensorProto.FLOAT` inputs, outputs, initializers, constants, or `Cast` nodes) matching JAX FP64 to `rtol = 1e-12, atol = 1e-12`.
- Must support both single-configuration `(N, 3)` and dynamic-batch `("B", N, 3)` export for `PolynomialDescriptor`, `PolynomialLinearModel` (`E` and `E+F`), and `PolynomialNeuralNetwork` (`E` and `E+F`, both `tanh` and `ISRU`) across all backends (`xla`, `star_chord`, `pure_lax` flat and chunked scan).
- `c_api/jaxpip.h` exposes `extern "C"` symbols implemented identically by `c_api/jaxpip_ort.cpp` (ONNX Runtime) and `c_api/jaxpip_ov.cpp` (OpenVINO), with complete Fortran bindings in `c_api/jaxpip_mod.f90` (process-global state; **not thread-safe**, must be called from a single thread or externally serialized):
  - Status-returning API (returns `0` / `JAXPIP_OK` on success, non-zero error code `1..5` on failure; validates output tensor types and element counts before writing outputs; rolls back partial allocations on error; rejects re-initialization with a different path via `JAXPIP_ERR_ALREADY_INITIALIZED`):
    - `int init_jaxpip_model_status(const char* model_path);`
    - `int eval_jaxpip_model_status(const double* coords, const int* num_atoms, double* energy, double* forces);`
    - `int jaxpip_is_initialized(void);`
    - `int jaxpip_last_error_code(void);`
    - `const char* jaxpip_last_error_message(void);`
  - Backward-compatible legacy void wrappers:
    - `void init_jaxpip_model(const char* model_path);`
    - `void eval_jaxpip_model(const double* coords, const int* num_atoms, double* energy, double* forces);`
    - `void finalize_jaxpip_model(void);`
- The C API expects a single-configuration double-precision `(N, 3) -> (scalar E, (N, 3) F)` ONNX model.
