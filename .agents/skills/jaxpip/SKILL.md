---
name: jaxpip
description: >-
  Build, train, evaluate, and deploy molecular potential energy surface (PES)
  models with JaxPIP (Permutation Invariant Polynomials, Non-Redundant PIPs,
  Fundamental Invariants, and Global SC-PIPs in JAX). Use when generating or
  loading PIP / NR-PIP / SC-PIP / FI basis sets (.json, .json.gz, .npz,
  scpip_reps_v1, or flat arrays), building or training PolynomialLinearModel or
  PolynomialNeuralNetwork models, computing batched energies, analytical forces,
  or Hessians (including DMC/MD workloads), attaching ASE JaxPIPCalculator, or
  exporting strict FP64 ONNX models for the C/C++/Fortran (ONNX Runtime /
  OpenVINO) API.
---

# JaxPIP User Skill

Use this guide whenever working with `jaxpip` to construct descriptors, fit or evaluate PES models, run ASE simulations, or export strict double-precision ONNX models for production deployment.

---

## 1. Mandatory Startup Rules

Follow these rules in every JaxPIP script before doing anything else:

1. **Enable FP64 first** (before importing or creating JAX arrays):
   ```python
   import jax
   jax.config.update("jax_enable_x64", True)
   ```
2. **Keep same-element atoms contiguous** in `xyz` with shape `(N_atoms, 3)` matching the basis atom ordering (e.g., `[H, H, O]` for `--mol 2_1`, `[H, H, H, H, C]` for `--mol 4_1`). JaxPIP never reorders atoms; internuclear distances follow `np.triu_indices(N_atoms, k=1)`.
3. **JIT model calls via `@eqx.filter_jit` or closures**, not by passing a bound method directly to `jax.jit`:
   ```python
   # Correct:
   eval_e = jax.jit(lambda x: model.get_energy(x))
   eval_ef_batch = jax.jit(jax.vmap(lambda x: model.get_energy_and_forces(x)))

   # Or with Equinox:
   @eqx.filter_jit
   def eval_ef(model, xyz):
       return model.get_energy_and_forces(xyz)
   ```
   *(Passing `jax.jit(model.get_energy)` fails because `model.descriptor` holds non-hashable JAX arrays.)*
4. **Import `jax2onnx` last**, only immediately before calling `jax2onnx.to_onnx(...)`. Importing it earlier can interfere with JAX tracing/execution.

---

## 2. Basis Generation, Inspection & Loading

### CLI Commands

```bash
# Generate an MSA PIP basis directly in pure Python (no external MSA binary)
jaxpip gen --mol 2_1 --degree 5 H2O_d5.json.gz --gz
jaxpip gen --mol 4_1 --degree 5 CH4_d5.npz --npz     # fast compressed flat (B, s)

# Convert a legacy MSA .BAS file to JaxPIP JSON
jaxpip bas2json MOL_4_1_5.BAS CH4_d5.json.gz --gz

# Generate a Global or Centered SC-PIP basis (built-in pure Python + NumPy, zero flat B with --reps)
jaxpip scpip plan "10 8" --d-max 5 --rule hub_sc
jaxpip scpip build "16 34" c16h34_d5_hub_reps.npz --d-max 5 --k-max 4 --rule hub_sc --reps
jaxpip scpip build-centered "1 30 18 30 27" hmx_d5_centered_reps.npz --d-max 5 --k-max 4

# Generate a Non-Redundant single-orbit PIP (NR-PIP) basis for compact NR-PIP-NN models
# (d_max omitted -> auto-completes invariant ring for N <= 5, |G| <= 24 or all-distinct atoms)
jaxpip nrpip plan "3 1"
jaxpip nrpip build "H H H S" h3s_nr.npz --json
jaxpip nrpip build "16 34" c16h34_d4_nr_reps.npz --d-max 4 --k-max 4 --prefer elementary --reps

# Convert between .BAS, .json, .json.gz, and flat compressed .npz
jaxpip convert CH4_d5.json.gz CH4_d5.npz

# Compress any .json, .json.gz, or flat .npz (PIP / SC-PIP / FI) into zero-mat scpip_reps_v1 .npz
jaxpip compress CH4_d5.json.gz CH4_d5_reps.npz

# Inspect any .json, .json.gz, flat .npz, or scpip_reps_v1 .npz basis
jaxpip show CH4_d5_reps.npz
```

### Python Descriptor Initialization

```python
import jax.numpy as jnp
from jaxpip.descriptor import PolynomialDescriptor

# From .json, .json.gz, flat .npz ('B'/'s'), or zero-mat scpip_reps_v1 .npz
desc = PolynomialDescriptor.from_file(
    "CH4_d5.npz",
    decay_kernel="morse",   # "morse" (exp(-r/alpha)) or "reciprocal" (alpha/r)
    alpha=1.0,              # runtime range parameter; never stored in basis files
    dtype=jnp.float64,
    remainder_policy="lazy",# for scpip_reps_v1: "lazy" | "drop_unsupported" | "error"
)

# From in-memory flat arrays (skips nested-list construction; fastest for flat bases)
# B: (M, D) integer matrix in [0, 255], D = N*(N-1)/2
# s: (M,) non-decreasing contiguous segment IDs covering 0 .. P-1
desc = PolynomialDescriptor.from_flat(B, s, decay_kernel="morse", alpha=1.0, dtype=jnp.float64)

# Zero-materialization from built-in jaxpip.basis.scpip / nrpip or CSR orbit reps (OrbitRepBasis / dict / arrays)
from jaxpip.basis.scpip import build_orbit_reps
from jaxpip.basis.nrpip import build_nrpip, build_nrpip_reps, molien_hilbert_series, plan_nrpip

reps = build_orbit_reps((16, 34), d_max=5, k_max=4, rule="hub_sc")
desc = PolynomialDescriptor.from_reps(reps, alpha=2.0, remainder_policy="lazy")
desc = PolynomialDescriptor.from_scpip((16, 34), d_max=5, k_max=4, rule="hub_sc", alpha=2.0)

# Non-Redundant single-orbit PIPs (primary + independent secondary invariants for NR-PIP-NN):
nr_plan = plan_nrpip("H H H S")  # auto-complete for N<=5, |G|<=24 -> N_p=10 (1 const + 9 NR), N_mu=27
desc_nr = PolynomialDescriptor.from_nrpip("H H H S", alpha=1.0)
desc_nr_big = PolynomialDescriptor.from_nrpip((16, 34), d_max=4, k_max=4, prefer="elementary", alpha=2.0)

# Or directly from the pure-Python MSA generator (no jax import needed for msa.generate)
from jaxpip.basis.msa import generate
basis = generate((4, 1), max_degree=5)
desc = PolynomialDescriptor(basis, alpha=1.0, decay_kernel="morse", dtype=jnp.float64)
```

Format & basis-family guidance:
- **Choosing a built-in generator** (all pure Python + NumPy, zero `jax` import required):
  - `jaxpip.basis.msa` (`jaxpip gen`): full orbit space up to `max_degree`; complete linear basis for small molecules ($N \le 8$).
  - `jaxpip.basis.scpip` (`jaxpip scpip` / `from_scpip`): topological local pruning (`rule="hub_sc" | "connected"` + `k_max` / `d_max_by_k`) for both linear and NN models up to hundreds of atoms.
  - `jaxpip.basis.nrpip` (`jaxpip nrpip` / `from_nrpip`): algebraic invariant-ring quotient pruning (`R_+ / R_+^2`) emitting pure **connected single-orbit** primary + independent secondary PIPs for compact **NR-PIP-NN** input layers (Lu & Li 2016). `d_max=None` auto-completes small groups ($N \le 5, \lvert G \rvert \le 24$, or all-distinct atoms); larger systems require explicit `d_max` (optionally paired with `k_max=4` for lossless Star-Chord `k4_e6` compilation, and `prefer="elementary"` [default square-free + `hub_sc` priority] or `"power_sum"`).
- Use flat `.npz` (or `from_flat`) for medium/large flat bases (> 50,000 monomials): initialization is up to 30x–50x faster than parsing nested JSON.
- Use `scpip_reps_v1` `.npz` (`from_reps`, `from_scpip`, `from_nrpip`, `jaxpip {scpip,nrpip} build --reps`, or `jaxpip compress` / `jaxpip.basis.compress_basis_to_reps`) for huge molecules (tens to hundreds of atoms, billions–trillions of monomials) or ultra-compact NR-PIP/SC-PIP/FI storage: Star-Chord (including native zero-cancellation 6-edge $K_4$ contraction `k4_e6`, closing all $k_{\max} = 4$ bases losslessly across arbitrary degree within the work cap) compiles directly from orbit representatives without allocating `(M, D)`. For $N > 64$, analytical forces also skip the dense `(N, D)` incidence matrix via sparse index accumulation.
- `.json` / `.json.gz` and flat `.npz` representing the same basis produce identical descriptors, predictions, and `basis_sha256` fingerprints. `scpip_reps_v1` `.npz` yields identical descriptors and predictions, while using a compact `reps_v1:` fingerprint (reload a `reps_v1` checkpoint with the same `*_reps.npz`).

---

## 3. Building, Fitting & Persisting Models

### 3.1 Linear PIP Model (`PolynomialLinearModel`)

For degree $d \le 4$ flat linear PIPs (including large Fragment / Subgroup linear PIPs such as Ethanol, NMA, Glycine, and Aspirin), `PolynomialLinearModel` automatically compiles and caches an exact pure-JAX Schur-block bilinear contraction (`_schur_linear.py`) on concrete coefficients — zero refit, zero API change, `Precision.HIGHEST` everywhere, with transparent fallback during coefficient differentiation (`eqx.filter_value_and_grad`) and ONNX export.

```python
import jax
import jax.numpy as jnp
from jaxpip.model import PolynomialLinearModel

model = PolynomialLinearModel(descriptor=desc)

# Linear least-squares energy fit: P @ coeffs ~= E
p_train = jax.jit(jax.vmap(desc))(xyz_train)            # (N_data, feature_dim)
coeffs, *_ = jnp.linalg.lstsq(p_train, e_train, rcond=None)
model = model.update_coeffs(coeffs)

# Save & reload (verifies basis_sha256 automatically)
model.save("linear_pes.eqx")
reloaded = PolynomialLinearModel.from_file("CH4_d5.npz", "linear_pes.eqx")
```

### 3.2 PIP Neural Network (`PolynomialNeuralNetwork`)

`PolynomialNeuralNetwork` automatically drops the constant orbit `p[0]` and rescales `p[1:]` to `[-1, 1]` via `FeatureScaler`.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxpip.model import PolynomialNeuralNetwork

nn = PolynomialNeuralNetwork(
    descriptor=desc,
    hidden_layers=[32, 32],
    key=jax.random.PRNGKey(0),
    activation="tanh",      # "tanh" or "isru"
)

# Fit feature/energy min-max scaler on training data BEFORE training
p_train = jax.jit(jax.vmap(desc))(xyz_train)
nn = nn.update_scaler(p_train, e_train)

# Training loss with energy + forces via Equinox filter_value_and_grad
@eqx.filter_jit
def loss_and_grad(model, xyz_b, e_ref, f_ref, w_f=1.0):
    def loss_fn(m):
        e_pred, f_pred = jax.vmap(m.get_energy_and_forces)(xyz_b)
        e_loss = jnp.mean((e_pred - e_ref) ** 2)
        f_loss = jnp.mean((f_pred - f_ref) ** 2)
        return e_loss + w_f * f_loss
    return eqx.filter_value_and_grad(loss_fn)(model)

nn.save("pipnn_pes.eqx")
reloaded_nn = PolynomialNeuralNetwork.from_file("CH4_d5.npz", "pipnn_pes.eqx")
```

Notes:
- `.eqx` checkpoints record `alpha`, `decay_kernel`, `dtype`, `basis_sha256` (plus NN `hidden_layers`/`activation`, and non-default `remainder_policy`/`max_rem_rows` for zero-materialization `scpip_reps_v1` models). Loading with a mismatched or reordered basis raises `ValueError`. Legacy checkpoints without `basis_sha256` still load unchanged.

---

## 4. Inference, Analytical Forces, Hessians & ASE

### Direct JAX Evaluation

```python
# Single configuration: xyz shape (N_atoms, 3)
e = jax.jit(lambda x: model.get_energy(x))(xyz)                    # scalar
e, f = jax.jit(lambda x: model.get_energy_and_forces(x))(xyz)      # scalar, (N_atoms, 3)
h = jax.jit(lambda x: model.get_hessian(x))(xyz)                   # (3*N_atoms, 3*N_atoms)

# Large batches (e.g., DMC with 4,096–30,000 walkers; no manual chunking required)
e_batch = jax.jit(jax.vmap(lambda x: model.get_energy(x)))(xyz_batch)
e_batch, f_batch = jax.jit(jax.vmap(lambda x: model.get_energy_and_forces(x)))(xyz_batch)
```

### ASE Integration (`JaxPIPCalculator`)

ASE passes positions in **Ångström** and expects energies in **eV**, forces in **eV/Å**, and Hessians in **eV/Å²**. If your model was trained in other units (e.g., Bohr and Hartree), pass the conversion factors:

```python
from ase import Atoms
from jaxpip.interface import JaxPIPCalculator

# Example: model trained in Bohr & Hartree -> convert to ASE Å & eV
calc = JaxPIPCalculator(
    model=model,
    to_angstrom=0.529177210903,   # 1 model length unit in Å (1.0 if already Å)
    to_eV=27.211386245988,        # 1 model energy unit in eV (1.0 if already eV)
)

atoms = Atoms("H2O", positions=xyz_angstrom)
atoms.calc = calc
energy = atoms.get_potential_energy()     # eV
forces = atoms.get_forces()               # (N, 3) eV/Å
hessian = calc.get_hessian(atoms)         # (3N, 3N) eV/Å² (joint E+F+H pass)
```

---

## 5. Strict FP64 ONNX Export & C/C++/Fortran Deployment

Production ONNX models for JaxPIP **must be exported in strict FP64** (`enable_double_precision=True`). Both single-configuration and dynamic-batch exports are supported for `get_energy` and `get_energy_and_forces` across all backends.

### Exporting & Verifying Strict FP64 ONNX

```python
import jax
jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxpip.model import PolynomialNeuralNetwork

model = PolynomialNeuralNetwork.from_file("basis.npz", "pipnn_pes.eqx")
n_atoms = model.descriptor.basis_info.num_atoms

@eqx.filter_jit
def export_single_ef(xyz):
    return model.get_energy_and_forces(xyz)

@eqx.filter_jit
def export_batch_ef(xyz):
    return jax.vmap(model.get_energy_and_forces)(xyz)

# Compute JAX FP64 reference BEFORE importing jax2onnx
xyz_test = np.random.default_rng(0).uniform(0.8, 2.2, (n_atoms, 3)).astype(np.float64)
e_ref, f_ref = model.get_energy_and_forces(jnp.asarray(xyz_test))

import jax2onnx  # MUST be imported after model setup / JAX reference calls
import onnx
import onnxruntime as ort

# Single-configuration model (required by c_api/jaxpip.h)
proto = jax2onnx.to_onnx(
    fn=export_single_ef,
    inputs=[(n_atoms, 3)],
    enable_double_precision=True,
)
onnx.save(proto, "model_ef_fp64.onnx")

# Dynamic-batch model (for batched ORT/OpenVINO inference)
proto_batch = jax2onnx.to_onnx(
    fn=export_batch_ef,
    inputs=[("B", n_atoms, 3)],
    enable_double_precision=True,
)
onnx.save(proto_batch, "model_batch_ef_fp64.onnx")

# Verify strict FP64 parity in ONNX Runtime
sess = ort.InferenceSession("model_ef_fp64.onnx")
in_name = sess.get_inputs()[0].name
e_ort, f_ort = sess.run(None, {in_name: xyz_test})
assert e_ort.dtype == np.float64 and f_ort.dtype == np.float64
np.testing.assert_allclose(e_ort, np.asarray(e_ref), rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(f_ort, np.asarray(f_ref), rtol=1e-12, atol=1e-12)
```

Optional graph simplification:

```bash
onnxsim model_ef_fp64.onnx model_ef_fp64.sim.onnx --enable-onnxruntime-optimization
```

### C/C++/Fortran Integration (`c_api/`)

- Export a **single-configuration** double-precision `(N, 3) -> (scalar E, (N, 3) F)` ONNX model (do not pass energy-only or batched models to the C API).
- Include `c_api/jaxpip.h` (C/C++) or `c_api/jaxpip_mod.f90` (Fortran; null-terminate the path with `c_null_char`) and link **one** backend:
  - ONNX Runtime: `c++ -O3 -std=c++17 -I<ort-inc> main.cpp c_api/jaxpip_ort.cpp -L<ort-lib> -lonnxruntime`
  - OpenVINO: `c++ -O3 -std=c++17 -I<ov-inc> main.cpp c_api/jaxpip_ov.cpp -L<ov-lib> -lopenvino`
- Lifecycle (single-threaded / externally serialized): prefer `init_jaxpip_model_status(path) == JAXPIP_OK` once, `eval_jaxpip_model_status(coords, &n_atoms, &energy, forces) == JAXPIP_OK` per step (row-major `double[3 * n_atoms]`), and `finalize_jaxpip_model()` at shutdown. Legacy void wrappers (`init_jaxpip_model`, `eval_jaxpip_model`) remain supported and expose status via `jaxpip_is_initialized()`, `jaxpip_last_error_code()`, and `jaxpip_last_error_message()`.

---

## 6. Troubleshooting Quick Reference

| Symptom | Cause | Fix |
| :---: | :---: | :---: |
| `UserWarning: JAX x64 is not enabled` | `PolynomialDescriptor(..., dtype=jnp.float64)` created before enabling x64 | Put `jax.config.update("jax_enable_x64", True)` at the top of the script. |
| `TypeError: unhashable type: 'jaxlib...'` on `jax.jit(model.get_energy)` | Bound method captures `model` containing non-hashable JAX arrays on `_plan` | Use `jax.jit(lambda x: model.get_energy(x))` or `@eqx.filter_jit`. |
| `ValueError: Checkpoint basis mismatch` | Loaded basis file differs in content, orbit order, or `remainder_policy` (or mixes flat vs `scpip_reps_v1`) from the checkpoint's `basis_sha256` | Pass the exact basis file (matching `.json`/`.json.gz`/flat `.npz`, or matching `*_reps.npz`) used to save the model. |
| `RuntimeError: ... zero-materialization ...` on `desc.basis_matrix` / `desc.poly_seg_ids` | Accessed dense flat arrays on a descriptor created via `from_reps` / `from_scpip` / `from_nrpip` / `scpip_reps_v1` | Evaluate `desc(xyz)` or inspect `desc.basis_info` / `desc.kept_poly_indices` directly; never materialize flat `(B, s)` for zero-mat bases. |
| `ValueError: d_max is required for stoichiometry ...` in `nrpip` | Omitted `d_max` / `--d-max` on a system with $N > 5$ or $\lvert G \rvert > 24$ | Pass an explicit degree cap (e.g., `d_max=4`, optionally with `k_max=4` for large molecules). |
| `NotImplementedError: MLIR translation rule for primitive 'jax.numpy.exp'` | `jax2onnx` was imported before running regular JAX or a jitted wrapper was reused after `to_onnx` | Import `jax2onnx` only after regular JAX execution, and wrap exports in dedicated `@eqx.filter_jit` functions. |
| ONNX Runtime error expecting `float` instead of `double` | Omitted `enable_double_precision=True` in `jax2onnx.to_onnx` | Always pass `enable_double_precision=True` for FP64 models and `c_api`. |
| GPU memory pressure during mixed workloads / benchmarks | JAX preallocates ~75% GPU VRAM by default | Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` in the environment. |
