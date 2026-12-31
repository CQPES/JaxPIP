# JaxPIP

[![DOI](https://img.shields.io/badge/DOI-10.1021/acs.jctc.6c01659-B31B1B)](https://doi.org/10.1021/acs.jctc.6c01659)
[![PyPI version](https://img.shields.io/pypi/v/jaxpip)](https://pypi.org/project/jaxpip)
[![GitHub license](https://img.shields.io/github/license/CQPES/JaxPIP)](https://github.com/CQPES/JaxPIP/blob/main/LICENSE)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/CQPES/JaxPIP)
[![zread](https://img.shields.io/badge/Ask_Zread-_.svg?style=flat&color=00b0aa&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/CQPES/JaxPIP)

Permutation Invariant Polynomials (PIPs) in JAX

Author: mizu-bai

If JaxPIP helps your work, please cite correctly.

> Li, J.; Song, K.; Guo, H.; Li, J. Efficient Tensorized Evaluation of Permutation Invariant Polynomials for Representing Potential Energy Surfaces. _J. Chem. Theory Comput_. **2026**, _22_ (19), 9940–9953. https://doi.org/10.1021/acs.jctc.6c01659.

## Usage

### Available Basis Sets

Refer to the [`JaxPIP-Basis-Library`](https://github.com/CQPES/JaxPIP-Basis-Library) for ready-to-use basis sets (including converted MSA PIPs and collected FIs).

### Command Line Interface (CLI)

Convert an MSA `.BAS` file to JaxPIP JSON format:

```bash
$ jaxpip bas2json /path/to/MSA.BAS [/path/to/jaxpip.json | /path/to/jaxpip.json.gz] [--gz]
```

Convert between `.BAS`, `.json`, `.json.gz`, and `.npz` formats:

```bash
$ jaxpip convert /path/to/input.json.gz /path/to/output.npz
$ jaxpip convert /path/to/MSA.BAS /path/to/output.npz
```

Generate an MSA PIP basis directly (no `.BAS` / MSA binary required):

```bash
$ jaxpip gen --mol 2_1 --degree 5 [/path/to/basis.json] [--gz]
$ jaxpip gen --mol 4_1 --degree 3 --npz [/path/to/basis.npz]
```

`--mol` gives the atom counts per element (e.g. `2_1` for H2O, `4_1` for CH4).
With `--npz` (or an output path ending in `.npz`), the basis is written as a
compressed flat `.npz` holding `B` (uint8 exponent matrix) and `s` (int32
segment ids); otherwise the default `.json` / `.json.gz` behavior is unchanged.

Generate a Global or Centered Spoke-Chord PIP (SC-PIP) basis directly (pure
Python + NumPy, no flat `(B, s)` allocation needed with `--reps`):

```bash
$ jaxpip scpip plan "10 8" --d-max 5 --rule hub_sc
$ jaxpip scpip build "16 34" c16h34_d5_hub_reps.npz --d-max 5 --k-max 4 --rule hub_sc --reps
$ jaxpip scpip build "2 1 1" fh2o_d4.npz --d-max 4 --rule connected --json
$ jaxpip scpip plan-centered "1 30 18 30 27" --d-max 5 --k-max 4
$ jaxpip scpip build-centered "1 30 18 30 27" hmx_d5_centered_reps.npz --d-max 5 --k-max 4
```

Generate a Non-Redundant single-orbit PIP (NR-PIP) basis directly (primary and
independent secondary single-orbit invariants for compact NR-PIP-NN inputs,
supporting zero-materialization `--reps`):

```bash
$ jaxpip nrpip plan "3 1"
$ jaxpip nrpip build "3 1" h3s_nr.npz --json
$ jaxpip nrpip build "16 34" c16h34_d4_nr_reps.npz --d-max 4 --k-max 4 --reps
```

Compress an existing `.json`, `.json.gz`, or flat `.npz` basis (PIP, SC-PIP, or
multi-orbit FI) into a compact zero-materialization `scpip_reps_v1` `.npz`
archive:

```bash
$ jaxpip compress /path/to/basis.json.gz /path/to/basis_reps.npz [--mol 10_8]
```

Show basis information (`.json`, `.json.gz`, flat `.npz`, or `scpip_reps_v1` `.npz`):

```bash
$ jaxpip show [/path/to/jaxpip.json | /path/to/jaxpip.json.gz | /path/to/basis.npz]
```

### Python API

```python
import jax

# Remember to enable fp64
jax.config.update("jax_enable_x64", True)

import numpy as np

from jax import numpy as jnp

from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.model import PolynomialLinearModel, PolynomialNeuralNetwork


# Initialize descriptor
descriptor = PolynomialDescriptor.from_file(
    "basis.json.gz",
    alpha=1.0,
    dtype=jnp.float64,
)
```

`PolynomialDescriptor.from_file` also accepts a flat `.npz` basis (keys `B` /
`s`, or `basis_matrix` / `poly_seg_ids`), loaded directly without expanding the
nested basis list:

```python
descriptor = PolynomialDescriptor.from_file(
    "basis.npz",
    alpha=1.0,
    dtype=jnp.float64,
)
```

A flat `(B, s)` basis already in memory can be consumed with
`PolynomialDescriptor.from_flat`, skipping the nested-list flattening entirely:

```python
# B: (M, D) integer exponent matrix, values in [0, 255], D = N * (N - 1) / 2
# s: (M,) non-decreasing segment ids covering 0 .. P - 1 contiguously
descriptor = PolynomialDescriptor.from_flat(B, s, alpha=1.0, dtype=jnp.float64)
```

For large molecules (tens to hundreds of atoms, where a flat `(B, s)` matrix
would exceed RAM/disk), JaxPIP also supports zero-materialization CSR orbit
representatives (`scpip_reps_v1` `.npz`). Native zero-cancellation 6-edge
$K_4$ clique contraction (`k4_e6`) closes all `k_max = 4` SC-PIP bases
losslessly (`n_rem = 0`) across arbitrary degree (within the $K_4$ work cap);
`remainder_policy` governs any remaining uncovered orbits (e.g., $k \ge 5$
cliques):

```python
from jaxpip.basis import compress_basis_to_reps

# Compress an existing PIP / SC-PIP / FI basis into scpip_reps_v1 .npz (lossless)
compress_basis_to_reps("basis.json.gz", "basis_reps.npz")

# Load directly via from_file (auto-detects scpip_reps_v1)
# remainder_policy: "lazy" (default), "drop_unsupported", or "error"
descriptor = PolynomialDescriptor.from_file(
    "basis_reps.npz",
    alpha=1.0,
    dtype=jnp.float64,
    remainder_policy="lazy",
)

# Or compile a Global SC-PIP / Non-Redundant PIP directly on the fly
descriptor = PolynomialDescriptor.from_scpip(
    (16, 34), d_max=5, k_max=4, rule="hub_sc", alpha=2.0, dtype=jnp.float64
)
descriptor_nr = PolynomialDescriptor.from_nrpip(
    "H H H S", alpha=1.0, dtype=jnp.float64  # auto-completes 1 const + 9 NR-PIPs for A3B
)
```

Pure-Python/NumPy basis planning and export (no `jax` import required) are also
available directly under `jaxpip.basis.scpip` and `jaxpip.basis.nrpip`:

```python
from jaxpip.basis.nrpip import (
    build_nrpip,
    build_nrpip_reps,
    molien_hilbert_series,
    plan_nrpip,
    save_basis_json,
    save_reps_npz,
)

plan = plan_nrpip("H H H S")  # N_p=10 (1 const + 9 NR), N_mu=27, is_ring_complete=True
basis = build_nrpip("H H H S")
save_basis_json("h3s_nr.json.gz", basis)

# Large-molecule zero-materialization NR-PIP representatives (prefer="elementary" | "power_sum")
reps = build_nrpip_reps((16, 34), d_max=4, k_max=4, prefer="elementary")
save_reps_npz("c16h34_d4_nr_reps.npz", reps)
```

```python
# Example 1. Build a linear model
coeffs = jnp.array(np.loadtxt("coeff.dat"))  # linear fitting coefficients
model = PolynomialLinearModel(
    descriptor=descriptor,
    coeffs=coeffs,
)

# Example 2: Build a Neural Network (PIP-NN)
# key = jax.random.PRNGKey(114514)
# model = PolynomialNeuralNetwork(
#     descriptor,
#     hidden_layers=[16, 32],
#     key=key,
#     activation="tanh",
# )
# ...

# Calculate energy and forces
xyz = ...  # (N_atoms, 3)

# energy shape: () scalar
energy = model.get_energy(xyz)

# energy shape: () scalar
# forces shape: (N_atoms, 3)
energy, forces = model.get_energy_and_forces(xyz)

# Batch evaluation
batch_xyz = ...  # shape: (N_batch, N_atoms, 3)

# batch_energy shape: (N_batch,)
batch_energy = jax.vmap(model.get_energy)(batch_xyz)

# batch_energy shape: (N_batch,)
# batch_forces shape: (N_batch, N_atoms, 3)
batch_energy, batch_forces = jax.vmap(model.get_energy_and_forces)(batch_xyz)
```

### Model Serialization

Both linear and neural-network models can be saved after fitting. `save()`
returns the absolute checkpoint path. A model checkpoint stores its
hyperparameters in the first line, followed by the serialized Equinox leaves.
The basis set is referenced by the loading path and is not embedded in the model
file, so keep the basis JSON and model checkpoint together.

```python
# Linear model
model.save("model.eqx")

model = PolynomialLinearModel.from_file(
    basis_file="basis.json.gz",
    model_file="model.eqx",
)

# Neural network
network.save("network.eqx")

network = PolynomialNeuralNetwork.from_file(
    basis_file="basis.json.gz",
    model_file="network.eqx",
)
```

Checkpoint loading reconstructs the descriptor from the saved `alpha`,
`decay_kernel`, and `dtype` values (plus non-default `remainder_policy` /
`max_rem_rows` for zero-materialization `scpip_reps_v1` models), then restores
the fitted parameters. New checkpoints also record a `basis_sha256` fingerprint
of the basis; loading verifies it against the supplied basis file and raises
`ValueError` on a mismatch. Older checkpoints without the field still load
unchanged. Note that `.json`/`.json.gz` and flat `.npz` share the same
`basis_sha256`, while `scpip_reps_v1` `.npz` uses a compact representative-level
fingerprint (`reps_v1:...`) without materializing `B`.

### ASE Interface

`JaxPIPCalculator` provides energy, forces, and Hessian calculations for ASE
`Atoms` objects.

```python
from ase import Atoms

from jaxpip.interface import JaxPIPCalculator


atoms = Atoms(...)
atoms.calc = JaxPIPCalculator(model)

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
hessian = atoms.calc.get_hessian()
```

By default, the model is assumed to use Angstrom and eV. For another unit
system, set `to_angstrom` to the model length unit in Angstrom and `to_eV` to
the model energy unit in eV.

### Export to ONNX

JaxPIP models can be exported to ONNX for use in C++, Fortran, or other production environments.

```python
import jax

jax.config.update("jax_enable_x64", True)

from jax import numpy as jnp

from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.model import PolynomialLinearModel, PolynomialNeuralNetwork


model = ...


# define whatever you want to export
@eqx.filter_jit
def export_fn_energy(xyz):
    return model.get_energy(xyz)


@eqx.filter_jit
def export_fn_energy_and_forces(xyz):
    return model.get_energy_and_forces(xyz)


@eqx.filter_jit
def export_fn_batch_energy(xyz):
    return jax.vmap(model.get_energy)(xyz)


@eqx.filter_jit
def export_fn_batch_energy_and_forces(xyz):
    return jax.vmap(model.get_energy_and_forces)(xyz)


import jax2onnx  # NOTE: must import jax2onnx here or jax ops will be mocked
import onnx


# single
onnx_model = jax2onnx.to_onnx(
    fn=export_fn_energy,  # or export_fn_energy_and_forces
    inputs=[
        (N_atoms, 3),
    ],
    enable_double_precision=True,
)

onnx.save(onnx_model, "model.onnx")

# batch
onnx_model_batch = jax2onnx.to_onnx(
    fn=export_fn_batch_energy,  # or export_fn_batch_energy_and_forces
    inputs=[
        ("B", N_atoms, 3),  # "B" for dynamic batch
    ],
    enable_double_precision=True,
)

onnx.save(onnx_model_batch, "model_batch.onnx")
```

After exporting, it is highly recommended to use [ONNX Simplifier](https://github.com/onnxsim/onnxsim) to optimize the computational graph:

```bash
$ onnxsim model.onnx model.sim.onnx --enable-onnxruntime-optimization
```

Also, the onnx model can be visualized in [Netron](https://netron.app).

### C/C++/Fortran API

The C API has two interchangeable backend implementations:

| Backend | Source | Runtime dependency |
| :---: | :---: | :---: |
| ONNX Runtime | [`c_api/jaxpip_ort.cpp`](c_api/jaxpip_ort.cpp) | ONNX Runtime |
| OpenVINO | [`c_api/jaxpip_ov.cpp`](c_api/jaxpip_ov.cpp) | OpenVINO |

Both sources expose the same symbols and use [`c_api/jaxpip.h`](c_api/jaxpip.h)
as the C/C++ header. Link exactly one backend implementation into the final
executable.

For C/C++, include `c_api/jaxpip.h`, then call the runtime in this order:

```c
#include "c_api/jaxpip.h"
#include <stdio.h>

int main(void) {
    int n_atoms = 3;
    double xyz[9] = {/* x1, y1, z1, x2, y2, z2, x3, y3, z3 */};
    double energy;
    double forces[9];

    if (init_jaxpip_model_status("model.onnx") != JAXPIP_OK) {
        fprintf(stderr, "init failed: %s\n", jaxpip_last_error_message());
        return 1;
    }

    if (eval_jaxpip_model_status(xyz, &n_atoms, &energy, forces) != JAXPIP_OK) {
        fprintf(stderr, "eval failed: %s\n", jaxpip_last_error_message());
        finalize_jaxpip_model();
        return 1;
    }

    finalize_jaxpip_model();
    return 0;
}
```

- Call `init_jaxpip_model_status` (or legacy `init_jaxpip_model`) once before the
  MD loop. Re-initializing with a different path without calling
  `finalize_jaxpip_model()` returns `JAXPIP_ERR_ALREADY_INITIALIZED`.
- Call `eval_jaxpip_model_status` (or legacy `eval_jaxpip_model`) repeatedly
  inside the MD loop. Legacy void callers can inspect `jaxpip_is_initialized()`,
  `jaxpip_last_error_code()`, and `jaxpip_last_error_message()`.
- Call `finalize_jaxpip_model` at the end to release backend resources.
- The process-global C API state is **not thread-safe**; invoke from a single
  thread or serialize calls externally.
- Coordinates and forces are flattened, row-major `double` arrays of length
  `3 * n_atoms`.
- Coordinates are in Angstroms.
- The ONNX model must have one input of shape `(N_atoms, 3)`.
- The ONNX model must have two outputs: scalar energy followed by forces of
  shape `(N_atoms, 3)`.
- Export `export_fn_energy_and_forces`; do not use an energy-only or batched
  model with this API.
- Double precision is required.
- Standard JaxPIP models produce energy in eV and forces in eV/Angstrom.

Example compiler invocations, with include and library paths adjusted for the
local runtime installation:

```bash
# ONNX Runtime
c++ -O3 -std=c++17 -I<onnxruntime-include> program.cpp c_api/jaxpip_ort.cpp \
    -L<onnxruntime-lib> -lonnxruntime

# OpenVINO
c++ -O3 -std=c++17 -I<openvino-include> program.cpp c_api/jaxpip_ov.cpp \
    -L<openvino-lib> -lopenvino
```

Fortran code can use the interface module in
[`c_api/jaxpip_mod.f90`](c_api/jaxpip_mod.f90) and link to either C++ backend.
The model path passed through the `ISO_C_BINDING` interface must be a
`c_char` array terminated by `c_null_char`.

## License

BSD 2-Clause License

## References

- (1) Xie, Z.; Bowman, J. M. Permutationally Invariant Polynomial Basis for Molecular Energy Surface Fitting via Monomial Symmetrization. _J. Chem. Theory Comput._ **2010**, _6_ (1), 26–34. https://doi.org/10.1021/ct9004917.
- (2) Nandi, A.; Qu, C.; Bowman, J. M. Using Gradients in Permutationally Invariant Polynomial Potential Fitting: A Demonstration for CH4 Using as Few as 100 Configurations. _J. Chem. Theory Comput._ **2019**, _15_ (5), 2826–2835. https://doi.org/10.1021/acs.jctc.9b00043.
- (3) Jiang, B.; Guo, H. Permutation Invariant Polynomial Neural Network Approach to Fitting Potential Energy Surfaces. _J. Chem. Phys._ **2013**, _139_ (5). https://doi.org/10.1063/1.4817187.
- (4) Li, J.; Jiang, B.; Guo, H. Permutation Invariant Polynomial Neural Network Approach to Fitting Potential Energy Surfaces. II. Four-Atom Systems. _J. Chem. Phys._ **2013**, _139_ (20). https://doi.org/10.1063/1.4832697.
- (5) Lu, D.; Li, J. Full-Dimensional Global Potential Energy Surfaces Describing Abstraction and Exchange for the H + H2S Reaction. _J. Chem. Phys._ **2016**, _145_ (1), 014303. https://doi.org/10.1063/1.4954765.
- (6) Drehwald, M. S.; Jamali, A.; Vargas-Hernández, R. A. MOLPIPx: An End-to-End Differentiable Package for Permutationally Invariant Polynomials in Python and Rust. _J. Chem. Phys._ **2025**, _162_ (8). https://doi.org/10.1063/5.0250837.
- (7) Li, J.; Song, K.; Guo, H.; Li, J. Efficient Tensorized Evaluation of Permutation Invariant Polynomials for Representing Potential Energy Surfaces. _J. Chem. Theory Comput_. **2026**, _22_ (19), 9940–9953. https://doi.org/10.1021/acs.jctc.6c01659.
