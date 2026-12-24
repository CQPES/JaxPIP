"""Global and centered Spoke-Chord PIP (SC-PIP) basis generator (pure Python + NumPy).

Generates permutation-invariant polynomial bases for molecular potential
energy surfaces (without importing JAX) and exports them in three
interchangeable formats:

* ``InvariantBasis`` JSON (human-readable delivery, consumed by
  ``PolynomialDescriptor.from_file`` and the whole JaxPIP ecosystem),
* flat ``(B, s)`` ``.npz`` binaries (fast binary cache),
* compact ``scpip_reps_v1`` / ``centered_scpip_reps_v1`` CSR orbit-representative
  ``.npz`` archives (zero-materialization delivery for large molecules and
  high-capacity local clusters).
"""

from .filters import RULES, passes_rule
from .schema import Template, compile_template
from .builder import (
    BuildPlan,
    GlobalSCPIPBasis,
    OrbitRepBasis,
    bounded_compositions,
    build_global_sc_pip,
    build_orbit_reps,
    normalize_spec,
    plan_global_sc_pip,
)
from .centered import (
    CENTERED_RULES,
    CenteredBuildPlan,
    CenteredOrbitRepBasis,
    CenteredSCPIPBasis,
    build_centered_orbit_reps,
    build_centered_sc_pip,
    normalize_centered_spec,
    plan_centered_sc_pip,
)
from .io import (
    load_basis_npz,
    load_centered_reps_npz,
    load_reps_npz,
    save_basis_json,
    save_basis_npz,
    save_centered_reps_npz,
    save_reps_npz,
    to_invariant_basis,
)

__all__ = [
    "CENTERED_RULES",
    "RULES",
    "BuildPlan",
    "CenteredBuildPlan",
    "CenteredOrbitRepBasis",
    "CenteredSCPIPBasis",
    "GlobalSCPIPBasis",
    "OrbitRepBasis",
    "Template",
    "bounded_compositions",
    "build_centered_orbit_reps",
    "build_centered_sc_pip",
    "build_global_sc_pip",
    "build_orbit_reps",
    "compile_template",
    "load_basis_npz",
    "load_centered_reps_npz",
    "load_reps_npz",
    "normalize_centered_spec",
    "normalize_spec",
    "passes_rule",
    "plan_centered_sc_pip",
    "plan_global_sc_pip",
    "save_basis_json",
    "save_basis_npz",
    "save_centered_reps_npz",
    "save_reps_npz",
    "to_invariant_basis",
]
