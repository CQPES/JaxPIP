import json
import os
from typing import Optional, Tuple

import equinox as eqx
import jax
from jax import numpy as jnp

from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.descriptor._backends import _mm_hi, is_export_or_symbolic_tracing


class PolynomialLinearModel(eqx.Module):
    """Polynomial Linear Model

    Attributes:
        descriptor (PolynomialDescriptor): Polynomial based descriptor.
        coeffs (jax.Array): Linear fitting coefficients.
        dtype (jnp.dtype): Data type inherit from descriptor.
    """

    descriptor: PolynomialDescriptor = eqx.field(static=True)
    coeffs: jax.Array
    dtype: jnp.dtype = eqx.field(static=True)

    def __init__(
        self,
        descriptor: PolynomialDescriptor,
        coeffs: Optional[jax.Array] = None,
    ) -> None:
        self.descriptor = descriptor
        self.dtype = descriptor.dtype
        _dtype = descriptor.dtype

        if coeffs is not None:
            self.coeffs = jnp.asarray(coeffs, dtype=_dtype)
        else:
            self.coeffs = jnp.zeros(
                shape=(descriptor.feature_dim,),
                dtype=_dtype,
            )

    def update_coeffs(
        self,
        new_coeffs: jax.Array,
    ) -> "PolynomialLinearModel":
        _new_coeffs = jnp.asarray(new_coeffs, dtype=self.dtype)
        return eqx.tree_at(lambda model: model.coeffs, self, _new_coeffs)

    def save(
        self,
        model_file: str = "jaxpip_linear.eqx",
    ) -> str:
        model_file = os.path.abspath(model_file)

        hyperparams = {
            "alpha": float(self.descriptor.alpha),
            "decay_kernel": self.descriptor.decay_kernel,
            "dtype": jnp.dtype(self.dtype).name,
            "basis_sha256": self.descriptor._plan.basis_fingerprint(),
        }
        plan = self.descriptor._plan
        if plan.raw_flat_u8 is None:
            if plan.remainder_policy not in (None, "lazy"):
                hyperparams["remainder_policy"] = plan.remainder_policy
            if plan.max_rem_rows is not None and plan.max_rem_rows != 2_000_000:
                hyperparams["max_rem_rows"] = int(plan.max_rem_rows)

        with open(model_file, "wb") as f:
            f.write((json.dumps(hyperparams) + "\n").encode("utf-8"))
            eqx.tree_serialise_leaves(f, self)

        return model_file

    @classmethod
    def from_file(
        cls,
        basis_file: str,
        model_file: str,
        *,
        remainder_policy: Optional[str] = None,
        max_rem_rows: Optional[int] = None,
    ) -> "PolynomialLinearModel":
        basis_file = os.path.abspath(basis_file)
        model_file = os.path.abspath(model_file)

        with open(model_file, "rb") as f:
            hyperparams = json.loads(f.readline().decode("utf-8"))

            eff_policy = (
                remainder_policy
                if remainder_policy is not None
                else hyperparams.get("remainder_policy", "lazy")
            )
            eff_max_rem = (
                max_rem_rows
                if max_rem_rows is not None
                else hyperparams.get("max_rem_rows", 2_000_000)
            )
            descriptor = PolynomialDescriptor.from_file(
                basis_file=basis_file,
                alpha=hyperparams.get("alpha", 1.0),
                decay_kernel=hyperparams.get("decay_kernel", "morse"),
                dtype=jnp.dtype(hyperparams.get("dtype", "float64")),
                remainder_policy=eff_policy,
                max_rem_rows=eff_max_rem,
            )

            saved_sha256 = hyperparams.get("basis_sha256")
            if saved_sha256 is not None:
                loaded_sha256 = descriptor._plan.basis_fingerprint()
                if saved_sha256 != loaded_sha256:
                    raise ValueError(
                        "Checkpoint basis mismatch: the model was saved with a "
                        f"different basis (checkpoint basis_sha256={saved_sha256}, "
                        f"loaded basis_sha256={loaded_sha256})."
                    )

            skeleton = cls(descriptor=descriptor)
            model = eqx.tree_deserialise_leaves(f, skeleton)

        return model

    def get_energy(
        self,
        xyz: jax.Array,
    ) -> jax.Array:
        return self.descriptor._plan.linear_energy(xyz, self.coeffs)

    def get_energy_and_forces(
        self,
        xyz: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
        return self.descriptor._plan.linear_energy_and_forces(xyz, self.coeffs)

    def _get_energy_forces_and_hessian(
        self,
        xyz: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        plan = self.descriptor._plan
        if not is_export_or_symbolic_tracing(xyz):
            schur = plan._get_schur_linear_plan(self.coeffs)
            if schur is not None:
                out_dt = jnp.result_type(xyz.dtype, self.coeffs.dtype)
                evs = schur.get_evaluators(out_dt, plan.platform)
                return plan.energy_forces_and_hessian_from_y(xyz, evs["eval_y_1d"])
        if plan._should_use_1wave_hessian(xyz.dtype):
            E, seg = plan._get_1wave_E_and_seg(xyz.dtype)
            c_flat = (
                self.coeffs.astype(xyz.dtype)
                if plan.basis_info.num_flat_mono == plan.raw_num_poly
                else self.coeffs.astype(xyz.dtype)[seg]
            )
            return plan.energy_forces_and_hessian_from_u_1wave(
                xyz,
                lambda uv: jnp.dot(
                    jnp.exp(_mm_hi(E, uv)),
                    c_flat,
                    precision=jax.lax.Precision.HIGHEST,
                ),
            )
        prep = plan.prepare_readout_weights(self.coeffs)
        return plan.energy_forces_and_hessian_from_y(
            xyz, lambda yv: plan.readout_from_y_prepared(yv, prep, pure_lax=True)
        )

    def get_hessian(
        self,
        xyz: jax.Array,
    ) -> jax.Array:
        return self._get_energy_forces_and_hessian(xyz)[2]
