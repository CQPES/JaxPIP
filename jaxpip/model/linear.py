import json
import os
from typing import Optional, Tuple

import equinox as eqx
import jax
from jax import numpy as jnp

from jaxpip.descriptor import PolynomialDescriptor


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
        }

        with open(model_file, "wb") as f:
            f.write((json.dumps(hyperparams) + "\n").encode("utf-8"))
            eqx.tree_serialise_leaves(f, self)

        return model_file

    @classmethod
    def from_file(
        cls,
        basis_file: str,
        model_file: str,
    ) -> "PolynomialLinearModel":
        basis_file = os.path.abspath(basis_file)
        model_file = os.path.abspath(model_file)

        with open(model_file, "rb") as f:
            hyperparams = json.loads(f.readline().decode("utf-8"))

            descriptor = PolynomialDescriptor.from_file(
                basis_file=basis_file,
                alpha=hyperparams.get("alpha", 1.0),
                decay_kernel=hyperparams.get("decay_kernel", "morse"),
                dtype=jnp.dtype(hyperparams.get("dtype", "float64")),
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
        if plan._should_use_gpu_1wave(1, xyz.dtype):
            E_T = (
                plan._gpu_1wave_E_T.astype(xyz.dtype)
                if plan._gpu_1wave_E_T.dtype != xyz.dtype
                else plan._gpu_1wave_E_T
            )
            c_flat = self.coeffs.astype(xyz.dtype)[plan._gpu_1wave_seg]
            return plan.energy_forces_and_hessian_from_u_1wave(
                xyz, lambda uv: jnp.dot(jnp.exp(uv @ E_T), c_flat)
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
