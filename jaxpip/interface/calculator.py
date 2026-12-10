from typing import List, Optional, Tuple, Union

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
import jax
from jax import numpy as jnp
import numpy as np

from jaxpip.model import PolynomialLinearModel, PolynomialNeuralNetwork


class JaxPIPCalculator(Calculator):
    implemented_properties = [
        "energy",
        "forces",
        "hessian",
    ]

    def __init__(
        self,
        model: Union[PolynomialLinearModel, PolynomialNeuralNetwork],
        to_angstrom: float = 1.0,
        to_eV: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model

        inv_to_ang = 1.0 / float(to_angstrom)
        e_scale = float(to_eV)
        f_scale = float(to_eV) * inv_to_ang
        h_scale = float(to_eV) * (inv_to_ang * inv_to_ang)

        @jax.jit
        def _energy_kernel(
            xyz: jax.Array,
        ) -> jax.Array:
            return model.get_energy(xyz * inv_to_ang) * e_scale

        @jax.jit
        def _energy_forces_kernel(
            xyz: jax.Array,
        ) -> Tuple[jax.Array, jax.Array]:
            energy, forces = model.get_energy_and_forces(xyz * inv_to_ang)
            return energy * e_scale, forces * f_scale

        @jax.jit
        def _energy_forces_hessian_kernel(
            xyz: jax.Array,
        ) -> Tuple[jax.Array, jax.Array, jax.Array]:
            if hasattr(model, "_get_energy_forces_and_hessian"):
                energy, forces, hessian = model._get_energy_forces_and_hessian(
                    xyz * inv_to_ang
                )
            else:
                energy, forces = model.get_energy_and_forces(xyz * inv_to_ang)
                hessian = model.get_hessian(xyz * inv_to_ang)
            return energy * e_scale, forces * f_scale, hessian * h_scale

        self._energy_kernel = _energy_kernel
        self._energy_forces_kernel = _energy_forces_kernel
        self._energy_forces_hessian_kernel = _energy_forces_hessian_kernel

    def get_hessian(
        self,
        atoms: Optional[Atoms] = None,
    ) -> np.ndarray:
        return self.get_property("hessian", atoms)

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties: Optional[List[str]] = None,
        system_changes=all_changes,
    ) -> None:
        if properties is None:
            properties = self.implemented_properties

        super().calculate(
            atoms,
            properties,
            system_changes,
        )

        xyz = jnp.asarray(
            self.atoms.get_positions(),
            dtype=self.model.dtype,
        )

        if "hessian" in properties:
            energy, forces, hessian = self._energy_forces_hessian_kernel(xyz)
            self.results["energy"] = float(energy)
            self.results["forces"] = np.asarray(forces)
            self.results["hessian"] = np.asarray(hessian)

        elif "forces" in properties:
            energy, forces = self._energy_forces_kernel(xyz)
            self.results["energy"] = float(energy)
            self.results["forces"] = np.asarray(forces)

        elif "energy" in properties:
            energy = self._energy_kernel(xyz)
            self.results["energy"] = float(energy)
