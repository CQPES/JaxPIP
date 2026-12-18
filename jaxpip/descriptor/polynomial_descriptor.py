from typing import Any, Literal, Optional
import warnings

import jax
from jax import numpy as jnp
import numpy as np

from jaxpip.basis import load_basis
from jaxpip.descriptor._plan import CompiledBasisPlan
from jaxpip.descriptor._validation import (
    _validate_alpha,
    _validate_flat_basis,
    _validate_nested_basis,
)
from jaxpip.descriptor.kernel import kernel_morse, kernel_reciprocal
from jaxpip.types import InvariantBasis


class PolynomialDescriptor:
    def __init__(
        self,
        basis_set: InvariantBasis,
        alpha: float = 1.0,
        decay_kernel: Literal["morse", "reciprocal"] = "morse",
        dtype: Any = jnp.float64,
    ) -> None:
        """
        Arguments:
            basis_set (InvariantBasis): Permutation invariant basis set.
            alpha (float): Range parameter for the distance decay kernel.
                Defaults to 1.0.
            decay_kernel (Literal["morse", "reciprocal"]): Choice of kernel
                for internuclear distance decay.
                Defaults to "morse".
            dtype (Any): Floating point precision (jnp.float64 or jnp.float32).
                Defaults to jnp.float64.
        """
        if not jnp.issubdtype(jnp.dtype(dtype), jnp.floating):
            raise ValueError(
                f"PolynomialDescriptor dtype must be a floating-point type "
                f"(e.g. jnp.float64 or jnp.float32), got {dtype!r}"
            )

        if dtype == jnp.float64 and not jax.config.read("jax_enable_x64"):
            warnings.warn(
                "PolynomialDescriptor is initialized with float64, "
                "but JAX x64 is not enabled. "
                "Please call `jax.config.update('jax_enable_x64', True)` "
                "at the beginning of your script.",
                UserWarning,
                stacklevel=2,
            )

        if decay_kernel not in ("morse", "reciprocal"):
            raise KeyError(f"Unsupported decay_kernel: {decay_kernel!r}")

        alpha = _validate_alpha(alpha)

        self.dtype = dtype
        self.alpha = alpha
        self.decay_kernel = decay_kernel

        self._plan = CompiledBasisPlan(
            basis_set=basis_set,
            alpha=alpha,
            decay_kernel=decay_kernel,
            dtype=dtype,
        )
        self.basis_info = self._plan.basis_info
        self._idx_i = self._plan.idx_i
        self._idx_j = self._plan.idx_j
        self._poly_seg_ids_are_sorted = True

        self._basis_matrix_cache: Optional[jax.Array] = None
        self._poly_seg_ids_cache: Optional[jax.Array] = None

    @property
    def basis_matrix(self) -> jax.Array:
        if self._basis_matrix_cache is None:
            with jax.ensure_compile_time_eval():
                self._basis_matrix_cache = jnp.asarray(
                    self._plan.raw_flat_u8, dtype=jnp.uint8
                )
        return self._basis_matrix_cache

    @property
    def poly_seg_ids(self) -> jax.Array:
        if self._poly_seg_ids_cache is None:
            seg_np = np.repeat(
                np.arange(self.basis_info.num_poly, dtype=np.int32),
                self._plan.raw_orbit_len,
            )
            with jax.ensure_compile_time_eval():
                self._poly_seg_ids_cache = jnp.asarray(seg_np, dtype=jnp.int32)
        return self._poly_seg_ids_cache

    @property
    def _kernel(self):
        if self.decay_kernel == "morse":
            return lambda r: kernel_morse(
                basis_matrix=self.basis_matrix.astype(self.dtype),
                r=r,
                alpha=self.alpha,
            )
        return lambda r: kernel_reciprocal(
            basis_matrix=self.basis_matrix.astype(self.dtype),
            r=r,
            ln_alpha=jnp.log(self.alpha),
        )

    def __call__(
        self,
        xyz: jax.Array,
    ) -> jax.Array:
        """Calculate permutation invariant polynomial (PIP).

        Arguments:
            xyz (jax.Array): Cartesian coordinates xyz with shape (n, 3),
                where n is the number of atoms, in Angstroms.

        Returns:
            p (jax.Array): Permutation invariant polynomial.
        """
        return self._plan(xyz)

    def __repr__(self):
        return (
            f"PolynomialDescriptor(\n"
            f"    info={self.basis_info},\n"
            f"    alpha={self.alpha},\n"
            f"    decay_kernel={self.decay_kernel},\n"
            f")"
        )

    @property
    def feature_dim(self):
        return self.basis_info.num_poly

    @classmethod
    def from_file(
        cls,
        basis_file: str,
        decay_kernel: Literal["morse", "reciprocal"] = "morse",
        alpha: float = 1.0,
        dtype: Any = jnp.float64,
    ) -> "PolynomialDescriptor":
        """Initilize PolynomialDescriptor from basis set json.

        A ``.npz`` file holding a flat ``(B, s)`` basis (keys ``B`` / ``s``, or
        ``basis_matrix`` / ``poly_seg_ids``) is loaded directly through
        :meth:`from_flat`, skipping the nested-list flattening.  Every other
        extension goes through the ``InvariantBasis`` JSON loader unchanged.
        """
        if basis_file.endswith(".npz"):
            try:
                with np.load(basis_file, allow_pickle=False) as z:
                    keys = z.files
                    b_key = "B" if "B" in keys else "basis_matrix"
                    s_key = "s" if "s" in keys else "poly_seg_ids"
                    if b_key not in keys or s_key not in keys:
                        raise KeyError(
                            "expected keys ('B', 's') or "
                            f"('basis_matrix', 'poly_seg_ids'), got {keys}"
                        )
                    # Validate the (B, s) data here so that a malformed file is
                    # reported as a failed load, exactly like a malformed JSON basis.
                    basis_matrix, poly_seg_ids = _validate_flat_basis(z[b_key], z[s_key])
            except Exception as e:
                raise RuntimeError(f"Failed to load basis file: {e}") from e
            # Built outside the try: bad alpha / decay_kernel / dtype arguments
            # raise the same errors here as on the JSON path.
            return cls.from_flat(
                basis_matrix,
                poly_seg_ids,
                alpha=alpha,
                decay_kernel=decay_kernel,
                dtype=dtype,
                _prevalidated=True,
            )

        try:
            basis_set = load_basis(basis_file)
            basis_matrix, orbit_len = _validate_nested_basis(basis_set)
            poly_seg_ids = np.repeat(
                np.arange(orbit_len.shape[0], dtype=np.int32), orbit_len
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load basis file: {e}") from e

        return cls.from_flat(
            basis_matrix,
            poly_seg_ids,
            alpha=alpha,
            decay_kernel=decay_kernel,
            dtype=dtype,
            _prevalidated=True,
        )

    @classmethod
    def from_flat(
        cls,
        basis_matrix: Any,
        poly_seg_ids: Any,
        decay_kernel: Literal["morse", "reciprocal"] = "morse",
        alpha: float = 1.0,
        dtype: Any = jnp.float64,
        *,
        _prevalidated: bool = False,
    ) -> "PolynomialDescriptor":
        """Initialize PolynomialDescriptor from a flat ``(B, s)`` basis.

        The exponent matrix and the segment ids are consumed as they are, so
        the nested ``InvariantBasis`` list (and its Python-level flattening)
        is never built.  A malformed ``(B, s)`` raises ``ValueError``; invalid
        ``dtype`` / ``decay_kernel`` arguments raise as in the constructor.

        Arguments:
            basis_matrix (Any): ``(M, D)`` integer exponent matrix with values
                in ``[0, 255]`` and ``D = N * (N - 1) / 2``.
            poly_seg_ids (Any): ``(M,)`` non-decreasing integer segment ids
                covering ``0 .. P - 1`` contiguously.
            decay_kernel, alpha, dtype: same as the constructor.
        """
        if not jnp.issubdtype(jnp.dtype(dtype), jnp.floating):
            raise ValueError(
                f"PolynomialDescriptor dtype must be a floating-point type "
                f"(e.g. jnp.float64 or jnp.float32), got {dtype!r}"
            )
        if dtype == jnp.float64 and not jax.config.read("jax_enable_x64"):
            warnings.warn(
                "PolynomialDescriptor is initialized with float64, "
                "but JAX x64 is not enabled. "
                "Please call `jax.config.update('jax_enable_x64', True)` "
                "at the beginning of your script.",
                UserWarning,
                stacklevel=2,
            )
        if decay_kernel not in ("morse", "reciprocal"):
            raise KeyError(f"Unsupported decay_kernel: {decay_kernel!r}")

        alpha = _validate_alpha(alpha)

        self = cls.__new__(cls)
        self.dtype = dtype
        self.alpha = alpha
        self.decay_kernel = decay_kernel

        self._plan = CompiledBasisPlan.from_flat(
            basis_matrix,
            poly_seg_ids,
            alpha=alpha,
            decay_kernel=decay_kernel,
            dtype=dtype,
            _prevalidated=_prevalidated,
        )
        self.basis_info = self._plan.basis_info
        self._idx_i = self._plan.idx_i
        self._idx_j = self._plan.idx_j
        self._poly_seg_ids_are_sorted = True

        self._basis_matrix_cache: Optional[jax.Array] = None
        self._poly_seg_ids_cache: Optional[jax.Array] = None
        return self
