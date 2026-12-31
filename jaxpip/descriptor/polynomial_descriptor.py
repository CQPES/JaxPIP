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


def _validate_descriptor_kwargs(
    alpha: float,
    decay_kernel: str,
    dtype: Any,
) -> float:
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
            stacklevel=3,
        )
    if decay_kernel not in ("morse", "reciprocal"):
        raise KeyError(f"Unsupported decay_kernel: {decay_kernel!r}")
    return _validate_alpha(alpha)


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
        alpha = _validate_descriptor_kwargs(alpha, decay_kernel, dtype)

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

    @classmethod
    def _from_plan(
        cls,
        plan: CompiledBasisPlan,
        alpha: float,
        decay_kernel: str,
        dtype: Any,
    ) -> "PolynomialDescriptor":
        self = cls.__new__(cls)
        self.dtype = dtype
        self.alpha = alpha
        self.decay_kernel = decay_kernel
        self._plan = plan
        self.basis_info = plan.basis_info
        self._idx_i = plan.idx_i
        self._idx_j = plan.idx_j
        self._poly_seg_ids_are_sorted = True
        self._basis_matrix_cache = None
        self._poly_seg_ids_cache = None
        return self

    @property
    def kept_poly_indices(self) -> np.ndarray:
        """Indices of input polynomials retained in the compiled descriptor."""
        return self._plan.kept_poly_indices

    @property
    def dropped_orbit_indices(self) -> np.ndarray:
        """Indices of input orbits dropped under ``remainder_policy='drop_unsupported'``."""
        return self._plan.dropped_orbit_indices

    @property
    def basis_matrix(self) -> jax.Array:
        if self._plan.raw_flat_u8 is None:
            raise RuntimeError(
                "basis_matrix is unavailable for a zero-materialization "
                "representative-compiled descriptor (the flat (N_mu, N_d) "
                "monomial matrix was never allocated)."
            )
        if self._basis_matrix_cache is None:
            with jax.ensure_compile_time_eval():
                self._basis_matrix_cache = jnp.asarray(
                    self._plan.raw_flat_u8, dtype=jnp.uint8
                )
        return self._basis_matrix_cache

    @property
    def poly_seg_ids(self) -> jax.Array:
        if self._plan.raw_orbit_len is None:
            raise RuntimeError(
                "poly_seg_ids is unavailable for a zero-materialization "
                "representative-compiled descriptor (the flat (N_mu, N_d) "
                "monomial matrix was never allocated)."
            )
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
        *,
        remainder_policy: Literal["lazy", "drop_unsupported", "error"] = "lazy",
        max_rem_rows: int = 2_000_000,
    ) -> "PolynomialDescriptor":
        """Initialize PolynomialDescriptor from a basis file (JSON, flat .npz, or reps .npz).

        A ``.npz`` file holding compact CSR orbit representatives
        (``format == "scpip_reps_v1"`` or keys ``rep_offsets`` / ``rep_edges``)
        is compiled directly via :meth:`from_reps` without materializing the
        flat ``(N_mu, N_d)`` matrix.  A ``.npz`` file holding a flat ``(B, s)``
        basis (keys ``B`` / ``s``, or ``basis_matrix`` / ``poly_seg_ids``) is
        loaded via :meth:`from_flat`.  Every other extension goes through the
        ``InvariantBasis`` JSON loader unchanged.
        """
        if basis_file.endswith(".npz"):
            is_reps = False
            reps_data = None
            try:
                with np.load(basis_file, allow_pickle=False) as z:
                    keys = z.files
                    if (
                        ("format" in keys and str(z["format"]) == "scpip_reps_v1")
                        or ("rep_offsets" in keys and "rep_edges" in keys)
                    ):
                        is_reps = True
                        req = ("counts", "rep_offsets", "rep_edges", "rep_exps", "orbit_lens")
                        missing = [k for k in req if k not in keys]
                        if missing:
                            raise KeyError(
                                f"representative .npz missing required keys {missing}, got {keys}"
                            )
                        reps_data = (
                            tuple(int(c) for c in np.asarray(z["counts"]).tolist()),
                            np.array(z["rep_offsets"], copy=True),
                            np.array(z["rep_edges"], copy=True),
                            np.array(z["rep_exps"], copy=True),
                            np.array(z["orbit_lens"], copy=True),
                            np.array(z["poly_of_orbit"], copy=True) if "poly_of_orbit" in keys else None,
                            np.array(z["coeff_of_orbit"], copy=True) if "coeff_of_orbit" in keys else None,
                        )
                    else:
                        b_key = "B" if "B" in keys else "basis_matrix"
                        s_key = "s" if "s" in keys else "poly_seg_ids"
                        if b_key not in keys or s_key not in keys:
                            raise KeyError(
                                "expected keys ('B', 's'), "
                                "('basis_matrix', 'poly_seg_ids'), or "
                                f"('counts', 'rep_offsets', 'rep_edges', 'rep_exps', 'orbit_lens'), "
                                f"got {keys}"
                            )
                        # Validate the (B, s) data here so that a malformed file is
                        # reported as a failed load, exactly like a malformed JSON basis.
                        basis_matrix, poly_seg_ids = _validate_flat_basis(
                            z[b_key], z[s_key]
                        )
            except Exception as e:
                raise RuntimeError(f"Failed to load basis file: {e}") from e

            if is_reps:
                (
                    counts,
                    rep_offsets,
                    rep_edges,
                    rep_exps,
                    orbit_lens,
                    poly_of_orbit,
                    coeff_of_orbit,
                ) = reps_data
                return cls.from_reps(
                    counts,
                    rep_offsets,
                    rep_edges,
                    rep_exps,
                    orbit_lens,
                    poly_of_orbit=poly_of_orbit,
                    coeff_of_orbit=coeff_of_orbit,
                    decay_kernel=decay_kernel,
                    alpha=alpha,
                    dtype=dtype,
                    remainder_policy=remainder_policy,
                    max_rem_rows=max_rem_rows,
                )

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
        alpha = _validate_descriptor_kwargs(alpha, decay_kernel, dtype)
        plan = CompiledBasisPlan.from_flat(
            basis_matrix,
            poly_seg_ids,
            alpha=alpha,
            decay_kernel=decay_kernel,
            dtype=dtype,
            _prevalidated=_prevalidated,
        )
        return cls._from_plan(plan, alpha=alpha, decay_kernel=decay_kernel, dtype=dtype)

    @classmethod
    def from_reps(
        cls,
        reps_or_counts: Any,
        rep_offsets: Any = None,
        rep_edges: Any = None,
        rep_exps: Any = None,
        orbit_lens: Any = None,
        *,
        poly_of_orbit: Any = None,
        coeff_of_orbit: Any = None,
        decay_kernel: Literal["morse", "reciprocal"] = "morse",
        alpha: float = 1.0,
        dtype: Any = jnp.float64,
        remainder_policy: Literal["lazy", "drop_unsupported", "error"] = "lazy",
        max_rem_rows: int = 2_000_000,
    ) -> "PolynomialDescriptor":
        """Initialize a zero-materialization descriptor directly from orbit representatives.

        Accepts either an ``OrbitRepBasis``-like object as the sole positional
        argument (with attributes ``stoichiometry``/``counts``, ``rep_offsets``,
        ``rep_edges``, ``rep_exps``, ``orbit_lens``, and optional
        ``poly_of_orbit`` / ``coeff_of_orbit``), or the raw arrays explicitly.
        """
        if rep_offsets is None and hasattr(reps_or_counts, "rep_offsets"):
            obj = reps_or_counts
            counts = getattr(obj, "stoichiometry", None)
            if counts is None:
                counts = getattr(obj, "counts")
            rep_offsets = obj.rep_offsets
            rep_edges = obj.rep_edges
            rep_exps = obj.rep_exps
            orbit_lens = obj.orbit_lens
            if poly_of_orbit is None:
                poly_of_orbit = getattr(obj, "poly_of_orbit", None)
            if coeff_of_orbit is None:
                coeff_of_orbit = getattr(obj, "coeff_of_orbit", None)
        elif rep_offsets is None and isinstance(reps_or_counts, dict):
            d = reps_or_counts
            counts = d["counts"] if "counts" in d else d["stoichiometry"]
            rep_offsets = d["rep_offsets"]
            rep_edges = d["rep_edges"]
            rep_exps = d["rep_exps"]
            orbit_lens = d["orbit_lens"]
            if poly_of_orbit is None:
                poly_of_orbit = d.get("poly_of_orbit")
            if coeff_of_orbit is None:
                coeff_of_orbit = d.get("coeff_of_orbit")
        else:
            counts = reps_or_counts
            if (
                rep_offsets is None
                or rep_edges is None
                or rep_exps is None
                or orbit_lens is None
            ):
                raise ValueError(
                    "from_reps requires either an OrbitRepBasis object or all of "
                    "(counts, rep_offsets, rep_edges, rep_exps, orbit_lens)."
                )

        alpha = _validate_descriptor_kwargs(alpha, decay_kernel, dtype)
        plan = CompiledBasisPlan.from_reps(
            counts=counts,
            rep_offsets=rep_offsets,
            rep_edges=rep_edges,
            rep_exps=rep_exps,
            orbit_lens=orbit_lens,
            poly_of_orbit=poly_of_orbit,
            coeff_of_orbit=coeff_of_orbit,
            alpha=alpha,
            decay_kernel=decay_kernel,
            dtype=dtype,
            remainder_policy=remainder_policy,
            max_rem_rows=max_rem_rows,
        )
        return cls._from_plan(plan, alpha=alpha, decay_kernel=decay_kernel, dtype=dtype)

    @classmethod
    def from_scpip(
        cls,
        counts: Any,
        d_max: Optional[int] = None,
        k_max: int = 4,
        rule: str = "connected",
        *,
        d_max_by_k: Optional[dict[int, int]] = None,
        decay_kernel: Literal["morse", "reciprocal"] = "morse",
        alpha: float = 1.0,
        dtype: Any = jnp.float64,
        remainder_policy: Literal["lazy", "drop_unsupported", "error"] = "lazy",
        max_rem_rows: int = 2_000_000,
    ) -> "PolynomialDescriptor":
        """Build a zero-materialization Global SC-PIP descriptor on the fly via ``jaxpip.basis.scpip``."""
        from jaxpip.basis.scpip import build_orbit_reps

        reps = build_orbit_reps(
            counts,
            d_max=d_max,
            k_max=None if d_max_by_k is not None else k_max,
            d_max_by_k=d_max_by_k,
            rule=rule,
        )
        return cls.from_reps(
            reps,
            decay_kernel=decay_kernel,
            alpha=alpha,
            dtype=dtype,
            remainder_policy=remainder_policy,
            max_rem_rows=max_rem_rows,
        )

    @classmethod
    def from_nrpip(
        cls,
        counts: Any,
        d_max: Optional[int] = None,
        *,
        k_max: Optional[int] = None,
        prefer: str = "elementary",
        decay_kernel: Literal["morse", "reciprocal"] = "morse",
        alpha: float = 1.0,
        dtype: Any = jnp.float64,
        remainder_policy: Literal["lazy", "drop_unsupported", "error"] = "lazy",
        max_rem_rows: int = 2_000_000,
    ) -> "PolynomialDescriptor":
        """Build a zero-materialization Non-Redundant PIP descriptor on the fly via ``jaxpip.basis.nrpip``."""
        from jaxpip.basis.nrpip import build_nrpip_reps

        reps = build_nrpip_reps(
            counts,
            d_max=d_max,
            k_max=k_max,
            prefer=prefer,
        )
        return cls.from_reps(
            reps,
            decay_kernel=decay_kernel,
            alpha=alpha,
            dtype=dtype,
            remainder_policy=remainder_policy,
            max_rem_rows=max_rem_rows,
        )
