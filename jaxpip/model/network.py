import json
import os
from typing import Any, List, Literal, Optional, Tuple, Union

import equinox as eqx
import jax
from jax import custom_batching
from jax import numpy as jnp
import numpy as np

from jaxpip.descriptor import PolynomialDescriptor
from jaxpip.descriptor._backends import (
    _mm_hi,
    _tile_batch_scan,
    has_ad_tracer,
    is_export_or_symbolic_tracing,
)
from jaxpip.model.activation import ISRU


def _apply_layer(layer, h: jax.Array) -> jax.Array:
    """Evaluate a layer with HIGHEST matmul precision while bypassing jax2onnx's
    non-differentiable ``eqx.nn.linear`` / ``eqx.nn.lambda`` monkeypatches."""
    if isinstance(layer, eqx.nn.Linear):
        dt = h.dtype
        w = layer.weight.astype(dt) if layer.weight.dtype != dt else layer.weight
        out = _mm_hi(h, w.T)
        if layer.bias is not None:
            b = layer.bias.astype(dt) if layer.bias.dtype != dt else layer.bias
            out = out + b
        return out
    if isinstance(layer, eqx.nn.Lambda):
        return layer.fn(h)
    return layer(h)


class FeatureScaler(eqx.Module):
    # (N_poly - 1,)
    p_min: jax.Array
    p_max: jax.Array
    V_min: jax.Array
    V_max: jax.Array
    eps: float = 1.0e-12  # fp64

    def __init__(
        self,
        p_min: Union[jax.Array, np.ndarray],
        p_max: Union[jax.Array, np.ndarray],
        V_min: Union[jax.Array, np.ndarray, float],
        V_max: Union[jax.Array, np.ndarray, float],
    ) -> None:
        self.p_min = jnp.asarray(p_min)
        self.p_max = jnp.asarray(p_max)
        self.V_min = jnp.asarray(V_min)
        self.V_max = jnp.asarray(V_max)

    def scale_and_offset(self, dtype) -> Tuple[jax.Array, jax.Array]:
        p_min = self.p_min.astype(dtype) if self.p_min.dtype != dtype else self.p_min
        p_max = self.p_max.astype(dtype) if self.p_max.dtype != dtype else self.p_max
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        span = p_max - p_min
        nonzero = span > zero
        safe_span = jnp.where(nonzero, span, one)
        scale = jnp.where(nonzero, two / safe_span, zero)
        offset = jnp.where(nonzero, -one - p_min * scale, zero)
        return scale, offset

    def rescale_p(
        self,
        p: jax.Array,
    ) -> jax.Array:
        scale, offset = self.scale_and_offset(p.dtype)
        return p * scale + offset

    def unscale_V(
        self,
        V_scaled: jax.Array,
    ) -> jax.Array:
        dt = V_scaled.dtype
        v_min = self.V_min.astype(dt) if self.V_min.dtype != dt else self.V_min
        v_max = self.V_max.astype(dt) if self.V_max.dtype != dt else self.V_max
        half = jnp.asarray(0.5, dtype=dt)
        return V_scaled * (half * (v_max - v_min)) + half * (v_max + v_min)


class PolynomialNeuralNetwork(eqx.Module):
    """Polynomial Neural Network"""

    descriptor: PolynomialDescriptor = eqx.field(static=True)
    layers: eqx.nn.Sequential
    scaler: FeatureScaler
    dtype: jnp.dtype = eqx.field(static=True)

    _hidden_layers: List[int] = eqx.field(static=True)
    _activation_name: str = eqx.field(static=True)

    def __init__(
        self,
        descriptor: PolynomialDescriptor,
        hidden_layers: List[int],
        key: jax.Array,
        activation: Literal["tanh", "isru"] = "tanh",
    ) -> None:
        self.descriptor = descriptor
        self._hidden_layers = hidden_layers
        self._activation_name = (
            activation.lower() if isinstance(activation, str) else "custom"
        )

        _dtype = descriptor.dtype
        self.dtype = _dtype

        num_inputs = descriptor.feature_dim - 1

        self.scaler = FeatureScaler(
            p_min=jnp.zeros(num_inputs, dtype=_dtype),
            p_max=jnp.ones(num_inputs, dtype=_dtype),
            V_min=jnp.array(0.0),
            V_max=jnp.array(1.0),
        )

        layer_sizes = [num_inputs] + hidden_layers + [1]
        keys = jax.random.split(key, len(layer_sizes) - 1)

        _activation_map = {
            "tanh": eqx.nn.Lambda(jax.nn.tanh),
            "isru": ISRU(),
        }

        if isinstance(activation, str):
            act_key = activation.lower()
            if act_key not in _activation_map:
                raise ValueError(
                    f"Unsupported built-in activation: {activation!r} "
                    f"(expected one of {sorted(_activation_map)})"
                )
            activation_fn = _activation_map[act_key]
        else:
            if not callable(activation):
                raise ValueError(
                    f"activation must be a built-in name or callable, got {type(activation).__name__}"
                )
            activation_fn = activation

        param_initializer = jax.nn.initializers.glorot_uniform()

        layers = []
        for i in range(len(layer_sizes) - 1):
            linear_layer = eqx.nn.Linear(
                in_features=layer_sizes[i],
                out_features=layer_sizes[i + 1],
                use_bias=True,
                dtype=_dtype,
                key=keys[i],
            )
            w_key, _ = jax.random.split(keys[i])
            new_weight = param_initializer(
                w_key,
                shape=(layer_sizes[i + 1], layer_sizes[i]),
                dtype=_dtype,
            )
            new_bias = jnp.zeros(
                shape=(layer_sizes[i + 1],),
                dtype=_dtype,
            )
            linear_layer = eqx.tree_at(
                where=lambda layer: (layer.weight, layer.bias),
                pytree=linear_layer,
                replace=(new_weight, new_bias),
            )
            layers.append(linear_layer)
            if i < len(layer_sizes) - 2:
                layers.append(activation_fn)

        self.layers = eqx.nn.Sequential(layers)

    def update_scaler(
        self,
        p_all: jax.Array,
        V_all: jax.Array,
    ) -> "PolynomialNeuralNetwork":
        if p_all.shape[1] == self.descriptor.feature_dim:
            p_use = p_all[:, 1:]
        else:
            p_use = p_all

        new_scaler = FeatureScaler(
            p_min=jnp.min(p_use, axis=0),
            p_max=jnp.max(p_use, axis=0),
            V_min=jnp.min(V_all),
            V_max=jnp.max(V_all),
        )
        return eqx.tree_at(
            where=lambda m: m.scaler,
            pytree=self,
            replace=new_scaler,
        )

    def save(
        self,
        model_file: str = "jaxpip_network.eqx",
    ) -> str:
        model_file = os.path.abspath(model_file)

        hyperparams = {
            "alpha": float(self.descriptor.alpha),
            "decay_kernel": self.descriptor.decay_kernel,
            "dtype": jnp.dtype(self.dtype).name,
            "hidden_layers": self._hidden_layers,
            "activation": self._activation_name,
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
        activation: Optional[Any] = None,
        *,
        remainder_policy: Optional[str] = None,
        max_rem_rows: Optional[int] = None,
    ) -> "PolynomialNeuralNetwork":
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

            saved_activation = hyperparams.get("activation", "tanh")
            if not isinstance(saved_activation, str):
                raise ValueError(
                    f"Invalid activation metadata in checkpoint: {saved_activation!r}"
                )
            saved_act_norm = saved_activation.lower()

            if saved_act_norm == "custom":
                if activation is None:
                    raise ValueError(
                        "Checkpoint was saved with a custom activation ('custom'); "
                        "pass the matching activation callable/module via "
                        "PolynomialNeuralNetwork.from_file(..., activation=...)."
                    )
                if isinstance(activation, str):
                    raise ValueError(
                        "Checkpoint activation mismatch: saved with custom activation "
                        f"('custom'), cannot load with built-in activation {activation!r}; "
                        "pass the matching custom callable/module."
                    )
                resolved_activation = activation
            else:
                if activation is not None:
                    if not isinstance(activation, str):
                        raise ValueError(
                            "Checkpoint activation mismatch: saved with built-in activation "
                            f"{saved_activation!r}, cannot load with a custom activation callable/module."
                        )
                    if activation.lower() != saved_act_norm:
                        raise ValueError(
                            "Checkpoint activation mismatch: saved with "
                            f"{saved_activation!r}, got {activation!r}."
                        )
                resolved_activation = saved_activation

            skeleton = cls(
                descriptor=descriptor,
                hidden_layers=hyperparams["hidden_layers"],
                key=jax.random.PRNGKey(114514),
                activation=resolved_activation,
            )

            model = eqx.tree_deserialise_leaves(f, skeleton)

        return model

    def _prepare_first_layer_readout(self, dt):
        plan = self.descriptor._plan
        scale, offset = self.scaler.scale_and_offset(dt)
        l0 = self.layers.layers[0]
        w0 = l0.weight.astype(dt) if l0.weight.dtype != dt else l0.weight
        W0_T = w0.T
        A_full = jnp.vstack(
            [jnp.zeros((1, W0_T.shape[1]), dtype=dt), scale[:, None] * W0_T]
        )
        b_eff = _mm_hi(offset, W0_T)
        if l0.bias is not None:
            b0 = l0.bias.astype(dt) if l0.bias.dtype != dt else l0.bias
            b_eff = b0 + b_eff
        return plan.prepare_readout_weights(A_full), b_eff

    def _eval_tail_from_h0(self, h: jax.Array) -> jax.Array:
        for layer in self.layers.layers[1:]:
            h = _apply_layer(layer, h)
        return self.scaler.unscale_V(h[..., 0])

    def _eval_all_layers(self, x: jax.Array) -> jax.Array:
        h = x
        for layer in self.layers.layers:
            h = _apply_layer(layer, h)
        return self.scaler.unscale_V(h[..., 0])

    def _energy_from_y_ring(self, y: jax.Array, pb, pure_lax: bool = False) -> jax.Array:
        plan = self.descriptor._plan
        prep, b_eff = pb
        h0 = plan.readout_from_y_prepared(y, prep, pure_lax=pure_lax) + b_eff
        if h0.ndim == 1:
            return self._eval_tail_from_h0(h0)
        return jax.vmap(self._eval_tail_from_h0)(h0)

    def _energy_from_u_1wave(self, u: jax.Array) -> jax.Array:
        plan = self.descriptor._plan
        dt = u.dtype
        scale, offset = self.scaler.scale_and_offset(dt)
        l0 = self.layers.layers[0]
        w0 = l0.weight.astype(dt) if l0.weight.dtype != dt else l0.weight
        W0_T = w0.T
        W0_eff = scale[:, None] * W0_T
        b_eff = _mm_hi(offset, W0_T)
        if l0.bias is not None:
            b0 = l0.bias.astype(dt) if l0.bias.dtype != dt else l0.bias
            b_eff = b0 + b_eff

        if plan.basis_info.num_flat_mono == plan.raw_num_poly:
            E, _ = plan._get_1wave_E_and_seg(dt)
            E_nc = E[1:]
            if u.ndim == 1:
                p_nc = jnp.exp(_mm_hi(E_nc, u))
                return self._eval_tail_from_h0(_mm_hi(p_nc, W0_eff) + b_eff)
            p_nc_T = jnp.exp(_mm_hi(E_nc, u.T))
            h0 = _mm_hi(W0_eff.T, p_nc_T).T + b_eff
            return jax.vmap(self._eval_tail_from_h0)(h0)

        p_full = plan._eval_p_from_u_1wave(u)
        h0 = _mm_hi(p_full[..., 1:], W0_eff) + b_eff
        if h0.ndim == 1:
            return self._eval_tail_from_h0(h0)
        return jax.vmap(self._eval_tail_from_h0)(h0)

    def get_energy(
        self,
        xyz: jax.Array,
    ) -> jax.Array:
        if self.descriptor.feature_dim <= 1:
            p_full = self.descriptor(xyz)
            X = self.scaler.rescale_p(p_full[..., 1:])
            if X.ndim == 1:
                return self._eval_all_layers(X)
            return jax.vmap(self._eval_all_layers)(X)

        plan = self.descriptor._plan
        l0_w = self.layers.layers[0].weight
        if (
            xyz.ndim <= 3
            and not is_export_or_symbolic_tracing(xyz)
            and not has_ad_tracer(xyz, l0_w)
            and plan._gpu_1wave_E_u8 is None
            and plan._is_cpu_low_sym_1wave()
        ):
            plan._ensure_cpu_1wave_arrays()
            return self._energy_from_u_1wave(plan._coords_to_u(xyz))
        if is_export_or_symbolic_tracing(xyz) or has_ad_tracer(xyz, l0_w):
            pb = self._prepare_first_layer_readout(xyz.dtype)
            return self._energy_from_y_ring(plan.coords_to_y(xyz), pb)

        if xyz.ndim >= 3:
            batch_size = int(xyz.shape[0])
            if xyz.ndim == 3 and plan._should_use_gpu_1wave(batch_size, xyz.dtype):
                return self._energy_from_u_1wave(plan._coords_to_u(xyz))
            use_sc_pure = (
                plan.chosen_irred_backend == "star_chord"
                and batch_size >= int(plan._GPU_STAR_CHORD_MIN_BATCH)
            )
            pb = self._prepare_first_layer_readout(xyz.dtype)
            if xyz.ndim == 3:
                tile = plan._choose_batch_tile(batch_size, xyz.dtype, is_ef=False)
                if tile > 0:
                    return _tile_batch_scan(
                        lambda xt: self._energy_from_y_ring(
                            plan.coords_to_y(xt), pb, pure_lax=use_sc_pure
                        ),
                        xyz,
                        tile,
                    )
            return self._energy_from_y_ring(
                plan.coords_to_y(xyz), pb, pure_lax=use_sc_pure
            )

        @custom_batching.custom_vmap
        def _nn_e_1d(x1: jax.Array) -> jax.Array:
            if plan._should_use_gpu_1wave(1, x1.dtype):
                return self._energy_from_u_1wave(plan._coords_to_u(x1))
            pb = self._prepare_first_layer_readout(x1.dtype)
            return self._energy_from_y_ring(plan.coords_to_y(x1), pb)

        @_nn_e_1d.def_vmap
        def _nn_e_vmap(axis_size, in_b, xb):
            if not in_b[0]:
                return _nn_e_1d(xb), False
            if isinstance(axis_size, int) and plan._should_use_gpu_1wave(
                axis_size, xb.dtype
            ):
                return self._energy_from_u_1wave(plan._coords_to_u(xb)), True
            use_sc_pure = (
                isinstance(axis_size, int)
                and plan.chosen_irred_backend == "star_chord"
                and axis_size >= int(plan._GPU_STAR_CHORD_MIN_BATCH)
            )
            pb = self._prepare_first_layer_readout(xb.dtype)
            tile = (
                plan._choose_batch_tile(axis_size, xb.dtype, is_ef=False)
                if isinstance(axis_size, int)
                else 0
            )
            if tile > 0:
                return (
                    _tile_batch_scan(
                        lambda xt: self._energy_from_y_ring(
                            plan.coords_to_y(xt), pb, pure_lax=use_sc_pure
                        ),
                        xb,
                        tile,
                    ),
                    True,
                )
            return (
                self._energy_from_y_ring(
                    plan.coords_to_y(xb), pb, pure_lax=use_sc_pure
                ),
                True,
            )

        return _nn_e_1d(xyz)

    def get_energy_and_forces(
        self,
        xyz: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
        if self.descriptor.feature_dim <= 1:
            V, g = jax.value_and_grad(self.get_energy)(xyz)
            return V, -(g - jnp.mean(g, axis=0))

        plan = self.descriptor._plan
        l0_w = self.layers.layers[0].weight
        if (
            xyz.ndim <= 3
            and not is_export_or_symbolic_tracing(xyz)
            and not has_ad_tracer(xyz, l0_w)
            and plan._gpu_1wave_E_u8 is None
            and plan._is_cpu_low_sym_1wave()
        ):
            plan._ensure_cpu_1wave_arrays()
            return plan._energy_and_forces_from_u(xyz, self._energy_from_u_1wave)
        if is_export_or_symbolic_tracing(xyz) or has_ad_tracer(xyz, l0_w):
            pb = self._prepare_first_layer_readout(xyz.dtype)
            return plan.energy_and_forces(
                xyz, lambda yv: self._energy_from_y_ring(yv, pb)
            )

        @custom_batching.custom_vmap
        def _nn_ef_1d(x1: jax.Array) -> Tuple[jax.Array, jax.Array]:
            if plan._should_use_gpu_1wave(1, x1.dtype):
                return plan._energy_and_forces_from_u(x1, self._energy_from_u_1wave)
            pb = self._prepare_first_layer_readout(x1.dtype)
            return plan.energy_and_forces(
                x1, lambda yv: self._energy_from_y_ring(yv, pb)
            )

        @_nn_ef_1d.def_vmap
        def _nn_ef_vmap(axis_size, in_b, xb):
            if not in_b[0]:
                v, f = _nn_ef_1d(xb)
                return (v, f), (False, False)
            if isinstance(axis_size, int) and plan._should_use_gpu_1wave(
                axis_size, xb.dtype
            ):
                fn1 = lambda x1: plan._energy_and_forces_from_u(
                    x1, self._energy_from_u_1wave
                )
                v_b, f_b = jax.vmap(fn1)(xb)
                return (v_b, f_b), (True, True)
            use_sc_pure = (
                isinstance(axis_size, int)
                and plan.chosen_irred_backend == "star_chord"
                and axis_size >= int(plan._GPU_STAR_CHORD_MIN_BATCH)
            )
            pb = self._prepare_first_layer_readout(xb.dtype)
            fn_ring = lambda x1: plan.energy_and_forces(
                x1, lambda yv: self._energy_from_y_ring(yv, pb, pure_lax=use_sc_pure)
            )
            tile = (
                plan._choose_batch_tile(axis_size, xb.dtype, is_ef=True)
                if isinstance(axis_size, int)
                else 0
            )
            if tile > 0:
                v_b, f_b = _tile_batch_scan(jax.vmap(fn_ring), xb, tile)
            else:
                v_b, f_b = jax.vmap(fn_ring)(xb)
            return (v_b, f_b), (True, True)

        return _nn_ef_1d(xyz)

    def _get_energy_forces_and_hessian(
        self,
        xyz: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        plan = self.descriptor._plan
        if self.descriptor.feature_dim <= 1:
            V, f = self.get_energy_and_forces(xyz)
            H = jax.hessian(self.get_energy)(xyz).reshape((3 * xyz.shape[0],) * 2)
            return V, f, H
        if plan._should_use_1wave_hessian(xyz.dtype):
            return plan.energy_forces_and_hessian_from_u_1wave(
                xyz, self._energy_from_u_1wave
            )
        pb = self._prepare_first_layer_readout(xyz.dtype)
        return plan.energy_forces_and_hessian_from_y(
            xyz, lambda yv: self._energy_from_y_ring(yv, pb, pure_lax=True)
        )

    def get_hessian(
        self,
        xyz: jax.Array,
    ) -> jax.Array:
        return self._get_energy_forces_and_hessian(xyz)[2]
