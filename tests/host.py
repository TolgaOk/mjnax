"""A reference backend that steps each world alone with the MuJoCo bindings, for tests.

``HostMujoco`` is :class:`~mjnax.env.physics.Mujoco` stepping through one
``jax.pure_callback`` per call, which runs ``mj_step`` on the host world by world. Tests
compare the ffi library against it bit for bit.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
from collections.abc import Mapping
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
from mujoco import _functions as functions
from mujoco import _structs as structs

from mjnax.env.physics import DERIVED, MATRICES, STATE, Data, Mujoco, start


def _device_to_bits(value: chex.Array, dtype: np.dtype) -> jax.Array:
    """Bits of ``value`` at ``dtype`` as ``uint32`` words along a new last axis.

    Callbacks pass ``uint32`` unchanged, whereas floats are converted to the x64
    setting of the thread that runs the callback, which need not be the caller's.
    """
    bits = jax.lax.bitcast_convert_type(jnp.asarray(value, dtype), jnp.uint32)
    return bits if bits.ndim > jnp.ndim(value) else bits[..., None]


def _device_from_bits(bits: jax.Array, dtype: np.dtype) -> jax.Array:
    """Reinterpret ``uint32`` words as ``dtype`` values."""
    value = jax.lax.bitcast_convert_type(bits, dtype)
    return value[..., 0] if value.ndim == bits.ndim else value


def _host_to_bits(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Bits of ``value`` at ``dtype`` as ``uint32`` words along a new last axis."""
    words = np.dtype(dtype).itemsize // 4
    flat = np.ascontiguousarray(value, dtype=dtype).view(np.uint32)
    return flat.reshape(*np.shape(value), words)


def _host_from_bits(bits: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Reinterpret ``uint32`` words as ``dtype`` values."""
    return np.ascontiguousarray(bits).view(dtype).reshape(np.shape(bits)[:-1])


@dataclasses.dataclass(frozen=True, eq=False)
class HostMujoco(Mujoco):
    """:class:`Mujoco` stepping each world alone on the host, through ``jax.pure_callback``.

    Only for the installed MuJoCo, without an engine.
    """

    def init(
        self,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data[jax.Array]:
        """Create forward-computed data at a start, as the backend's ``init`` does, without
        model fields of its own."""
        if model_fields:
            raise NotImplementedError("the host reference runs the model's own fields")
        fresh = start(
            self.mj_model, qpos, qvel, act=act, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        ).values()
        return self._on_host(self._world_init, 0, *(jnp.asarray(x) for x in fresh))

    def step(self, data: Data[jax.Array], ctrl: chex.Array, nstep: int) -> Data[jax.Array]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        state = (data.qpos, data.qvel, data.act, data.time, data.mocap_pos, data.mocap_quat)
        return self._on_host(self._world_step, nstep, *state, data.native, ctrl)

    def step_or_init(
        self,
        data: Data[jax.Array],
        ctrl: chex.Array,
        nstep: int,
        done: jax.Array,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data[jax.Array]:
        """``init`` at the start if the scalar ``done`` is true, else ``step(data, ctrl, nstep)``."""
        if model_fields:
            raise NotImplementedError("the host reference runs the model's own fields")
        state = (data.qpos, data.qvel, data.act, data.time, data.mocap_pos, data.mocap_quat)
        flag = jnp.asarray(done, jnp.result_type(float))
        fresh = start(
            self.mj_model, qpos, qvel, act=act, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        ).values()
        return self._on_host(
            self._world_step_or_init,
            nstep,
            flag,
            *(jnp.asarray(x) for x in fresh),
            *state,
            data.native,
            ctrl,
        )

    @functools.cached_property
    def _init_model(self) -> Any:
        """The model under which ``init`` runs its forward pass: ``init_disable`` set."""
        model = copy.deepcopy(self.mj_model)
        model.opt.disableflags |= self.init_disable
        return model

    def _bit_shapes(self, dtype: np.dtype) -> Data[jax.ShapeDtypeStruct]:
        """Shapes of the bits of the data of one world at ``dtype``."""
        mj_data = structs.MjData(self.mj_model)
        fields = {name: np.asarray(getattr(mj_data, name)) for name in STATE + DERIVED}
        for name in MATRICES:
            fields[name] = fields[name].reshape(-1, 3, 3)
        words = np.dtype(dtype).itemsize // 4
        shapes: dict[str, Any] = {
            name: jax.ShapeDtypeStruct((*value.shape, words), np.uint32)
            for name, value in fields.items()
        }
        warmstart = jax.ShapeDtypeStruct((*mj_data.qacc_warmstart.shape, words), np.uint32)
        return Data(**shapes, native=warmstart)

    def _on_host(self, host: Any, nstep: int, *args: chex.Array) -> Data[jax.Array]:
        """Run ``host(scratch, out, i, *args_i)`` per world in one callback.

        Inputs and outputs cross the callback as ``uint32`` bits, so their precision is
        fixed at trace time.
        """
        dtype = jnp.result_type(float)
        bits = [_device_to_bits(arg, dtype) for arg in args]
        ranks = [b.ndim for b in bits]
        shapes = self._bit_shapes(dtype)

        def batched(*bits: np.ndarray) -> Data[np.ndarray]:
            batch = bits[0].shape[: bits[0].ndim - ranks[0]]
            size = math.prod(batch)
            values = [
                _host_from_bits(b, dtype).reshape(size, *b.shape[len(batch) : -1]) for b in bits
            ]
            out = {
                name: np.empty((size, *getattr(shapes, name).shape[:-1]), dtype)
                for name in (*STATE, *DERIVED, "native")
            }
            scratch = structs.MjData(self.mj_model)
            for i in range(size):
                host(scratch, out, i, *(value[i] for value in values), nstep=nstep)
            fields: dict[str, Any] = {
                name: _host_to_bits(value, dtype).reshape(*batch, *getattr(shapes, name).shape)
                for name, value in out.items()
            }
            return Data(**fields)

        out = jax.pure_callback(batched, shapes, *bits, vmap_method="broadcast_all")
        data = jax.tree.map(lambda x: _device_from_bits(x, dtype), out)
        return dataclasses.replace(data, ncon=data.ncon.astype(jnp.int32))

    def _export(self, mj_data: Any, out: dict[str, np.ndarray], i: int) -> None:
        """Copy host data into row ``i`` of the batch arrays."""
        for name in STATE + DERIVED:
            value = getattr(mj_data, name)
            out[name][i] = value.reshape(-1, 3, 3) if name in MATRICES else value
        out["native"][i] = mj_data.qacc_warmstart

    def _world_init(
        self,
        scratch: Any,
        out: dict[str, np.ndarray],
        i: int,
        qpos: np.ndarray,
        qvel: np.ndarray,
        act: np.ndarray,
        mocap_pos: np.ndarray,
        mocap_quat: np.ndarray,
        *,
        nstep: int,
    ) -> None:
        """Set the start, run ``mj_forward`` under ``init_disable``, and export world ``i``."""
        functions.mj_resetData(self.mj_model, scratch)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = qvel
        scratch.act[:] = act
        scratch.mocap_pos[:] = mocap_pos
        scratch.mocap_quat[:] = mocap_quat
        functions.mj_forward(self._init_model, scratch)
        self._export(scratch, out, i)

    def _world_step(
        self,
        scratch: Any,
        out: dict[str, np.ndarray],
        i: int,
        qpos: np.ndarray,
        qvel: np.ndarray,
        act: np.ndarray,
        time: np.ndarray,
        mocap_pos: np.ndarray,
        mocap_quat: np.ndarray,
        warmstart: np.ndarray,
        ctrl: np.ndarray,
        *,
        nstep: int,
    ) -> None:
        """Restore the state, step C MuJoCo as the backend asks, and export world ``i``."""
        functions.mj_resetData(self.mj_model, scratch)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = qvel
        scratch.act[:] = act
        scratch.time = float(time)
        scratch.mocap_pos[:] = mocap_pos
        scratch.mocap_quat[:] = mocap_quat
        scratch.qacc_warmstart[:] = warmstart
        scratch.ctrl[:] = ctrl
        functions.mj_step(self.mj_model, scratch, nstep)
        if self.contact_forces:
            functions.mj_rnePostConstraint(self.mj_model, scratch)
        if self.step1:
            functions.mj_step1(self.mj_model, scratch)
        self._export(scratch, out, i)

    def _world_step_or_init(
        self,
        scratch: Any,
        out: dict[str, np.ndarray],
        i: int,
        done: np.ndarray,
        *fresh_and_state: np.ndarray,
        nstep: int,
    ) -> None:
        """Init world ``i`` at its start, the first five arrays, if ``done``, else step it
        from the state, the rest."""
        fresh, state = fresh_and_state[:5], fresh_and_state[5:]
        if done:
            self._world_init(scratch, out, i, *fresh, nstep=nstep)
        else:
            self._world_step(scratch, out, i, *state, nstep=nstep)


def host(sim: Mujoco) -> HostMujoco:
    """The reference backend of ``sim``."""
    assert sim.engine is None, "the host reference steps only the installed MuJoCo"
    return HostMujoco(
        sim.mj_model,
        contact_forces=sim.contact_forces,
        step1=sim.step1,
        init_disable=sim.init_disable,
    )
