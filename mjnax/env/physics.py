"""Physics backends that advance MuJoCo models.

Every backend returns :class:`Data`, a backend-independent view of the quantities
that tasks read, together with a ``native`` payload that only the backend uses.

- :class:`Mjx` steps MJX on its JAX implementation; differentiable and
  available on every accelerator.
- :class:`MjxWarp` steps MJX on its Warp implementation in float32, on CUDA GPUs
  or the CPU; requires the ``warp`` extra.
- :class:`Mujoco` steps C MuJoCo on the host through ``jax.pure_callback``; it is
  the reference against which the other backends are compared.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass
from mujoco import _functions as functions
from mujoco import _structs as structs
from mujoco import mjx

#: Quantities of C MuJoCo's ``mjData`` exposed to tasks, after the state fields.
DERIVED = (
    "xpos",
    "xmat",
    "xipos",
    "site_xpos",
    "site_xmat",
    "subtree_com",
    "cinert",
    "cvel",
    "cfrc_ext",
    "qfrc_actuator",
    "qfrc_constraint",
    "sensordata",
)
STATE = ("qpos", "qvel", "act", "ctrl", "time")


@dataclass
class Data[N]:
    """Physics quantities of one world.

    Rotation matrices have shape ``(..., 3, 3)``. Other fields follow C MuJoCo's
    ``mjData`` names and shapes.

    Type parameters:
        N: Backend payload needed to continue the simulation.

    Attributes:
        qpos: Generalized positions ``(nq,)``.
        qvel: Generalized velocities ``(nv,)``.
        act: Actuator activations ``(na,)``.
        ctrl: Controls of the last step ``(nu,)``.
        time: Simulation time.
        xpos: Body frame positions ``(nbody, 3)``.
        xmat: Body frame orientations ``(nbody, 3, 3)``.
        xipos: Body centers of mass ``(nbody, 3)``.
        site_xpos: Site positions ``(nsite, 3)``.
        site_xmat: Site orientations ``(nsite, 3, 3)``.
        subtree_com: Subtree centers of mass ``(nbody, 3)``.
        cinert: Body inertias in the center-of-mass frame ``(nbody, 10)``.
        cvel: Body velocities in the center-of-mass frame ``(nbody, 6)``.
        cfrc_ext: External body forces ``(nbody, 6)``; zero unless the backend
            computes contact forces.
        qfrc_actuator: Actuator forces ``(nv,)``.
        qfrc_constraint: Constraint forces ``(nv,)``.
        sensordata: Sensor readings ``(nsensordata,)``.
        native: Backend payload.
    """

    qpos: jax.Array
    qvel: jax.Array
    act: jax.Array
    ctrl: jax.Array
    time: jax.Array
    xpos: jax.Array
    xmat: jax.Array
    xipos: jax.Array
    site_xpos: jax.Array
    site_xmat: jax.Array
    subtree_com: jax.Array
    cinert: jax.Array
    cvel: jax.Array
    cfrc_ext: jax.Array
    qfrc_actuator: jax.Array
    qfrc_constraint: jax.Array
    sensordata: jax.Array
    native: N


def load(path: str | Path) -> structs.MjModel:
    """Load an MJCF file into a host MuJoCo model."""
    return structs.MjModel.from_xml_path(str(path))


def _mjx_step(model: mjx.Model, native: mjx.Data, ctrl: chex.Array, nstep: int) -> mjx.Data:
    """Hold ``ctrl`` for ``nstep`` MJX steps."""
    native = native.replace(ctrl=jnp.asarray(ctrl, native.ctrl.dtype))
    return jax.lax.fori_loop(0, nstep, lambda _, d: mjx.step(model, d), native)


def _mjx_view(native: mjx.Data) -> Data[mjx.Data]:
    """Expose MJX data of any implementation through the common view."""
    public = native.__dataclass_fields__
    fields = {
        name: getattr(native if name in public else native._impl, name) for name in STATE + DERIVED
    }
    return Data(**fields, native=native)


@dataclasses.dataclass(frozen=True, eq=False)
class Mjx:
    """Step MJX with its JAX implementation.

    Attributes:
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step, as C MuJoCo's
            ``mj_rnePostConstraint`` does.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
        where: Select between fresh and running data of one world.
    """

    mj_model: structs.MjModel
    contact_forces: bool = False

    @functools.cached_property
    def model(self) -> mjx.Model:
        """Device model, built eagerly even when first accessed inside a trace."""
        with jax.ensure_compile_time_eval():
            return mjx.put_model(self.mj_model, impl="jax")

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[mjx.Data]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``."""
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        native = mjx.make_data(self.model, impl="jax")
        native = native.replace(
            qpos=jnp.asarray(qpos, native.qpos.dtype), qvel=jnp.asarray(qvel, native.qvel.dtype)
        )
        return _mjx_view(mjx.forward(self.model, native))

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        native = _mjx_step(self.model, data.native, ctrl, nstep)
        if self.contact_forces:
            native = mjx.rne_postconstraint(self.model, native)
        return _mjx_view(native)

    def where(self, done: jax.Array, fresh: Data[mjx.Data], data: Data[mjx.Data]) -> Data[mjx.Data]:
        """Take ``fresh`` if the scalar ``done`` is true, else ``data``."""
        return _mjx_view(data.native.where(done, fresh.native))


@dataclasses.dataclass(frozen=True, eq=False)
class MjxWarp:
    """Step MJX with its Warp implementation.

    Warp computes in float32 regardless of ``jax_enable_x64``; positions,
    velocities, and controls are cast on entry. Contact and constraint buffers are
    allocated once: ``naconmax`` bounds the contacts summed over all worlds of a
    batch, and ``njmax`` bounds the constraints of each world. Contacts beyond
    ``naconmax`` are dropped with a printed warning, so size it for the batch.

    Attributes:
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` in each step, as C MuJoCo's
            ``mj_rnePostConstraint`` does.
        naconmax: Contact capacity across all worlds; MuJoCo Warp's default if
            ``None``.
        njmax: Constraint capacity per world; MuJoCo Warp's default if ``None``.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
        where: Select between fresh and running data of one world.
    """

    mj_model: structs.MjModel
    contact_forces: bool = False
    naconmax: int | None = None
    njmax: int | None = None

    @functools.cached_property
    def model(self) -> mjx.Model:
        """Device model, built eagerly even when first accessed inside a trace."""
        with jax.ensure_compile_time_eval(), jax.enable_x64(False):
            model = mjx.put_model(self.mj_model, impl="warp")
        opt = model.opt._impl.replace(run_rne_postconstraint=self.contact_forces)
        return model.replace(opt=model.opt.replace(_impl=opt))

    @functools.cached_property
    def _blank(self) -> mjx.Data:
        """Data with allocated buffers at the reference pose, built eagerly."""
        with jax.ensure_compile_time_eval(), jax.enable_x64(False):
            return mjx.make_data(
                self.mj_model, impl="warp", naconmax=self.naconmax, njmax=self.njmax
            )

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[mjx.Data]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``."""
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        native = self._blank.replace(
            qpos=jnp.asarray(qpos, jnp.float32), qvel=jnp.asarray(qvel, jnp.float32)
        )
        return _mjx_view(mjx.forward(self.model, native))

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        ctrl = jnp.asarray(ctrl, jnp.float32)
        return _mjx_view(_mjx_step(self.model, data.native, ctrl, nstep))

    def where(self, done: jax.Array, fresh: Data[mjx.Data], data: Data[mjx.Data]) -> Data[mjx.Data]:
        """Take ``fresh`` if the scalar ``done`` is true, else ``data``, keeping shared buffers."""
        return _mjx_view(data.native.where(done, fresh.native))


@dataclasses.dataclass(frozen=True, eq=False)
class Mujoco:
    """Step C MuJoCo on the host through ``jax.pure_callback``.

    The simulation continues from the state fields and the solver warm start kept
    in ``native``. It runs under ``jit`` and ``vmap`` but is not differentiable,
    and batched worlds are stepped sequentially.

    Attributes:
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step with
            ``mj_rnePostConstraint``.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
        where: Select between fresh and running data of one world.
    """

    mj_model: structs.MjModel
    contact_forces: bool = False

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[jax.Array]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``."""
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        return jax.pure_callback(
            self._host_init, self._shapes(), qpos, qvel, vmap_method="sequential"
        )

    def step(self, data: Data[jax.Array], ctrl: chex.Array, nstep: int) -> Data[jax.Array]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        host_step = functools.partial(self._host_step, nstep=nstep)
        return jax.pure_callback(host_step, self._shapes(), data, ctrl, vmap_method="sequential")

    def where(
        self, done: jax.Array, fresh: Data[jax.Array], data: Data[jax.Array]
    ) -> Data[jax.Array]:
        """Take ``fresh`` if the scalar ``done`` is true, else ``data``."""
        return jax.tree.map(lambda f, d: jnp.where(done, f, d), fresh, data)

    def _shapes(self) -> Data[jax.ShapeDtypeStruct]:
        """Shapes and dtypes of the data of one world."""
        mj_data = structs.MjData(self.mj_model)
        dtype = jnp.result_type(float)
        fields = {name: np.asarray(getattr(mj_data, name)) for name in STATE + DERIVED}
        fields["xmat"] = fields["xmat"].reshape(-1, 3, 3)
        fields["site_xmat"] = fields["site_xmat"].reshape(-1, 3, 3)
        shapes: dict[str, Any] = {
            name: jax.ShapeDtypeStruct(value.shape, dtype) for name, value in fields.items()
        }
        warmstart = jax.ShapeDtypeStruct(mj_data.qacc_warmstart.shape, dtype)
        return Data(**shapes, native=warmstart)

    def _export(self, mj_data: structs.MjData) -> Data[np.ndarray]:
        """Copy host data into the common view at JAX's default float precision."""
        dtype = jnp.result_type(float)
        fields = {name: np.asarray(getattr(mj_data, name), dtype=dtype) for name in STATE + DERIVED}
        fields["xmat"] = fields["xmat"].reshape(-1, 3, 3)
        fields["site_xmat"] = fields["site_xmat"].reshape(-1, 3, 3)
        return Data(**fields, native=np.asarray(mj_data.qacc_warmstart, dtype=dtype))

    def _host_init(self, qpos: np.ndarray, qvel: np.ndarray) -> Data[np.ndarray]:
        """Set the state and run ``mj_forward`` on the host."""
        mj_data = structs.MjData(self.mj_model)
        mj_data.qpos[:] = qpos
        mj_data.qvel[:] = qvel
        functions.mj_forward(self.mj_model, mj_data)
        return self._export(mj_data)

    def _host_step(self, data: Data[np.ndarray], ctrl: np.ndarray, nstep: int) -> Data[np.ndarray]:
        """Restore the state, step C MuJoCo, and export the result."""
        mj_data = structs.MjData(self.mj_model)
        for name in ("qpos", "qvel", "act"):
            getattr(mj_data, name)[:] = getattr(data, name)
        mj_data.time = float(data.time)
        mj_data.qacc_warmstart[:] = data.native
        mj_data.ctrl[:] = ctrl
        functions.mj_step(self.mj_model, mj_data, nstep)
        if self.contact_forces:
            functions.mj_rnePostConstraint(self.mj_model, mj_data)
        return self._export(mj_data)
