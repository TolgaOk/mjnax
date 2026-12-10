"""Physics backends that advance MuJoCo models.

Every backend returns :class:`Data`, a backend-independent view of the quantities
that tasks read, together with a ``native`` payload that only the backend uses.

- :class:`MjxJax` steps MJX on its JAX implementation; differentiable and
  available on every accelerator.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import chex
import jax
from chex import dataclass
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


@dataclasses.dataclass(frozen=True, eq=False)
class MjxJax:
    """Step MJX with its JAX implementation.

    Attributes:
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step, as C MuJoCo's
            ``mj_rnePostConstraint`` does.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
    """

    mj_model: structs.MjModel
    contact_forces: bool = False

    @functools.cached_property
    def model(self) -> mjx.Model:
        """Device model."""
        return mjx.put_model(self.mj_model, impl="jax")

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[mjx.Data]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``."""
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        data = mjx.make_data(self.model, impl="jax").replace(qpos=qpos, qvel=qvel)
        return self._view(mjx.forward(self.model, data))

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        native = data.native.replace(ctrl=ctrl)
        native = jax.lax.fori_loop(0, nstep, lambda _, d: mjx.step(self.model, d), native)
        if self.contact_forces:
            native = mjx.rne_postconstraint(self.model, native)
        return self._view(native)

    def _view(self, native: mjx.Data) -> Data[mjx.Data]:
        """Expose the native data through the common view."""
        public = native.__dataclass_fields__
        fields = {
            name: getattr(native if name in public else native._impl, name)
            for name in STATE + DERIVED
        }
        return Data(**fields, native=native)
