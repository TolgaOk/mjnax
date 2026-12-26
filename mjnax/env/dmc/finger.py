"""Finger: spin a hinged body with a finger, ported from ``dm_control.suite.finger``.

Only ``spin`` is ported so far; ``turn_easy`` and ``turn_hard`` draw a target each episode."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics

#: Hinge speed above which the spinner counts as spinning.
_SPIN_VELOCITY = 15.0


def _xz(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """The x and z readings of a position sensor."""
    return _common.sensor(mj_model, data, name)[jnp.asarray([0, 2])]


def _obs(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Joint angles and the tip relative to the spinner, velocities, and log1p touches."""

    def readings(*names: str) -> jax.Array:
        return jnp.concatenate([_common.sensor(mj_model, data, name) for name in names])

    tip = _xz(mj_model, data, "tip") - _xz(mj_model, data, "spinner")
    position = jnp.concatenate([readings("proximal", "distal"), tip])
    velocity = readings("proximal_velocity", "distal_velocity", "hinge_velocity")
    return jnp.concatenate([position, velocity, jnp.log1p(readings("touchtop", "touchbottom"))])


@dataclasses.dataclass(frozen=True)
class FingerSpin:
    """Spin a hinged body with a two-link finger; ``dmc/FingerSpin``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/FingerSpin"
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the hinge damping that Spin sets each episode."""
        mj_model = _common.compile_xml("finger.xml")
        mj_model.dof_damping[mj_model.joint("hinge").dofadr[0]] = 0.03
        return mj_model

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint angles drawn by dm_control's joint randomizer until nothing touches."""
        return _common.collision_free(
            phys, key, lambda k: _common.limited_and_rotational(k, phys.mj_model)
        )

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angles, the tip's position, velocities, and touches."""
        return _obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the spinner turns faster than 15 in the negative direction."""
        hinge = _common.sensor(self.mj_model, next_data, "hinge_velocity")[0]
        return (hinge <= -_SPIN_VELOCITY).astype(hinge.dtype)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
