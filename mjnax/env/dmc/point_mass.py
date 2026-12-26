"""Point mass: reach a target with a point mass, ported from ``dm_control.suite.point_mass``.

Only ``easy`` is ported: ``hard`` draws the actuators' tendon coefficients each episode, a
change to the model that the physics backends do not yet take per world."""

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
from mjnax.env.rewards import tolerance


@dataclasses.dataclass(frozen=True)
class PointMassEasy:
    """Bring a point mass to a target; ``dmc/PointMassEasy``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/PointMassEasy"
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("point_mass.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint positions drawn by dm_control's joint randomizer, at rest."""
        qpos = _common.limited_and_rotational(key, phys.mj_model)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Near the target, times a small-control bonus."""
        mj_model = self.mj_model
        target, mass = mj_model.geom("target").id, mj_model.geom("pointmass").id
        size = float(mj_model.geom_size[target, 0])
        distance = jnp.linalg.norm(next_data.geom_xpos[target] - next_data.geom_xpos[mass])
        near_target = tolerance(distance, bounds=(0, size), margin=size)
        control = tolerance(next_data.ctrl, margin=1, value_at_margin=0, sigmoid="quadratic")
        return near_target * (control.mean() + 4) / 5

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
