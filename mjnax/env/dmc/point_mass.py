"""Point mass: reach a target with a point mass, ported from ``dm_control.suite.point_mass``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance


def _directions(key: jax.Array) -> jax.Array:
    """Two unit directions in the plane, flat: the second is redrawn while the two are within
    ``acos(0.9)`` of parallel, as dm_control draws the coefficients of point_mass's tendons."""

    def unit(k: jax.Array) -> jax.Array:
        v = jrd.normal(k, (2,))
        return v / _common.norm(v)

    def redraw(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        k, _ = carry
        k, sub = jrd.split(k)
        return k, unit(sub)

    k1, k2, k3 = jrd.split(key, 3)
    first = unit(k1)
    parallel = lambda carry: jnp.abs(jnp.dot(first, carry[1])) > 0.9  # noqa: E731
    _, second = jax.lax.while_loop(parallel, redraw, (k2, unit(k3)))
    return jnp.concatenate([first, second])


class _PointMass:
    """The task shared by the point masses; with ``randomize_gains``, each control pushes
    along a random direction, drawn each episode."""

    randomize_gains: ClassVar[bool]
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data]
    time_limit: float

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
        """Joint positions drawn by dm_control's joint randomizer, at rest; with random
        gains, the actuators' tendons pull along two unit directions, uniform on the circle,
        the second redrawn while within ``acos(0.9)`` of the first either way."""
        kq, kd = jrd.split(key)
        qpos, qvel = _common.limited_and_rotational(kq, phys.mj_model), jnp.zeros(phys.mj_model.nv)
        if not self.randomize_gains:
            return phys.init(qpos, qvel)
        return phys.init(qpos, qvel, model_fields={"wrap_prm": _directions(kd)})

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


@dataclasses.dataclass(frozen=True)
class PointMassEasy(_PointMass):
    """Bring a point mass to a target; ``dmc/PointMassEasy``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/PointMassEasy"
    randomize_gains: ClassVar[bool] = False
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20


@dataclasses.dataclass(frozen=True)
class PointMassHard(_PointMass):
    """Bring a point mass to a target, each control pushing along a random direction;
    ``dmc/PointMassHard``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/PointMassHard"
    randomize_gains: ClassVar[bool] = True
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20
