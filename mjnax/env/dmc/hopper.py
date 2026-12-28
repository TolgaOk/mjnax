"""Hopper: stand or hop a planar one-legged robot, ported from ``dm_control.suite.hopper``."""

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

#: Height of the torso over the foot above which standing counts fully.
_STAND_HEIGHT = 0.6
#: Forward speed above which hopping counts fully.
_HOP_SPEED = 2


def _obs(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Positions without the horizontal one, velocities, and log1p of both foot touches."""
    touch = jnp.concatenate(
        [_common.sensor(mj_model, data, name) for name in ("touch_toe", "touch_heel")]
    )
    return jnp.concatenate([data.qpos[1:], data.qvel, jnp.log1p(touch)])


def _reward(mj_model: structs.MjModel, data: Data, hopping: bool) -> jax.Array:
    """Standing tall, times hopping forward or a small-control bonus."""
    torso, foot = mj_model.body("torso").id, mj_model.body("foot").id
    standing = tolerance(data.xipos[torso, 2] - data.xipos[foot, 2], (_STAND_HEIGHT, 2))
    if hopping:
        speed = _common.sensor(mj_model, data, "torso_subtreelinvel")[0]
        hop = tolerance(
            speed,
            bounds=(_HOP_SPEED, float("inf")),
            margin=_HOP_SPEED / 2,
            value_at_margin=0.5,
            sigmoid="linear",
        )
        return standing * hop
    control = tolerance(data.ctrl, margin=1, value_at_margin=0, sigmoid="quadratic").mean()
    return standing * (control + 4) / 5


@dataclasses.dataclass(frozen=True)
class HopperStand:
    """Balance a planar hopper upright; ``dmc/HopperStand``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HopperStand"
    hopping: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("hopper.xml")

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
        """Positions without the horizontal one, velocities, and foot touches."""
        return _obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing, times hopping or small control."""
        return _reward(self.mj_model, next_data, self.hopping)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HopperHop:
    """Hop a planar hopper forward; ``dmc/HopperHop``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HopperHop"
    hopping: ClassVar[bool] = True
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("hopper.xml")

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
        """Positions without the horizontal one, velocities, and foot touches."""
        return _obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing, times hopping or small control."""
        return _reward(self.mj_model, next_data, self.hopping)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
