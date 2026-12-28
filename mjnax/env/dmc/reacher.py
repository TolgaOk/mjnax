"""Reacher: reach a target with a two-link arm, ported from ``dm_control.suite.reacher``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance


def _target_size(spec: specs.MjSpec, size: float) -> None:
    """The target radius that the task sets each episode."""
    spec.geom("target").size[0] = size


def _finger_to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The target relative to the fingertip, in the plane."""
    return data.mocap_pos[0, :2] - data.geom_xpos[mj_model.geom("finger").id, :2]


@dataclasses.dataclass(frozen=True)
class ReacherEasy:
    """Reach a large target with a planar arm; ``dmc/ReacherEasy``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/ReacherEasy"
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the target in a mocap body and of the task's size."""
        return _common.compile_xml(
            "reacher.xml", mocap=("target",), edit=functools.partial(_target_size, size=0.05)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer, the target at a random angle and
        distance, at rest."""
        kq, ka, kr = jrd.split(key, 3)
        mj_model = phys.mj_model
        start = _common.rest(mj_model)._replace(qpos=_common.limited_and_rotational(kq, mj_model))
        angle = jrd.uniform(ka, (), minval=0, maxval=2 * jnp.pi)
        radius = jrd.uniform(kr, (), minval=0.05, maxval=0.20)
        target = start.mocap_pos.at[0, 0].set(radius * jnp.sin(angle))
        target = target.at[0, 1].set(radius * jnp.cos(angle))
        return _common.init(phys, start._replace(mocap_pos=target))

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, the target from the fingertip, and velocities."""
        return jnp.concatenate([data.qpos, _finger_to_target(self.mj_model, data), data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the fingertip touches the target."""
        mj_model = self.mj_model
        radii = float(
            mj_model.geom_size[mj_model.geom("target").id, 0]
            + mj_model.geom_size[mj_model.geom("finger").id, 0]
        )
        return tolerance(_common.norm(_finger_to_target(mj_model, next_data)), (0, radii))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class ReacherHard:
    """Reach a small target with a planar arm; ``dmc/ReacherHard``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/ReacherHard"
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the target in a mocap body and of the task's size."""
        return _common.compile_xml(
            "reacher.xml", mocap=("target",), edit=functools.partial(_target_size, size=0.015)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer, the target at a random angle and
        distance, at rest."""
        kq, ka, kr = jrd.split(key, 3)
        mj_model = phys.mj_model
        start = _common.rest(mj_model)._replace(qpos=_common.limited_and_rotational(kq, mj_model))
        angle = jrd.uniform(ka, (), minval=0, maxval=2 * jnp.pi)
        radius = jrd.uniform(kr, (), minval=0.05, maxval=0.20)
        target = start.mocap_pos.at[0, 0].set(radius * jnp.sin(angle))
        target = target.at[0, 1].set(radius * jnp.cos(angle))
        return _common.init(phys, start._replace(mocap_pos=target))

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, the target from the fingertip, and velocities."""
        return jnp.concatenate([data.qpos, _finger_to_target(self.mj_model, data), data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the fingertip touches the target."""
        mj_model = self.mj_model
        radii = float(
            mj_model.geom_size[mj_model.geom("target").id, 0]
            + mj_model.geom_size[mj_model.geom("finger").id, 0]
        )
        return tolerance(_common.norm(_finger_to_target(mj_model, next_data)), (0, radii))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
