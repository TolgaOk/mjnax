"""Pendulum: swing up and balance a pole, ported from ``dm_control.suite.pendulum``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance

#: Cosine of the angle from upright within which the reward is one, as dm_control computes it.
_COSINE_BOUND = float(np.cos(np.deg2rad(8)))


@dataclasses.dataclass(frozen=True)
class PendulumSwingup:
    """Swing up and balance a pole; ``dmc/PendulumSwingup``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/PendulumSwingup"
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("pendulum.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Pole at an angle drawn uniformly in [-pi, pi), at rest."""
        qpos = jrd.uniform(key, (phys.mj_model.nq,), minval=-jnp.pi, maxval=jnp.pi)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def obs(self, data: Data, /) -> jax.Array:
        """The pole's orientation (zz, xz) and angular velocity."""
        pole = self.mj_model.body("pole").id
        orientation = jnp.stack([data.xmat[pole, 2, 2], data.xmat[pole, 0, 2]])
        return jnp.concatenate([orientation, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the pole is within eight degrees of upright."""
        pole = self.mj_model.body("pole").id
        return tolerance(next_data.xmat[pole, 2, 2], (_COSINE_BOUND, 1))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
