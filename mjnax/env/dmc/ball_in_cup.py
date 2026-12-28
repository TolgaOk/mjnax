"""Ball in cup: swing a ball into a cup, ported from ``dm_control.suite.ball_in_cup``."""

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


def _reset(phys: Physics[Data], key: jax.Array) -> Data:
    """The ball at a random position over the cup at which nothing touches, at rest."""
    mj_model = phys.mj_model
    x, z = (int(mj_model.jnt_qposadr[mj_model.joint(name).id]) for name in ("ball_x", "ball_z"))

    def attempt(key: jax.Array, start: _common.Start) -> _common.Start:
        kx, kz = jrd.split(key)
        qpos = start.qpos.at[x].set(jrd.uniform(kx, (), minval=-0.2, maxval=0.2))
        return start._replace(qpos=qpos.at[z].set(jrd.uniform(kz, (), minval=0.2, maxval=0.5)))

    return _common.init(phys, _common.collision_free(phys, key, attempt))


def _in_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """One while the ball is inside the target region of the cup, else zero."""
    target, ball = mj_model.site("target").id, mj_model.body("ball").id
    xz = jnp.asarray([0, 2])
    ball_to_target = jnp.abs(data.site_xpos[target, xz] - data.xpos[ball, xz])
    bound = mj_model.site_size[target, [0, 2]] - mj_model.geom_size[mj_model.geom("ball").id, 0]
    return jnp.all(ball_to_target < jnp.asarray(bound)).astype(ball_to_target.dtype)


@dataclasses.dataclass(frozen=True)
class BallInCupCatch:
    """Swing a ball on a string into a cup; ``dmc/BallInCupCatch``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/BallInCupCatch"
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("ball_in_cup.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """The ball at a random position over the cup at which nothing touches."""
        return _reset(phys, key)

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the ball is in the cup."""
        return _in_target(self.mj_model, next_data)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
