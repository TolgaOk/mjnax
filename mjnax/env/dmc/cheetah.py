"""Cheetah: run a planar cheetah forward, ported from ``dm_control.suite.cheetah``."""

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


@dataclasses.dataclass(frozen=True)
class CheetahRun:
    """Run a planar cheetah forward; ``dmc/CheetahRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CheetahRun"
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("cheetah.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Limited joints drawn uniformly, then 200 settling steps with the clock reset."""
        mj_model = phys.mj_model
        limited = jnp.asarray(mj_model.jnt_limited, jnp.bool_)
        drawn = jrd.uniform(
            key,
            (mj_model.njnt,),
            minval=mj_model.jnt_range[:, 0],
            maxval=mj_model.jnt_range[:, 1],
        )
        qpos = jnp.where(limited, drawn, jnp.asarray(mj_model.qpos0))
        data = phys.step(phys.init(qpos, jnp.zeros(mj_model.nv)), jnp.zeros(mj_model.nu), 200)
        return phys.replace(data, time=jnp.asarray(0.0))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without the horizontal one, and velocities."""
        return jnp.concatenate([data.qpos[1:], data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Linear tolerance of the forward speed above 10."""
        speed = _common.sensor(self.mj_model, next_data, "torso_subtreelinvel")[0]
        return tolerance(
            speed, bounds=(10, float("inf")), margin=10, value_at_margin=0, sigmoid="linear"
        )

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
