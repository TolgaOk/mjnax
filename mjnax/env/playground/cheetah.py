"""Cheetah: run a planar cheetah, ported from
``mujoco_playground/_src/dm_control_suite/cheetah.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.playground import _common
from mjnax.env.playground._common import Data, PlaygroundEnv
from mjnax.env.rewards import tolerance


@dataclasses.dataclass(frozen=True)
class CheetahRun:
    """Run a planar cheetah forward; ``playground/CheetahRun``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CheetahRun"
    backend: Backend[Data] = _common.warp(naconmax=100_000, njmax=100)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("cheetah.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Limited joints drawn uniformly, then 200 settling steps with the clock reset."""
        mj_model = phys.mj_model
        _, key1 = jrd.split(key, 2)
        qpos = jnp.zeros(mj_model.nq)
        qpos = qpos.at[3:].set(
            jrd.uniform(
                key1,
                (mj_model.nq - 3,),
                minval=mj_model.jnt_range[3:, 0],
                maxval=mj_model.jnt_range[3:, 1],
            )
        )
        data = phys.step(_common.init(phys, qpos), jnp.zeros(mj_model.nu), 200)
        return phys.replace(data, time=jnp.asarray(0.0))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without the horizontal one, and velocities."""
        return jnp.concatenate([data.qpos[1:], data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Linear tolerance of the forward speed above 10."""
        speed = _common.sensor(self.mj_model, next_data, "torso_subtreelinvel")[0]
        return tolerance(
            speed, bounds=(10, float("inf")), margin=10, value_at_margin=0, sigmoid="linear"
        )
