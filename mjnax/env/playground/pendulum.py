"""Pendulum: swing up a pendulum, ported from
``mujoco_playground/_src/dm_control_suite/pendulum.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.playground import _common
from mjnax.env.playground._common import Data, PlaygroundEnv
from mjnax.env.rewards import tolerance


@dataclasses.dataclass(frozen=True)
class PendulumSwingup:
    """Swing a pendulum up and hold it; ``playground/PendulumSwingup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/PendulumSwingup"
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("pendulum.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Hinge angle drawn uniformly from ``[0, pi]``."""
        mj_model = phys.mj_model
        _, key1 = jrd.split(key)
        qpos = jnp.zeros(mj_model.nq)
        hinge = mj_model.jnt_qposadr[mj_model.joint("hinge").id]
        return _common.init(phys, qpos.at[hinge].set(jrd.uniform(key1) * jnp.pi))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)

    def obs(self, data: Data, /) -> jax.Array:
        """Pole orientation and angular velocity."""
        mj_model = self.mj_model
        pole = mj_model.body("pole").id
        velocity = data.qvel[mj_model.jnt_dofadr[mj_model.joint("hinge").id]]
        orientation = jnp.array([data.xmat[pole, 0, 2], data.xmat[pole, 2, 2]])
        return jnp.concatenate([orientation, velocity.reshape(1)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the pole is within 8 degrees of upright."""
        vertical = next_data.xmat[self.mj_model.body("pole").id, 2, 2]
        return tolerance(vertical, (np.cos(np.deg2rad(8)), 1))
