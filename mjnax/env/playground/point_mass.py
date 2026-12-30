"""Point mass: move a point mass to a target, ported from
``mujoco_playground/_src/dm_control_suite/point_mass.py``."""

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
class PointMass:
    """Move a point mass to the target; ``playground/PointMass``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/PointMass"
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=5)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.02
    episode_length: int = _common.EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("point_mass.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Positions drawn uniformly within the joint limits."""
        mj_model = phys.mj_model
        _, key1 = jrd.split(key, 2)
        low, high = mj_model.jnt_range[:, 0], mj_model.jnt_range[:, 1]
        return _common.init(phys, jrd.uniform(key1, (mj_model.nq,), minval=low, maxval=high))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Being at the target times small control."""
        mj_model = self.mj_model
        target, mass = mj_model.geom("target").id, mj_model.geom("pointmass").id
        target_size = mj_model.geom_size[target, 0]
        near_target = tolerance(
            jnp.linalg.norm(next_data.geom_xpos[target] - next_data.geom_xpos[mass]),
            bounds=(0, target_size),
            margin=target_size,
        )
        return near_target * ((_common.small_control(act) + 4) / 5)
