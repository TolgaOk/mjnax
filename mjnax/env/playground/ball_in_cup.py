"""Ball in cup: swing a ball on a string into a cup, ported from
``mujoco_playground/_src/dm_control_suite/ball_in_cup.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.playground import _common
from mjnax.env.playground._common import Data, PlaygroundEnv


@dataclasses.dataclass(frozen=True)
class BallInCup:
    """Swing a ball on a string into a cup; ``playground/BallInCup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/BallInCup"
    backend: Backend[Data] = _common.warp(naconmax=10_000, njmax=25)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.002
    episode_length: int = _common.EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("ball_in_cup.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """The model's reference pose; Playground does not randomize it."""
        return _common.init(phys, jnp.asarray(phys.mj_model.qpos0))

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
        """One while the ball is inside the cup."""
        mj_model = self.mj_model
        target_id = mj_model.site("target").id
        target_size = mj_model.site_size[target_id, [0, 2]]
        ball_size = mj_model.geom_size[mj_model.geom("ball").id, 0]
        target = next_data.site_xpos[target_id, [0, 2]]
        ball = next_data.xpos[mj_model.body("ball").id, [0, 2]]
        inside = jnp.where(jnp.abs(target - ball) < target_size - ball_size, 1.0, 0.0)
        return jnp.prod(inside, axis=-1)
