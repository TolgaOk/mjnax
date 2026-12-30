"""Acrobot: swing up and balance a two-link pendulum, ported from
``mujoco_playground/_src/dm_control_suite/acrobot.py``."""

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


class _Acrobot:
    """Bring the tip to the target above, with a smooth or a ``sparse`` reward."""

    sparse: ClassVar[bool]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("acrobot.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Both joint angles drawn uniformly from ``[-pi, pi]``."""
        _, key1 = jrd.split(key, 2)
        qpos = jrd.uniform(key1, (phys.mj_model.nq,), minval=-jnp.pi, maxval=jnp.pi)
        return _common.init(phys, qpos)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Horizontal and vertical components of both arms' z-axes, and velocities."""
        arms = [self.mj_model.body("upper_arm").id, self.mj_model.body("lower_arm").id]
        return jnp.concatenate(
            [jnp.concatenate([data.xmat[arms, 0, 2], data.xmat[arms, 2, 2]]), data.qvel]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Tolerance of the tip's distance to the target."""
        mj_model = self.mj_model
        target, tip = mj_model.site("target").id, mj_model.site("tip").id
        distance = jnp.linalg.norm(next_data.site_xpos[target] - next_data.site_xpos[tip])
        margin = 0.0 if self.sparse else 1.0
        return tolerance(distance, bounds=(0.0, mj_model.site_size[target, 0]), margin=margin)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class AcrobotSwingup(_Acrobot):
    """Swing the acrobot's tip up to the target with a smooth reward; ``playground/AcrobotSwingup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/AcrobotSwingup"
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class AcrobotSwingupSparse(_Acrobot):
    """Swing the acrobot's tip up to the target with a sparse reward; ``playground/AcrobotSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/AcrobotSwingupSparse"
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH
