"""Hopper: stand or hop a planar one-legged robot, ported from
``mujoco_playground/_src/dm_control_suite/hopper.py``."""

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
from mjnax.env.rewards import tolerance


class _Hopper:
    """Stand tall, and hop forward if ``hopping``."""

    hopping: ClassVar[bool]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("hopper.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random root angle and joint angles within their limits."""
        return _common.init(phys, _common.joint_reset(key, phys.mj_model))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without the horizontal one, velocities, and log touch of toe and heel."""
        mj_model = self.mj_model
        touch = jnp.hstack(
            [
                _common.sensor(mj_model, data, "touch_toe"),
                _common.sensor(mj_model, data, "touch_heel"),
            ]
        )
        return jnp.concatenate([data.qpos[1:], data.qvel, jnp.log1p(touch)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing tall times hopping forward, or times small control when standing."""
        mj_model = self.mj_model
        torso, foot = mj_model.body("torso").id, mj_model.body("foot").id
        height = next_data.xipos[torso, -1] - next_data.xipos[foot, -1]
        standing = tolerance(height, (0.6, 2))
        if not self.hopping:
            return standing * ((_common.small_control(act) + 4) / 5)
        hopping = tolerance(
            _common.sensor(mj_model, next_data, "torso_subtreelinvel")[0],
            bounds=(2.0, float("inf")),
            margin=2.0 / 2,
            value_at_margin=0.5,
            sigmoid="linear",
        )
        return standing * hopping

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HopperHop(_Hopper):
    """Hop a planar one-legged body forward; ``playground/HopperHop``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HopperHop"
    hopping: ClassVar[bool] = True
    backend: Backend[Data] = _common.warp(naconmax=50_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class HopperStand(_Hopper):
    """Stand a planar one-legged body up; ``playground/HopperStand``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HopperStand"
    hopping: ClassVar[bool] = False
    backend: Backend[Data] = _common.warp(naconmax=50_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH
