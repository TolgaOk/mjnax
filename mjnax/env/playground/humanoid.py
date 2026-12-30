"""Humanoid: stand, walk, or run a 3D humanoid, ported from
``mujoco_playground/_src/dm_control_suite/humanoid.py``."""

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


class _Humanoid:
    """Stand tall and upright, moving at ``move_speed`` unless it is zero."""

    move_speed: ClassVar[float]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("humanoid.xml"), self.sim_dt)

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

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angles, head height, extremities, torso orientation, and velocities."""
        mj_model = self.mj_model
        torso, head = mj_model.body("torso").id, mj_model.body("head").id
        limbs = jnp.array(
            [
                mj_model.body(side + limb).id
                for side in ("left_", "right_")
                for limb in ("hand", "foot")
            ]
        )
        extremities = (data.xpos[limbs] - data.xpos[torso]) @ data.xmat[torso]
        return jnp.concatenate(
            [
                data.qpos[7:],
                data.xpos[head, -1].reshape(1),
                extremities.ravel(),
                data.xmat[torso, 2],
                _common.sensor(mj_model, data, "torso_subtreelinvel"),
                data.qvel,
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing upright times moving at the target speed times small control."""
        mj_model = self.mj_model
        standing = tolerance(
            next_data.xpos[mj_model.body("head").id, -1], bounds=(1.4, float("inf")), margin=1.4 / 4
        )
        upright = tolerance(
            next_data.xmat[mj_model.body("torso").id, 2, 2],
            bounds=(0.9, float("inf")),
            sigmoid="linear",
            margin=1.9,
            value_at_margin=0,
        )
        stand_reward = standing * upright
        small_control = (4 + _common.small_control(act)) / 5
        velocity = _common.sensor(mj_model, next_data, "torso_subtreelinvel")[:2]
        if self.move_speed == 0.0:
            move_reward = tolerance(velocity, margin=2).mean()
        else:
            move = tolerance(
                jnp.linalg.norm(velocity),
                bounds=(self.move_speed, float("inf")),
                margin=self.move_speed,
                value_at_margin=0,
                sigmoid="linear",
            )
            move_reward = (5 * move + 1) / 6
        return stand_reward * move_reward * small_control

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HumanoidRun(_Humanoid):
    """Run a humanoid at 10 m/s; ``playground/HumanoidRun``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HumanoidRun"
    move_speed: ClassVar[float] = 10.0
    backend: Backend[Data] = _common.warp(naconmax=200_000, njmax=250)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class HumanoidStand(_Humanoid):
    """Stand a humanoid still; ``playground/HumanoidStand``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HumanoidStand"
    move_speed: ClassVar[float] = 0.0
    backend: Backend[Data] = _common.warp(naconmax=200_000, njmax=250)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class HumanoidWalk(_Humanoid):
    """Walk a humanoid at 1 m/s; ``playground/HumanoidWalk``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HumanoidWalk"
    move_speed: ClassVar[float] = 1.0
    backend: Backend[Data] = _common.warp(naconmax=200_000, njmax=250)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH
