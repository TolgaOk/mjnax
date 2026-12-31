"""Walker: stand, walk, or run a planar walker, ported from
``mujoco_playground/_src/dm_control_suite/walker.py``."""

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


class _Walker:
    """Stand tall and upright, moving at ``move_speed`` unless it is zero."""

    move_speed: ClassVar[float]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("walker.xml"), self.sim_dt)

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
        """Body orientations, torso height, and velocities."""
        torso = self.mj_model.body("torso").id
        orientations = data.xmat[1:, [0, 0], [0, 2]].ravel()
        return jnp.concatenate([orientations, data.xmat[torso, 2, 2].reshape(1), data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing tall and upright, times moving at the target speed when moving."""
        mj_model = self.mj_model
        torso = mj_model.body("torso").id
        standing = tolerance(next_data.xpos[torso, -1], bounds=(1.2, float("inf")), margin=1.2 / 2)
        upright = (1 + next_data.xmat[torso, 2, 2]) / 2
        stand_reward = (3 * standing + upright) / 4
        if self.move_speed == 0.0:
            return stand_reward
        move_reward = tolerance(
            _common.sensor(mj_model, next_data, "torso_subtreelinvel")[0],
            bounds=(self.move_speed, float("inf")),
            margin=self.move_speed / 2,
            value_at_margin=0.5,
            sigmoid="linear",
        )
        return stand_reward * (5 * move_reward + 1) / 6

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class WalkerRun(_Walker):
    """Run a planar walker at 8 m/s; ``playground/WalkerRun``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/WalkerRun"
    move_speed: ClassVar[float] = 8
    backend: Backend[Data] = _common.warp(naconmax=50_000, njmax=100)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.0025
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class WalkerStand(_Walker):
    """Stand a planar walker up; ``playground/WalkerStand``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/WalkerStand"
    move_speed: ClassVar[float] = 0.0
    backend: Backend[Data] = _common.warp(naconmax=50_000, njmax=100)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.0025
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class WalkerWalk(_Walker):
    """Walk a planar walker at 1 m/s; ``playground/WalkerWalk``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/WalkerWalk"
    move_speed: ClassVar[float] = 1
    backend: Backend[Data] = _common.warp(naconmax=50_000, njmax=100)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.0025
    episode_length: int = _common.EPISODE_LENGTH
