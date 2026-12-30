"""Walker: stand, walk, or run a planar walker, ported from ``dm_control.suite.walker``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance


class _Walker:
    """Stand tall and upright, moving at ``move_speed`` unless it is zero."""

    move_speed: ClassVar[float]
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data]
    time_limit: float

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("walker.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint angles drawn by dm_control's joint randomizer, at rest."""
        qpos = _common.limited_and_rotational(key, phys.mj_model)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def obs(self, data: Data, /) -> jax.Array:
        """Body orientations, torso height, and velocities."""
        torso = self.mj_model.body("torso").id
        orientations = jnp.stack([data.xmat[1:, 0, 0], data.xmat[1:, 0, 2]], axis=-1).reshape(-1)
        return jnp.concatenate([orientations, data.xpos[torso, 2:], data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing tall and upright, times moving at ``move_speed`` unless it is zero."""
        torso = self.mj_model.body("torso").id
        standing = tolerance(next_data.xpos[torso, 2], bounds=(1.2, float("inf")), margin=1.2 / 2)
        upright = (1 + next_data.xmat[torso, 2, 2]) / 2
        stand_reward = (3 * standing + upright) / 4
        if self.move_speed == 0:
            return stand_reward
        move_reward = tolerance(
            _common.sensor(self.mj_model, next_data, "torso_subtreelinvel")[0],
            bounds=(self.move_speed, float("inf")),
            margin=self.move_speed / 2,
            value_at_margin=0.5,
            sigmoid="linear",
        )
        return stand_reward * (5 * move_reward + 1) / 6

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class WalkerStand(_Walker):
    """Stand a planar walker up; ``dmc/WalkerStand``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/WalkerStand"
    move_speed: ClassVar[float] = 0
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25


@dataclasses.dataclass(frozen=True)
class WalkerWalk(_Walker):
    """Walk a planar walker forward at 1 m/s; ``dmc/WalkerWalk``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/WalkerWalk"
    move_speed: ClassVar[float] = 1
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25


@dataclasses.dataclass(frozen=True)
class WalkerRun(_Walker):
    """Run a planar walker forward at 8 m/s; ``dmc/WalkerRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/WalkerRun"
    move_speed: ClassVar[float] = 8
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25
