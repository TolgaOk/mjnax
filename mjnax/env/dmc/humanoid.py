"""Humanoid: stand, walk, or run a 3D humanoid, ported from ``dm_control.suite.humanoid``."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance

#: Head height above which standing counts fully.
_STAND_HEIGHT = 1.4


def _extremities(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Hands and feet relative to the torso, in the torso's frame.

    A dot product, as dm_control's: XLA's and numpy's sum it alike, with fused multiply-adds.
    """
    torso = mj_model.body("torso").id
    frame, origin = data.xmat[torso], data.xpos[torso]
    positions = []
    for side in ("left_", "right_"):
        for limb in ("hand", "foot"):
            v = data.xpos[mj_model.body(side + limb).id] - origin
            positions.append(jnp.dot(v, frame))
    return jnp.concatenate(positions)


def _obs(mj_model: structs.MjModel, data: Data, pure_state: bool) -> jax.Array:
    """The state, or joint angles, head height, extremities, torso's vertical axis, centre
    of mass velocity, and velocities."""
    if pure_state:
        return jnp.concatenate([data.qpos, data.qvel])
    torso, head = mj_model.body("torso").id, mj_model.body("head").id
    return jnp.concatenate(
        [
            data.qpos[7:],
            data.xpos[head, 2:],
            _extremities(mj_model, data),
            data.xmat[torso, 2],
            _common.sensor(mj_model, data, "torso_subtreelinvel"),
            data.qvel,
        ]
    )


def _reward(mj_model: structs.MjModel, data: Data, move_speed: float) -> jax.Array:
    """Standing tall and upright with small controls, times not moving or moving fast."""
    torso, head = mj_model.body("torso").id, mj_model.body("head").id
    standing = tolerance(
        data.xpos[head, 2], bounds=(_STAND_HEIGHT, float("inf")), margin=_STAND_HEIGHT / 4
    )
    upright = tolerance(
        data.xmat[torso, 2, 2],
        bounds=(0.9, float("inf")),
        sigmoid="linear",
        margin=1.9,
        value_at_margin=0,
    )
    control = tolerance(data.ctrl, margin=1, value_at_margin=0, sigmoid="quadratic").mean()
    small_control = (4 + control) / 5
    horizontal = _common.sensor(mj_model, data, "torso_subtreelinvel")[:2]
    if move_speed == 0:
        dont_move = tolerance(horizontal, margin=2).mean()
        return small_control * standing * upright * dont_move
    move = tolerance(
        jnp.linalg.norm(horizontal),
        bounds=(move_speed, float("inf")),
        margin=move_speed,
        value_at_margin=0,
        sigmoid="linear",
    )
    return small_control * standing * upright * (5 * move + 1) / 6


def _randomized(
    mj_model: structs.MjModel,
) -> Callable[[jax.Array, _common.Start], _common.Start]:
    """An attempt that draws the joint angles with dm_control's joint randomizer."""
    return lambda key, start: start._replace(qpos=_common.limited_and_rotational(key, mj_model))


@dataclasses.dataclass(frozen=True)
class HumanoidStand:
    """Stand a humanoid up; ``dmc/HumanoidStand``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidStand"
    move_speed: ClassVar[float] = 0
    pure_state: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("humanoid.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer until nothing touches."""
        return _common.init(phys, _common.collision_free(phys, key, _randomized(phys.mj_model)))

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _obs(self.mj_model, data, self.pure_state)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing upright with small controls, times not moving or moving fast."""
        return _reward(self.mj_model, next_data, self.move_speed)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HumanoidWalk:
    """Walk a humanoid forward; ``dmc/HumanoidWalk``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidWalk"
    move_speed: ClassVar[float] = 1
    pure_state: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("humanoid.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer until nothing touches."""
        return _common.init(phys, _common.collision_free(phys, key, _randomized(phys.mj_model)))

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _obs(self.mj_model, data, self.pure_state)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing upright with small controls, times not moving or moving fast."""
        return _reward(self.mj_model, next_data, self.move_speed)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HumanoidRun:
    """Run a humanoid forward; ``dmc/HumanoidRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidRun"
    move_speed: ClassVar[float] = 10
    pure_state: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("humanoid.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer until nothing touches."""
        return _common.init(phys, _common.collision_free(phys, key, _randomized(phys.mj_model)))

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _obs(self.mj_model, data, self.pure_state)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing upright with small controls, times not moving or moving fast."""
        return _reward(self.mj_model, next_data, self.move_speed)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HumanoidRunPureState:
    """Run a humanoid forward, observing the state; ``dmc/HumanoidRunPureState``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidRunPureState"
    move_speed: ClassVar[float] = 10
    pure_state: ClassVar[bool] = True
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("humanoid.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer until nothing touches."""
        return _common.init(phys, _common.collision_free(phys, key, _randomized(phys.mj_model)))

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _obs(self.mj_model, data, self.pure_state)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing upright with small controls, times not moving or moving fast."""
        return _reward(self.mj_model, next_data, self.move_speed)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
