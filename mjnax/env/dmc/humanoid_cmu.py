"""CMU humanoid: stand, walk, or run, ported from ``dm_control.suite.humanoid_CMU``."""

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

#: Head height above which standing counts fully.
_STAND_HEIGHT = 1.4


def _extremities(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Hands and feet relative to the thorax, in the thorax's frame."""
    thorax = mj_model.body("thorax").id
    frame, origin = data.xmat[thorax], data.xpos[thorax]
    positions = []
    for side in ("l", "r"):
        for limb in ("hand", "foot"):
            v = data.xpos[mj_model.body(side + limb).id] - origin
            positions.append(jnp.dot(v, frame))
    return jnp.concatenate(positions)


class _HumanoidCMU:
    """The CMU humanoid's task: stand up, then move at ``move_speed``, or stay put if zero."""

    move_speed: ClassVar[float]
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data]
    time_limit: float

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("humanoid_CMU.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joints drawn by dm_control's joint randomizer until nothing touches."""
        mj_model = phys.mj_model

        def attempt(k: jax.Array, start: _common.Start) -> _common.Start:
            return start._replace(qpos=_common.limited_and_rotational(k, mj_model))

        return _common.init(phys, _common.collision_free(phys, key, attempt))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angles, head height, extremities, the thorax's vertical axis, centre of mass
        velocity, and velocities."""
        mj_model = self.mj_model
        thorax, head = mj_model.body("thorax").id, mj_model.body("head").id
        return jnp.concatenate(
            [
                data.qpos[7:],
                data.xpos[head, 2:],
                _extremities(mj_model, data),
                data.xmat[thorax, 2],
                _common.sensor(mj_model, data, "thorax_subtreelinvel"),
                data.qvel,
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Standing tall and upright with small controls, times not moving or moving fast."""
        mj_model = self.mj_model
        thorax, head = mj_model.body("thorax").id, mj_model.body("head").id
        standing = tolerance(
            next_data.xpos[head, 2], bounds=(_STAND_HEIGHT, float("inf")), margin=_STAND_HEIGHT / 4
        )
        upright = tolerance(
            next_data.xmat[thorax, 2, 1],
            bounds=(0.9, float("inf")),
            sigmoid="linear",
            margin=1.9,
            value_at_margin=0,
        )
        control = tolerance(next_data.ctrl, margin=1, value_at_margin=0, sigmoid="quadratic")
        small_control = (4 + control.mean()) / 5
        horizontal = _common.sensor(mj_model, next_data, "thorax_subtreelinvel")[:2]
        if self.move_speed == 0:
            dont_move = tolerance(horizontal, margin=2).mean()
            return small_control * standing * upright * dont_move
        move = tolerance(
            _common.norm(horizontal),
            bounds=(self.move_speed, float("inf")),
            margin=self.move_speed,
            value_at_margin=0,
            sigmoid="linear",
        )
        return small_control * standing * upright * (5 * move + 1) / 6

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HumanoidCMUStand(_HumanoidCMU):
    """Stand the CMU humanoid up; ``dmc/HumanoidCMUStand``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidCMUStand"
    move_speed: ClassVar[float] = 0
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20


@dataclasses.dataclass(frozen=True)
class HumanoidCMUWalk(_HumanoidCMU):
    """Walk the CMU humanoid at 1 or faster; ``dmc/HumanoidCMUWalk``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidCMUWalk"
    move_speed: ClassVar[float] = 1
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20


@dataclasses.dataclass(frozen=True)
class HumanoidCMURun(_HumanoidCMU):
    """Run the CMU humanoid at 10 or faster; ``dmc/HumanoidCMURun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/HumanoidCMURun"
    move_speed: ClassVar[float] = 10
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20
