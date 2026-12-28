"""Finger: spin a hinged body with a finger, ported from ``dm_control.suite.finger``.

In ``turn_easy`` and ``turn_hard``, dm_control moves the target site each episode by
writing the model; here it sits in a mocap body."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _functions as functions
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics

#: Hinge speed above which the spinner counts as spinning.
_SPIN_VELOCITY = 15.0


def _spin_damping(spec: specs.MjSpec) -> None:
    """The hinge damping that Spin sets each episode."""
    spec.joint("hinge").damping[0] = 0.03


def _target_size(spec: specs.MjSpec, size: float) -> None:
    """The target radius that Turn sets each episode."""
    spec.site("target").size[0] = size


def _xz(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """The x and z readings of a position sensor."""
    return _common.sensor(mj_model, data, name)[jnp.asarray([0, 2])]


def _target_position(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The target relative to the spinner in the x-z plane, as dm_control's target sensor
    reads it: the target site's world position, which ``mocap_pos`` holds."""
    return data.mocap_pos[0, jnp.asarray([0, 2])] - _xz(mj_model, data, "spinner")


def _turn_obs(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Spin's observation, the target's position, and the tip's distance to the target."""
    tip = _xz(mj_model, data, "tip") - _xz(mj_model, data, "spinner")
    target = _target_position(mj_model, data)
    radius = mj_model.site_size[mj_model.site("target").id, 0]
    distance = _common.norm(target - tip) - radius
    return jnp.concatenate([_obs(mj_model, data), target, distance[None]])


def _turn_reset(phys: Physics[Data], key: jax.Array) -> Data:
    """The target at a random angle on the circle of the spinner's tip, and joint angles
    drawn by dm_control's joint randomizer until nothing touches."""
    mj_model = phys.mj_model
    kt, kq = jrd.split(key)
    start = _common.collision_free(phys, kq, _randomized(mj_model))
    angle = jrd.uniform(kt, (), minval=-jnp.pi, maxval=jnp.pi)
    hinge = _hinge_anchor(mj_model)
    radius = float(mj_model.geom_size[mj_model.geom("cap1").id].sum())
    target = start.mocap_pos.at[0, 0].set(hinge[0] + radius * jnp.sin(angle))
    target = target.at[0, 2].set(hinge[2] + radius * jnp.cos(angle))
    return _common.init(phys, start._replace(mocap_pos=target))


def _randomized(
    mj_model: structs.MjModel,
) -> Callable[[jax.Array, _common.Start], _common.Start]:
    """An attempt that draws the joint angles with dm_control's joint randomizer."""
    return lambda key, start: start._replace(qpos=_common.limited_and_rotational(key, mj_model))


def _hinge_anchor(mj_model: structs.MjModel) -> np.ndarray:
    """World position of the spinner's hinge, which no joint moves."""
    mj_data = structs.MjData(mj_model)
    functions.mj_kinematics(mj_model, mj_data)
    return np.array(mj_data.xanchor[mj_model.joint("hinge").id])


def _obs(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Joint angles and the tip relative to the spinner, velocities, and log1p touches."""

    def readings(*names: str) -> jax.Array:
        return jnp.concatenate([_common.sensor(mj_model, data, name) for name in names])

    tip = _xz(mj_model, data, "tip") - _xz(mj_model, data, "spinner")
    position = jnp.concatenate([readings("proximal", "distal"), tip])
    velocity = readings("proximal_velocity", "distal_velocity", "hinge_velocity")
    return jnp.concatenate([position, velocity, jnp.log1p(readings("touchtop", "touchbottom"))])


@dataclasses.dataclass(frozen=True)
class FingerSpin:
    """Spin a hinged body with a two-link finger; ``dmc/FingerSpin``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/FingerSpin"
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the hinge damping that Spin sets each episode."""
        return _common.compile_xml("finger.xml", mocap=("target",), edit=_spin_damping)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint angles drawn by dm_control's joint randomizer until nothing touches."""
        return _common.init(phys, _common.collision_free(phys, key, _randomized(phys.mj_model)))

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angles, the tip's position, velocities, and touches."""
        return _obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the spinner turns faster than 15 in the negative direction."""
        hinge = _common.sensor(self.mj_model, next_data, "hinge_velocity")[0]
        return (hinge <= -_SPIN_VELOCITY).astype(hinge.dtype)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class FingerTurnEasy:
    """Turn a hinged body to a large target; ``dmc/FingerTurnEasy``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/FingerTurnEasy"
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the target in a mocap body and of the task's size."""
        return _common.compile_xml(
            "finger.xml", mocap=("target",), edit=functools.partial(_target_size, size=0.07)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """The target on the tip's circle and joint angles at which nothing touches."""
        return _turn_reset(phys, key)

    def obs(self, data: Data, /) -> jax.Array:
        """Spin's observation, the target's position, and the distance to it."""
        return _turn_obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the tip is inside the target."""
        mj_model = self.mj_model
        tip = _xz(mj_model, next_data, "tip") - _xz(mj_model, next_data, "spinner")
        radius = mj_model.site_size[mj_model.site("target").id, 0]
        distance = _common.norm(_target_position(mj_model, next_data) - tip) - radius
        return (distance <= 0).astype(distance.dtype)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class FingerTurnHard:
    """Turn a hinged body to a small target; ``dmc/FingerTurnHard``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/FingerTurnHard"
    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 20

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the target in a mocap body and of the task's size."""
        return _common.compile_xml(
            "finger.xml", mocap=("target",), edit=functools.partial(_target_size, size=0.03)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """The target on the tip's circle and joint angles at which nothing touches."""
        return _turn_reset(phys, key)

    def obs(self, data: Data, /) -> jax.Array:
        """Spin's observation, the target's position, and the distance to it."""
        return _turn_obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the tip is inside the target."""
        mj_model = self.mj_model
        tip = _xz(mj_model, next_data, "tip") - _xz(mj_model, next_data, "spinner")
        radius = mj_model.site_size[mj_model.site("target").id, 0]
        distance = _common.norm(_target_position(mj_model, next_data) - tip) - radius
        return (distance <= 0).astype(distance.dtype)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
