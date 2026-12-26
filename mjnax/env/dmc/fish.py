"""Fish: stay upright or swim to a target, ported from ``dm_control.suite.fish``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance

#: Joints of the tail and fins, whose angles are observed and drawn at reset.
_JOINTS = (
    "tail1",
    "tail_twist",
    "tail2",
    "finright_roll",
    "finright_pitch",
    "finleft_roll",
    "finleft_pitch",
)


def _addresses(mj_model: structs.MjModel, kind: str) -> jax.Array:
    """Position or velocity addresses of the tail and fin joints."""
    table = mj_model.jnt_qposadr if kind == "qpos" else mj_model.jnt_dofadr
    return jnp.asarray([int(table[mj_model.joint(name).id]) for name in _JOINTS])


def _pose(mj_model: structs.MjModel, key: jax.Array) -> jax.Array:
    """A root orientation uniform on the unit sphere and tail and fin angles in ±0.2."""
    kq, kj = jrd.split(key)
    root = int(mj_model.jnt_qposadr[mj_model.joint("root").id])
    quat = jrd.normal(kq, (4,))
    qpos = jnp.asarray(mj_model.qpos0).at[root + 3 : root + 7].set(quat / _common.norm(quat))
    angles = jrd.uniform(kj, (len(_JOINTS),), minval=-0.2, maxval=0.2)
    return qpos.at[_addresses(mj_model, "qpos")].set(angles)


def _upright(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The vertical component of the torso's z axis."""
    return data.xmat[mj_model.body("torso").id, 2, 2]


def _mouth_to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The target relative to the mouth, in the mouth's frame."""
    mouth = mj_model.geom("mouth").id
    return jnp.dot(data.mocap_pos[0] - data.geom_xpos[mouth], data.geom_xmat[mouth])


@dataclasses.dataclass(frozen=True)
class FishUpright:
    """Keep a swimming fish upright; ``dmc/FishUpright``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/FishUpright"
    control_timestep: ClassVar[float | None] = 0.04
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 40

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("fish.xml", mocap=("target",))

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """A random orientation and random tail and fin angles, at rest."""
        return phys.init(_pose(phys.mj_model, key), jnp.zeros(phys.mj_model.nv))

    def obs(self, data: Data, /) -> jax.Array:
        """Tail and fin angles, uprightness, and velocities."""
        angles = data.qpos[_addresses(self.mj_model, "qpos")]
        return jnp.concatenate([angles, _upright(self.mj_model, data)[None], data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Tolerance of uprightness, one only when upright."""
        return tolerance(_upright(self.mj_model, next_data), bounds=(1, 1), margin=1)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class FishSwim:
    """Swim a fish to a target with its mouth; ``dmc/FishSwim``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/FishSwim"
    control_timestep: ClassVar[float | None] = 0.04
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 40

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, with the target in a mocap body."""
        return _common.compile_xml("fish.xml", mocap=("target",))

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """A random orientation, tail and fin angles, and target position, at rest."""
        kp, kx, ky, kz = jrd.split(key, 4)
        data = phys.init(_pose(phys.mj_model, kp), jnp.zeros(phys.mj_model.nv))
        target = jnp.stack(
            [
                jrd.uniform(kx, (), minval=-0.4, maxval=0.4),
                jrd.uniform(ky, (), minval=-0.4, maxval=0.4),
                jrd.uniform(kz, (), minval=0.1, maxval=0.3),
            ]
        )
        return phys.replace(data, mocap_pos=target[None])

    def obs(self, data: Data, /) -> jax.Array:
        """Tail and fin angles, uprightness, the target from the mouth, and velocities."""
        angles = data.qpos[_addresses(self.mj_model, "qpos")]
        upright = _upright(self.mj_model, data)[None]
        target = _mouth_to_target(self.mj_model, data)
        return jnp.concatenate([angles, upright, target, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Mostly reaching the target with the mouth, partly staying upright."""
        mj_model = self.mj_model
        radii = float(
            mj_model.geom_size[mj_model.geom("mouth").id, 0]
            + mj_model.geom_size[mj_model.geom("target").id, 0]
        )
        distance = _common.norm(_mouth_to_target(mj_model, next_data))
        in_target = tolerance(distance, bounds=(0, radii), margin=2 * radii)
        is_upright = 0.5 * (_upright(mj_model, next_data) + 1)
        return (7 * in_target + is_upright) / 8

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
