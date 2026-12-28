"""Acrobot: swing up and balance a two-link pendulum, ported from ``dm_control.suite.acrobot``."""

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


def _reset(phys: Physics[Data], key: jax.Array) -> Data:
    """Shoulder and elbow at angles drawn uniformly in [-pi, pi), at rest."""
    mj_model = phys.mj_model
    adr = [int(mj_model.jnt_qposadr[mj_model.joint(name).id]) for name in ("shoulder", "elbow")]
    angles = jrd.uniform(key, (2,), minval=-jnp.pi, maxval=jnp.pi)
    qpos = jnp.asarray(mj_model.qpos0).at[jnp.asarray(adr)].set(angles)
    return phys.init(qpos, jnp.zeros(mj_model.nv))


def _obs(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Horizontal (xz) then vertical (zz) components of both arms' z axes, and velocities."""
    arms = jnp.asarray([mj_model.body(name).id for name in ("upper_arm", "lower_arm")])
    return jnp.concatenate([data.xmat[arms, 0, 2], data.xmat[arms, 2, 2], data.qvel])


def _reward(mj_model: structs.MjModel, data: Data, sparse: bool) -> jax.Array:
    """Tolerance of the tip's distance to the target, within the target's radius."""
    target, tip = mj_model.site("target").id, mj_model.site("tip").id
    distance = jnp.linalg.norm(data.site_xpos[target] - data.site_xpos[tip])
    radius = float(mj_model.site_size[target, 0])
    return tolerance(distance, bounds=(0, radius), margin=0 if sparse else 1)


@dataclasses.dataclass(frozen=True)
class AcrobotSwingup:
    """Swing up an acrobot with a smooth reward; ``dmc/AcrobotSwingup``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/AcrobotSwingup"
    sparse: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("acrobot.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Shoulder and elbow at angles drawn uniformly in [-pi, pi), at rest."""
        return _reset(phys, key)

    def obs(self, data: Data, /) -> jax.Array:
        """The arms' orientations and the velocities."""
        return _obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Tolerance of the tip's distance to the target."""
        return _reward(self.mj_model, next_data, self.sparse)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class AcrobotSwingupSparse:
    """Swing up an acrobot with a sparse reward; ``dmc/AcrobotSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/AcrobotSwingupSparse"
    sparse: ClassVar[bool] = True
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _common.compile_xml("acrobot.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Shoulder and elbow at angles drawn uniformly in [-pi, pi), at rest."""
        return _reset(phys, key)

    def obs(self, data: Data, /) -> jax.Array:
        """The arms' orientations and the velocities."""
        return _obs(self.mj_model, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Tolerance of the tip's distance to the target."""
        return _reward(self.mj_model, next_data, self.sparse)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
