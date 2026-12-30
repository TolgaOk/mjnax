"""Cartpole: balance or swing up a pole on a cart, ported from
``mujoco_playground/_src/dm_control_suite/cartpole.py``."""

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


class _Cartpole:
    """Balance a pole on a cart, or first ``swing_up``, with a smooth or a ``sparse``
    reward."""

    swing_up: ClassVar[bool]
    sparse: ClassVar[bool]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("cartpole.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Pole near down for swing-up or near up for balance, with small velocities."""
        mj_model = phys.mj_model
        nq = mj_model.nq
        slider = mj_model.jnt_qposadr[mj_model.joint("slider").id]
        qpos = jnp.zeros(nq)
        if self.swing_up:
            _, key1, key2, key3 = jrd.split(key, 4)
            hinge = mj_model.jnt_qposadr[mj_model.joint("hinge_1").id]
            qpos = qpos.at[slider].set(0.01 * jrd.normal(key1))
            qpos = qpos.at[hinge].set(jnp.pi + 0.01 * jrd.normal(key2))
            qpos = qpos.at[2:].set(0.1 * jrd.uniform(key3, (nq - 2,)))
        else:
            key1, key2 = jrd.split(key, 2)
            qpos = qpos.at[slider].set(jrd.uniform(key1, (), minval=-0.1, maxval=0.1))
            qpos = qpos.at[1:].set(jrd.uniform(key2, (nq - 1,), minval=-0.034, maxval=0.034))
        _, key1 = jrd.split(key, 2)
        qvel = 0.01 * jrd.normal(key1, (mj_model.nv,))
        return phys.init(qpos, qvel)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Cart position, pole angle cosines and sines, and velocities."""
        slider = self.mj_model.jnt_qposadr[self.mj_model.joint("slider").id]
        return jnp.concatenate(
            [data.qpos[slider].reshape(1), data.xmat[2:, 2, 2], data.xmat[2:, 0, 2], data.qvel]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Upright, centered, small control and velocity; or both in bounds when sparse."""
        cart_position = next_data.qpos[self.mj_model.jnt_qposadr[self.mj_model.joint("slider").id]]
        pole_angle_cos = next_data.xmat[2, 2, 2]
        if self.sparse:
            cart_in_bounds = tolerance(cart_position, (-0.25, 0.25))
            angle_in_bounds = tolerance(pole_angle_cos, (0.995, 1)).prod()
            return cart_in_bounds * angle_in_bounds
        upright = (pole_angle_cos + 1) / 2
        centered = (1 + tolerance(cart_position, margin=2)) / 2
        small_control = tolerance(act[0], margin=1, value_at_margin=0, sigmoid="quadratic")
        small_control = (4 + small_control) / 5
        small_velocity = (1 + tolerance(next_data.qvel[1:], margin=5).min()) / 2
        return upright * centered * small_control * small_velocity

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class CartpoleBalance(_Cartpole):
    """Balance an upright pole on a cart with a smooth reward; ``playground/CartpoleBalance``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleBalance"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class CartpoleBalanceSparse(_Cartpole):
    """Balance an upright pole on a cart with a sparse reward; ``playground/CartpoleBalanceSparse``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleBalanceSparse"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class CartpoleSwingup(_Cartpole):
    """Swing a hanging pole up on a cart with a smooth reward; ``playground/CartpoleSwingup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleSwingup"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class CartpoleSwingupSparse(_Cartpole):
    """Swing a hanging pole up on a cart with a sparse reward; ``playground/CartpoleSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleSwingupSparse"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _common.EPISODE_LENGTH
