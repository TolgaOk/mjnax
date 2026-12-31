"""Reacher: reach a target with a two-link arm, ported from
``mujoco_playground/_src/dm_control_suite/reacher.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.playground import _common
from mjnax.env.playground._common import Data, PlaygroundEnv
from mjnax.env.rewards import tolerance


def _to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Planar vector from the finger to the target."""
    target, finger = mj_model.geom("target").id, mj_model.geom("finger").id
    return data.geom_xpos[target, :2] - data.geom_xpos[finger, :2]


class _Reacher:
    """Reach a target of radius ``target_size`` with the finger."""

    target_size: ClassVar[float]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with the target sized for the self."""
        spec = specs.MjSpec.from_string(_common.text("reacher.xml"), _common.assets())
        spec.body("target").first_geom().size[0] = self.target_size
        return _common.compile_spec(spec, self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random arm angles and a target in an annulus around the base."""
        mj_model = phys.mj_model
        _, key1, key2, key3, key4 = jrd.split(key, 5)
        shoulder = mj_model.joint("shoulder").id
        wrist = mj_model.joint("wrist").id
        qpos = jnp.zeros(mj_model.nq)
        qpos = qpos.at[mj_model.jnt_qposadr[shoulder]].set(
            jrd.uniform(key1, (), minval=-jnp.pi, maxval=jnp.pi)
        )
        qpos = qpos.at[mj_model.jnt_qposadr[wrist]].set(
            jrd.uniform(
                key2, (), minval=mj_model.jnt_range[wrist, 0], maxval=mj_model.jnt_range[wrist, 1]
            )
        )
        data = _common.init(phys, qpos)
        angle = jrd.uniform(key3, ()) * 2 * jnp.pi
        radius = jrd.uniform(key4, (), minval=0.05, maxval=0.2)
        xy = radius * jnp.array([jnp.sin(angle), jnp.cos(angle)])
        mocap = mj_model.body("target").mocapid[0]
        return phys.replace(data, mocap_pos=data.mocap_pos.at[mocap, :2].set(xy))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, finger-to-target vector, and velocities."""
        return jnp.concatenate([data.qpos, _to_target(self.mj_model, data), data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the finger touches the target."""
        mj_model = self.mj_model
        radii = mj_model.geom_size[
            [mj_model.geom("target").id, mj_model.geom("finger").id], 0
        ].sum()
        return tolerance(jnp.linalg.norm(_to_target(mj_model, next_data)), (0, radii))

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class ReacherEasy(_Reacher):
    """Reach a large target with a two-link arm; ``playground/ReacherEasy``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/ReacherEasy"
    target_size: ClassVar[float] = 0.05
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class ReacherHard(_Reacher):
    """Reach a small target with a two-link arm; ``playground/ReacherHard``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/ReacherHard"
    target_size: ClassVar[float] = 0.015
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH
