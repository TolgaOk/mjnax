"""Finger: spin or turn a hinged body with a finger, ported from
``mujoco_playground/_src/dm_control_suite/finger.py``."""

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


def _xz(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Horizontal and vertical position of a sensor relative to the spinner."""
    xz = jnp.array([0, 2])
    return _common.sensor(mj_model, data, name)[xz] - _common.sensor(mj_model, data, "spinner")[xz]


def _target_distance(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Signed distance from the tip to the target surface; negative inside."""
    to_target = _xz(mj_model, data, "target") - _xz(mj_model, data, "tip")
    return jnp.linalg.norm(to_target) - mj_model.site("target").size[0]


class _Finger:
    """Spin the hinged body, or turn its tip into a target of ``target_radius``."""

    target_radius: ClassVar[float | None]
    backend: Backend[Data]
    ctrl_dt: float
    sim_dt: float
    episode_length: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Spin hides the target and tip and damps the hinge; Turn sizes the target."""
        spec = specs.MjSpec.from_string(_common.text("finger.xml"), _common.assets())
        target = next(site for site in spec.sites if site.name == "target")
        if self.target_radius is None:
            target.rgba[3] = 0
            next(site for site in spec.sites if site.name == "tip").rgba[3] = 0
            next(joint for joint in spec.joints if joint.name == "hinge").damping[0] = 0.03
        else:
            target.size[0] = self.target_radius
        return _common.compile_spec(spec, self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random finger and hinge angles; Turn also places the target on the hinge circle.

        Both finger joints and the hinge are drawn from the same key, as in Playground.
        """
        mj_model = phys.mj_model
        turn = self.target_radius is not None
        _, key1, *key2 = jrd.split(key, 3 if turn else 2)
        lowers, uppers = mj_model.jnt_range[:2, 0], mj_model.jnt_range[:2, 1]
        qpos = jnp.zeros(mj_model.nq)
        qpos = qpos.at[:2].set(jrd.uniform(key1, (2,), minval=lowers, maxval=uppers))
        qpos = qpos.at[2].set(jrd.uniform(key1, minval=-jnp.pi, maxval=jnp.pi))
        data = _common.init(phys, qpos)
        if not turn:
            return data
        target_angle = jrd.uniform(key2[0], minval=-jnp.pi, maxval=jnp.pi)
        hinge = mj_model.joint("hinge").id
        radius = mj_model.geom("cap1").size.sum()
        target_x = data.xanchor[hinge, 0] + radius * jnp.sin(target_angle)
        target_z = data.xanchor[hinge, 2] + radius * jnp.cos(target_angle)
        mocap = mj_model.body("target").mocapid[0]
        mocap_pos = data.mocap_pos.at[mocap, 0].set(target_x)
        return phys.replace(data, mocap_pos=mocap_pos.at[mocap, 2].set(target_z))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Bounded positions, velocities, log touch; Turn adds the target and its distance."""
        mj_model = self.mj_model
        position = jnp.concatenate(
            [
                _common.sensor(mj_model, data, "proximal"),
                _common.sensor(mj_model, data, "distal"),
                _xz(mj_model, data, "tip"),
            ]
        )
        touch = jnp.log1p(
            jnp.hstack(
                [
                    _common.sensor(mj_model, data, "touchtop"),
                    _common.sensor(mj_model, data, "touchbottom"),
                ]
            )
        )
        if self.target_radius is None:
            return jnp.concatenate([position, data.qvel, touch])
        return jnp.concatenate(
            [
                position,
                data.qvel,
                touch,
                _xz(mj_model, data, "target"),
                _target_distance(mj_model, data).reshape(1),
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Spin: hinge velocity at most -15; Turn: tip inside the target."""
        mj_model = self.mj_model
        if self.target_radius is None:
            return (_common.sensor(mj_model, next_data, "hinge_velocity")[0] <= -15.0).astype(float)
        return (_target_distance(mj_model, next_data) <= 0.0).astype(float)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)


@dataclasses.dataclass(frozen=True)
class FingerSpin(_Finger):
    """Spin a hinged body with a two-link finger; ``playground/FingerSpin``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FingerSpin"
    target_radius: ClassVar[float | None] = None
    backend: Backend[Data] = _common.warp(naconmax=25_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class FingerTurnEasy(_Finger):
    """Turn a hinged body's tip into a large target; ``playground/FingerTurnEasy``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FingerTurnEasy"
    target_radius: ClassVar[float | None] = 0.07
    backend: Backend[Data] = _common.warp(naconmax=25_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH


@dataclasses.dataclass(frozen=True)
class FingerTurnHard(_Finger):
    """Turn a hinged body's tip into a small target; ``playground/FingerTurnHard``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FingerTurnHard"
    target_radius: ClassVar[float | None] = 0.03
    backend: Backend[Data] = _common.warp(naconmax=25_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _common.EPISODE_LENGTH
