"""HalfCheetah: run a planar cheetah, ported from
``gymnasium/envs/mujoco/half_cheetah_v5.py`` and ``half_cheetah_v4.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.gymnasium import _common
from mjnax.env.gymnasium._common import V4_ENGINE, Data, GymnasiumEnv, Solver


@dataclasses.dataclass(frozen=True)
class HalfCheetah:
    """Run forward with a planar cheetah; ``gymnasium/HalfCheetah-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/HalfCheetah-v5"
    xml: ClassVar[str] = "half_cheetah.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 5
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 0.1
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return _common.planar_obs(data, int(self.exclude_current_positions_from_observation), False)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _common.square_sum(
            act
        )

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HalfCheetahV4:
    """Run forward with a planar cheetah; ``gymnasium/HalfCheetah-v4``.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/HalfCheetah-v4"
    xml: ClassVar[str] = "half_cheetah.xml"
    frame_skip: ClassVar[int] = 5
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 0.1
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _common.build(self.name, self, _common.v4_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return _common.planar_obs(data, int(self.exclude_current_positions_from_observation), False)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _common.square_sum(
            act
        )

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
