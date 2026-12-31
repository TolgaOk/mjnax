"""Hopper: hop a planar one-legged robot, ported from
``gymnasium/envs/mujoco/hopper_v5.py`` and ``hopper_v4.py``."""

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
class Hopper:
    """Hop forward with a one-legged planar robot; ``gymnasium/Hopper-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_state_range: Open bounds of every state entry after the first two.
        healthy_z_range: Open bounds of the torso height.
        healthy_angle_range: Open bounds of the torso angle.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/Hopper-v5"
    xml: ClassVar[str] = "hopper.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 4
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-3
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_state_range: tuple[float, float] = (-100.0, 100.0)
    healthy_z_range: tuple[float, float] = (0.7, float("inf"))
    healthy_angle_range: tuple[float, float] = (-0.2, 0.2)
    reset_noise_scale: float = 5e-3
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
        """Perturb positions and velocities uniformly."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities clipped to ``[-10, 10]``."""
        return _common.planar_obs(data, int(self.exclude_current_positions_from_observation), True)

    def healthy(self, data: Data) -> jax.Array:
        """Whether the state, height, and angle lie inside their ranges."""
        state = jnp.concatenate([data.qpos, data.qvel])[2:]
        return (
            _common.within(state, self.healthy_state_range)
            & _common.within(data.qpos[1], self.healthy_z_range)
            & _common.within(data.qpos[2], self.healthy_angle_range)
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity and health bonus minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        return rewards - self.ctrl_cost_weight * _common.square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class HopperV4:
    """Hop forward with a one-legged planar robot; ``gymnasium/Hopper-v4``.

    Unlike v5, the health bonus is also paid on unhealthy steps when they terminate.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_state_range: Open bounds of every state entry after the first two.
        healthy_z_range: Open bounds of the torso height.
        healthy_angle_range: Open bounds of the torso angle.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/Hopper-v4"
    xml: ClassVar[str] = "hopper.xml"
    frame_skip: ClassVar[int] = 4
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-3
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_state_range: tuple[float, float] = (-100.0, 100.0)
    healthy_z_range: tuple[float, float] = (0.7, float("inf"))
    healthy_angle_range: tuple[float, float] = (-0.2, 0.2)
    reset_noise_scale: float = 5e-3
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
        """Perturb positions and velocities uniformly."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities clipped to ``[-10, 10]``."""
        return _common.planar_obs(data, int(self.exclude_current_positions_from_observation), True)

    def healthy(self, data: Data) -> jax.Array:
        """Whether the state, height, and angle lie inside their ranges."""
        state = jnp.concatenate([data.qpos, data.qvel])[2:]
        return (
            _common.within(state, self.healthy_state_range)
            & _common.within(data.qpos[1], self.healthy_z_range)
            & _common.within(data.qpos[2], self.healthy_angle_range)
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity and health bonus minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + _common.v4_health_bonus(
            self, self.healthy(next_data)
        )
        return rewards - self.ctrl_cost_weight * _common.square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy
