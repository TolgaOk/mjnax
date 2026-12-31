"""Ant: walk a four-legged robot, ported from
``gymnasium/envs/mujoco/ant_v5.py`` and ``ant_v4.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Backend, Physics
from mjnax.env.gymnasium import _common
from mjnax.env.gymnasium._common import V4_ENGINE, Data, GymnasiumEnv, Solver


@dataclasses.dataclass(frozen=True)
class Ant:
    """Walk forward with a four-legged robot; ``gymnasium/Ant-v5``.

    Only the ``Mujoco`` backend is supported: both MJX implementations resolve the
    capsule-plane contacts inside the geom margin differently from C MuJoCo, which
    changes velocities after a single step.

    Attributes:
        backend: Physics backend constructor.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        contact_cost_weight: Weight of the squared clipped contact force cost.
        healthy_reward: Reward per step while healthy.
        main_body: Body index or name whose position defines forward progress.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Closed bounds of the torso height.
        contact_force_range: Clipping range of the contact forces.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
        include_cfrc_ext_in_observation: Append the clipped contact forces.
    """

    name: ClassVar[str] = "gymnasium/Ant-v5"
    xml: ClassVar[str] = "ant.xml"
    backend: Backend[Data] = physics.Mujoco
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 5
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 0.5
    contact_cost_weight: float = 5e-4
    healthy_reward: float = 1.0
    main_body: int | str = 1
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (0.2, 1.0)
    contact_force_range: tuple[float, float] = (-1.0, 1.0)
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True
    include_cfrc_ext_in_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend.

        Raises:
            ValueError: If the backend is not ``Mujoco``.
        """
        phys = _common.make_physics(self, contact_forces=True)
        if not isinstance(phys, physics.Mujoco):
            raise ValueError(
                f"{self.name} does not support the {type(phys).__name__} backend: MJX "
                "capsule-plane contacts differ from C MuJoCo within the geom margin"
            )
        return _common.build(self.name, self, phys, 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def contact_forces(self, data: Data) -> jax.Array:
        """External body forces clipped to ``contact_force_range``."""
        return jnp.clip(data.cfrc_ext, *self.contact_force_range)

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, and optionally the clipped contact forces."""
        parts = [data.qpos[2 * self.exclude_current_positions_from_observation :], data.qvel]
        if self.include_cfrc_ext_in_observation:
            parts.append(self.contact_forces(data)[1:].ravel())
        return jnp.concatenate(parts)

    def healthy(self, data: Data) -> jax.Array:
        """Whether the state is finite and the height lies inside its closed range."""
        state = jnp.concatenate([data.qpos, data.qvel])
        z = data.qpos[2]
        low, high = self.healthy_z_range
        return jnp.all(jnp.isfinite(state)) & (low <= z) & (z <= high)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity and health bonus minus control and contact costs."""
        body = self.mj_model.body(self.main_body).id
        x_velocity = (next_data.xpos[body, 0] - data.xpos[body, 0]) / self.dt
        rewards = x_velocity * self.forward_reward_weight + self.healthy(next_data) * (
            self.healthy_reward
        )
        ctrl_cost = self.ctrl_cost_weight * _common.square_sum(act)
        contact_cost = self.contact_cost_weight * _common.square_sum(self.contact_forces(next_data))
        return rewards - (ctrl_cost + contact_cost)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class AntV4:
    """Walk forward with a four-legged robot; ``gymnasium/Ant-v4``.

    Unlike v5, contact forces enter neither the observation nor the reward unless
    ``use_contact_forces`` is set, and then for every body including the world; the
    health bonus is also paid on unhealthy steps when they terminate.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
        ctrl_cost_weight: Weight of the squared action cost.
        use_contact_forces: Append the clipped contact forces and pay their cost.
        contact_cost_weight: Weight of the squared clipped contact force cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Closed bounds of the torso height.
        contact_force_range: Clipping range of the contact forces.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
    """

    name: ClassVar[str] = "gymnasium/Ant-v4"
    xml: ClassVar[str] = "ant.xml"
    frame_skip: ClassVar[int] = 5
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"
    ctrl_cost_weight: float = 0.5
    use_contact_forces: bool = False
    contact_cost_weight: float = 5e-4
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (0.2, 1.0)
    contact_force_range: tuple[float, float] = (-1.0, 1.0)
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
        phys = _common.v4_physics(self, contact_forces=self.use_contact_forces)
        return _common.build(self.name, self, phys, 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def contact_forces(self, data: Data) -> jax.Array:
        """External body forces clipped to ``contact_force_range``."""
        return jnp.clip(data.cfrc_ext, *self.contact_force_range)

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, and optionally the clipped contact forces."""
        parts = [data.qpos[2 * self.exclude_current_positions_from_observation :], data.qvel]
        if self.use_contact_forces:
            parts.append(self.contact_forces(data).ravel())
        return jnp.concatenate(parts)

    def healthy(self, data: Data) -> jax.Array:
        """Whether the state is finite and the height lies inside its closed range."""
        state = jnp.concatenate([data.qpos, data.qvel])
        z = data.qpos[2]
        low, high = self.healthy_z_range
        return jnp.all(jnp.isfinite(state)) & (low <= z) & (z <= high)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Torso velocity and health bonus minus the control and optional contact costs."""
        torso = self.mj_model.body("torso").id
        x_velocity = (next_data.xpos[torso, 0] - data.xpos[torso, 0]) / self.dt
        rewards = x_velocity + _common.v4_health_bonus(self, self.healthy(next_data))
        costs = self.ctrl_cost_weight * _common.square_sum(act)
        if self.use_contact_forces:
            costs += self.contact_cost_weight * _common.square_sum(self.contact_forces(next_data))
        return rewards - costs

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy
