"""Humanoid: walk a 3D humanoid or stand it up, ported from ``humanoid_v5.py``,
``humanoid_v4.py``, ``humanoidstandup_v5.py``, and ``humanoidstandup_v4.py`` in
``gymnasium/envs/mujoco``."""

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


def _obs(task: Humanoid | HumanoidStandup, data: Data) -> jax.Array:
    """Positions, velocities, and the enabled body quantities, skipping the world body."""
    parts = [data.qpos[2 * task.exclude_current_positions_from_observation :], data.qvel]
    if task.include_cinert_in_observation:
        parts.append(data.cinert[1:].ravel())
    if task.include_cvel_in_observation:
        parts.append(data.cvel[1:].ravel())
    if task.include_qfrc_actuator_in_observation:
        parts.append(data.qfrc_actuator[6:])
    if task.include_cfrc_ext_in_observation:
        parts.append(data.cfrc_ext[1:].ravel())
    return jnp.concatenate(parts)


@dataclasses.dataclass(frozen=True)
class Humanoid:
    """Walk forward with a three-dimensional humanoid; ``gymnasium/Humanoid-v5``.

    The model requests the PGS solver, which only the ``Mujoco`` backend implements;
    set ``solver`` to ``"newton"`` or ``"cg"`` for the MJX backends.

    Attributes:
        backend: Physics backend constructor.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the center-of-mass velocity reward.
        ctrl_cost_weight: Weight of the squared control cost.
        contact_cost_weight: Weight of the squared contact force cost.
        contact_cost_range: Clipping range of the contact cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Open bounds of the torso height.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
        include_cinert_in_observation: Append body inertias.
        include_cvel_in_observation: Append body velocities.
        include_qfrc_actuator_in_observation: Append actuator forces of the joints.
        include_cfrc_ext_in_observation: Append external body forces.
    """

    name: ClassVar[str] = "gymnasium/Humanoid-v5"
    xml: ClassVar[str] = "humanoid.xml"
    backend: Backend[Data] = physics.Mujoco
    engine: str | None = None
    solver: Solver = "pgs"
    frame_skip: int = 5
    forward_reward_weight: float = 1.25
    ctrl_cost_weight: float = 0.1
    contact_cost_weight: float = 5e-7
    contact_cost_range: tuple[float, float] = (-float("inf"), 10.0)
    healthy_reward: float = 5.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (1.0, 2.0)
    reset_noise_scale: float = 1e-2
    exclude_current_positions_from_observation: bool = True
    include_cinert_in_observation: bool = True
    include_cvel_in_observation: bool = True
    include_qfrc_actuator_in_observation: bool = True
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
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return _obs(self, data)

    def mass_center(self, data: Data) -> jax.Array:
        """Horizontal position of the center of mass."""
        mass = jnp.asarray(self.mj_model.body_mass)
        return (mass @ data.xipos / jnp.sum(mass))[:2]

    def healthy(self, data: Data) -> jax.Array:
        """Whether the torso height lies inside its range."""
        return _common.within(data.qpos[2], self.healthy_z_range)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Center-of-mass velocity and health bonus minus control and contact costs."""
        x_velocity = (self.mass_center(next_data)[0] - self.mass_center(data)[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        ctrl_cost = self.ctrl_cost_weight * _common.square_sum(next_data.ctrl)
        contact_cost = jnp.clip(
            self.contact_cost_weight * _common.square_sum(next_data.cfrc_ext),
            *self.contact_cost_range,
        )
        return rewards - (ctrl_cost + contact_cost)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class HumanoidStandup:
    """Stand up from lying down with a humanoid; ``gymnasium/HumanoidStandup-v5``.

    The height reward divides by the physics timestep, and ``uph_cost_weight`` is
    unused, as in Gymnasium v5. The model requests the PGS solver, which only the
    ``Mujoco`` backend implements; set ``solver`` to ``"newton"`` or ``"cg"`` for the
    MJX backends.

    Attributes:
        backend: Physics backend constructor.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        uph_cost_weight: Unused, as in Gymnasium v5.
        ctrl_cost_weight: Weight of the squared control cost.
        impact_cost_weight: Weight of the squared contact force cost.
        impact_cost_range: Clipping range of the contact cost.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
        include_cinert_in_observation: Append body inertias.
        include_cvel_in_observation: Append body velocities.
        include_qfrc_actuator_in_observation: Append actuator forces of the joints.
        include_cfrc_ext_in_observation: Append external body forces.
    """

    name: ClassVar[str] = "gymnasium/HumanoidStandup-v5"
    xml: ClassVar[str] = "humanoidstandup.xml"
    backend: Backend[Data] = physics.Mujoco
    engine: str | None = None
    solver: Solver = "pgs"
    frame_skip: int = 5
    uph_cost_weight: float = 1.0
    ctrl_cost_weight: float = 0.1
    impact_cost_weight: float = 5e-7
    impact_cost_range: tuple[float, float] = (-float("inf"), 10.0)
    reset_noise_scale: float = 1e-2
    exclude_current_positions_from_observation: bool = True
    include_cinert_in_observation: bool = True
    include_cvel_in_observation: bool = True
    include_qfrc_actuator_in_observation: bool = True
    include_cfrc_ext_in_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return _obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Torso height rate plus one, minus control and impact costs."""
        uph_cost = (next_data.qpos[2] - 0) / float(self.mj_model.opt.timestep)
        quad_ctrl_cost = self.ctrl_cost_weight * _common.square_sum(next_data.ctrl)
        quad_impact_cost = jnp.clip(
            self.impact_cost_weight * _common.square_sum(next_data.cfrc_ext),
            *self.impact_cost_range,
        )
        return uph_cost - quad_ctrl_cost - quad_impact_cost + 1

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def _v4_obs(data: Data, skip: int) -> jax.Array:
    """Positions without the first ``skip`` entries, velocities, and all body quantities."""
    return jnp.concatenate(
        [
            data.qpos[skip:],
            data.qvel,
            data.cinert.ravel(),
            data.cvel.ravel(),
            data.qfrc_actuator,
            data.cfrc_ext.ravel(),
        ]
    )


@dataclasses.dataclass(frozen=True)
class HumanoidV4:
    """Walk forward with a three-dimensional humanoid; ``gymnasium/Humanoid-v4``.

    Unlike v5, the observation keeps the world body and the actuator forces of the free
    joint, there is no contact cost, and the health bonus is also paid on unhealthy
    steps when they terminate.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
        forward_reward_weight: Weight of the center-of-mass velocity reward.
        ctrl_cost_weight: Weight of the squared control cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Open bounds of the torso height.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
    """

    name: ClassVar[str] = "gymnasium/Humanoid-v4"
    xml: ClassVar[str] = "humanoid.xml"
    frame_skip: ClassVar[int] = 5
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "pgs"
    forward_reward_weight: float = 1.25
    ctrl_cost_weight: float = 0.1
    healthy_reward: float = 5.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (1.0, 2.0)
    reset_noise_scale: float = 1e-2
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
        return _common.build(self.name, self, _common.v4_physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return _v4_obs(data, 2 * self.exclude_current_positions_from_observation)

    def mass_center(self, data: Data) -> jax.Array:
        """Horizontal position of the center of mass."""
        mass = jnp.asarray(self.mj_model.body_mass)
        return (mass @ data.xipos / jnp.sum(mass))[:2]

    def healthy(self, data: Data) -> jax.Array:
        """Whether the torso height lies inside its range."""
        return _common.within(data.qpos[2], self.healthy_z_range)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Center-of-mass velocity and health bonus minus the control cost."""
        x_velocity = (self.mass_center(next_data)[0] - self.mass_center(data)[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + _common.v4_health_bonus(
            self, self.healthy(next_data)
        )
        return rewards - self.ctrl_cost_weight * _common.square_sum(next_data.ctrl)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class HumanoidStandupV4:
    """Stand up from lying down with a humanoid; ``gymnasium/HumanoidStandup-v4``.

    Unlike v5, the observation keeps the world body and the actuator forces of the free
    joint, and nothing is configurable.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/HumanoidStandup-v4"
    xml: ClassVar[str] = "humanoidstandup.xml"
    frame_skip: ClassVar[int] = 5
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "pgs"

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _common.build(self.name, self, _common.v4_physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly by ``1e-2``."""
        return _common.noisy_reset(key, phys, 1e-2, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without ``x`` and ``y``, velocities, inertias, body velocities, forces."""
        return _v4_obs(data, 2)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Torso height rate plus one, minus control and impact costs."""
        uph_cost = (next_data.qpos[2] - 0) / float(self.mj_model.opt.timestep)
        quad_ctrl_cost = 0.1 * _common.square_sum(next_data.ctrl)
        quad_impact_cost = jnp.minimum(5e-7 * _common.square_sum(next_data.cfrc_ext), 10)
        return uph_cost - quad_ctrl_cost - quad_impact_cost + 1

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
