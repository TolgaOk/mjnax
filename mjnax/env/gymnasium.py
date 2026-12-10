"""Gymnasium MuJoCo v5 tasks, ported from Gymnasium 1.4.0.

Each task reproduces the observation, reward, termination, and reset distribution
of ``gymnasium/envs/mujoco/<task>_v5.py`` on the unmodified v5 models. Recipe fields
carry the keyword arguments of the Gymnasium constructor under the same names, plus
the physics backend and the constraint solver. On the ``Mujoco`` backend the tasks
match Gymnasium to floating-point rounding; resets match in distribution.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _enums as enums
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Backend, Box, Env, Physics, Spec, Task

_ASSETS = Path(__file__).parents[1] / "assets" / "gymnasium"
_SOLVERS = {
    "pgs": enums.mjtSolver.mjSOL_PGS,
    "cg": enums.mjtSolver.mjSOL_CG,
    "newton": enums.mjtSolver.mjSOL_NEWTON,
}

type Data = physics.Data[Any]
type GymnasiumEnv = Env[Data, jax.Array, jax.Array]
type Solver = Literal["pgs", "cg", "newton"]


def _load(xml: str, solver: Solver) -> structs.MjModel:
    """Load a v5 model with its constraint solver set."""
    mj_model = physics.load(_ASSETS / xml)
    mj_model.opt.solver = _SOLVERS[solver]
    return mj_model


def _build(
    name: str,
    mj_model: structs.MjModel,
    task: Task[Data, jax.Array, jax.Array],
    backend: Backend[Data],
    contact_forces: bool,
    max_eps_len: int,
) -> GymnasiumEnv:
    """Compose a backend and a task, deriving the observation shape from the task."""
    phys = backend(mj_model, contact_forces=contact_forces)
    obs = jax.eval_shape(
        lambda: task.obs(phys.init(jnp.asarray(mj_model.qpos0), jnp.zeros(mj_model.nv)))
    )
    ctrlrange = mj_model.actuator_ctrlrange
    spec = Spec(
        name=name,
        obs=Box(shape=obs.shape),
        act=Box(shape=(mj_model.nu,), low=ctrlrange[:, 0].copy(), high=ctrlrange[:, 1].copy()),
        dt=float(mj_model.opt.timestep) * task.frame_skip,
        max_eps_len=max_eps_len,
    )
    return Env(spec=spec, physics=phys, task=task)


def _noisy_reset(key: jax.Array, phys: Physics[Data], scale: float, normal_qvel: bool) -> Data:
    """Perturb the reference pose uniformly and the zero velocity uniformly or normally."""
    key_pos, key_vel = jrd.split(key)
    nq, nv = phys.mj_model.nq, phys.mj_model.nv
    qpos = jnp.asarray(phys.mj_model.qpos0) + jrd.uniform(
        key_pos, (nq,), minval=-scale, maxval=scale
    )
    if normal_qvel:
        qvel = scale * jrd.normal(key_vel, (nv,))
    else:
        qvel = jrd.uniform(key_vel, (nv,), minval=-scale, maxval=scale)
    return phys.init(qpos, qvel)


def _square_sum(x: jax.Array) -> jax.Array:
    """Sum of squared entries."""
    return jnp.sum(jnp.square(x))


def _within(x: jax.Array, bounds: tuple[float, float]) -> jax.Array:
    """Whether every entry lies strictly inside ``bounds``."""
    return jnp.all((bounds[0] < x) & (x < bounds[1]))


def _planar_obs(data: Data, skip: int, clip_qvel: bool) -> jax.Array:
    """Positions without the first ``skip`` entries and optionally clipped velocities."""
    qvel = jnp.clip(data.qvel, -10, 10) if clip_qvel else data.qvel
    return jnp.concatenate([data.qpos[skip:], qvel])


@dataclasses.dataclass(frozen=True)
class Hopper:
    """Hop forward with a one-legged planar robot.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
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

    frame_skip: int
    timestep: float
    forward_reward_weight: float
    ctrl_cost_weight: float
    healthy_reward: float
    terminate_when_unhealthy: bool
    healthy_state_range: tuple[float, float]
    healthy_z_range: tuple[float, float]
    healthy_angle_range: tuple[float, float]
    reset_noise_scale: float
    exclude_current_positions_from_observation: bool

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities clipped to ``[-10, 10]``."""
        return _planar_obs(data, int(self.exclude_current_positions_from_observation), True)

    def healthy(self, data: Data) -> jax.Array:
        """Whether the state, height, and angle lie inside their ranges."""
        state = jnp.concatenate([data.qpos, data.qvel])[2:]
        return (
            _within(state, self.healthy_state_range)
            & _within(data.qpos[1], self.healthy_z_range)
            & _within(data.qpos[2], self.healthy_angle_range)
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity and health bonus minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / (self.timestep * self.frame_skip)
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        return rewards - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class Walker2d:
    """Walk forward with a two-legged planar robot.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Open bounds of the torso height.
        healthy_angle_range: Open bounds of the torso angle.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    frame_skip: int
    timestep: float
    forward_reward_weight: float
    ctrl_cost_weight: float
    healthy_reward: float
    terminate_when_unhealthy: bool
    healthy_z_range: tuple[float, float]
    healthy_angle_range: tuple[float, float]
    reset_noise_scale: float
    exclude_current_positions_from_observation: bool

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities clipped to ``[-10, 10]``."""
        return _planar_obs(data, int(self.exclude_current_positions_from_observation), True)

    def healthy(self, data: Data) -> jax.Array:
        """Whether the height and angle lie inside their ranges."""
        return _within(data.qpos[1], self.healthy_z_range) & _within(
            data.qpos[2], self.healthy_angle_range
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity and health bonus minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / (self.timestep * self.frame_skip)
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        return rewards - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class HalfCheetah:
    """Run forward with a planar cheetah.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    frame_skip: int
    timestep: float
    forward_reward_weight: float
    ctrl_cost_weight: float
    reset_noise_scale: float
    exclude_current_positions_from_observation: bool

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return _planar_obs(data, int(self.exclude_current_positions_from_observation), False)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / (self.timestep * self.frame_skip)
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class Swimmer:
    """Swim forward with a three-link robot in a viscous fluid.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
    """

    frame_skip: int
    timestep: float
    forward_reward_weight: float
    ctrl_cost_weight: float
    reset_noise_scale: float
    exclude_current_positions_from_observation: bool

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return _planar_obs(data, 2 * self.exclude_current_positions_from_observation, False)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity minus the control cost."""
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / (self.timestep * self.frame_skip)
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class Ant:
    """Walk forward with a four-legged robot.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        contact_cost_weight: Weight of the squared clipped contact force cost.
        healthy_reward: Reward per step while healthy.
        main_body: Body index whose position defines forward progress.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Closed bounds of the torso height.
        contact_force_range: Clipping range of the contact forces.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
        include_cfrc_ext_in_observation: Append the clipped contact forces.
    """

    frame_skip: int
    timestep: float
    forward_reward_weight: float
    ctrl_cost_weight: float
    contact_cost_weight: float
    healthy_reward: float
    main_body: int
    terminate_when_unhealthy: bool
    healthy_z_range: tuple[float, float]
    contact_force_range: tuple[float, float]
    reset_noise_scale: float
    exclude_current_positions_from_observation: bool
    include_cfrc_ext_in_observation: bool

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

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
        dt = self.timestep * self.frame_skip
        x_velocity = (next_data.xpos[self.main_body, 0] - data.xpos[self.main_body, 0]) / dt
        rewards = x_velocity * self.forward_reward_weight + self.healthy(next_data) * (
            self.healthy_reward
        )
        ctrl_cost = self.ctrl_cost_weight * _square_sum(act)
        contact_cost = self.contact_cost_weight * _square_sum(self.contact_forces(next_data))
        return rewards - (ctrl_cost + contact_cost)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class _HumanoidObs:
    """Observation of the humanoid tasks.

    Attributes:
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
        include_cinert_in_observation: Append body inertias.
        include_cvel_in_observation: Append body velocities.
        include_qfrc_actuator_in_observation: Append actuator forces of the joints.
        include_cfrc_ext_in_observation: Append external body forces.
    """

    exclude_current_positions_from_observation: bool
    include_cinert_in_observation: bool
    include_cvel_in_observation: bool
    include_qfrc_actuator_in_observation: bool
    include_cfrc_ext_in_observation: bool

    def __call__(self, data: Data) -> jax.Array:
        """Concatenate the enabled quantities, skipping the world body."""
        parts = [data.qpos[2 * self.exclude_current_positions_from_observation :], data.qvel]
        if self.include_cinert_in_observation:
            parts.append(data.cinert[1:].ravel())
        if self.include_cvel_in_observation:
            parts.append(data.cvel[1:].ravel())
        if self.include_qfrc_actuator_in_observation:
            parts.append(data.qfrc_actuator[6:])
        if self.include_cfrc_ext_in_observation:
            parts.append(data.cfrc_ext[1:].ravel())
        return jnp.concatenate(parts)


@dataclasses.dataclass(frozen=True)
class Humanoid:
    """Walk forward with a three-dimensional humanoid.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
        body_mass: Mass of every body, for the center of mass.
        forward_reward_weight: Weight of the center-of-mass velocity reward.
        ctrl_cost_weight: Weight of the squared control cost.
        contact_cost_weight: Weight of the squared contact force cost.
        contact_cost_range: Clipping range of the contact cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Open bounds of the torso height.
        reset_noise_scale: Half-width of the uniform reset noise.
        observation: Observed quantities.
    """

    frame_skip: int
    timestep: float
    body_mass: tuple[float, ...]
    forward_reward_weight: float
    ctrl_cost_weight: float
    contact_cost_weight: float
    contact_cost_range: tuple[float, float]
    healthy_reward: float
    terminate_when_unhealthy: bool
    healthy_z_range: tuple[float, float]
    reset_noise_scale: float
    observation: _HumanoidObs

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return self.observation(data)

    def mass_center(self, data: Data) -> jax.Array:
        """Horizontal position of the center of mass."""
        mass = jnp.asarray(self.body_mass)
        return (mass @ data.xipos / jnp.sum(mass))[:2]

    def healthy(self, data: Data) -> jax.Array:
        """Whether the torso height lies inside its range."""
        return _within(data.qpos[2], self.healthy_z_range)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Center-of-mass velocity and health bonus minus control and contact costs."""
        dt = self.timestep * self.frame_skip
        x_velocity = (self.mass_center(next_data)[0] - self.mass_center(data)[0]) / dt
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        ctrl_cost = self.ctrl_cost_weight * _square_sum(next_data.ctrl)
        contact_cost = jnp.clip(
            self.contact_cost_weight * _square_sum(next_data.cfrc_ext), *self.contact_cost_range
        )
        return rewards - (ctrl_cost + contact_cost)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class HumanoidStandup:
    """Stand up from lying down with a three-dimensional humanoid.

    The height reward divides by the physics timestep, and ``uph_cost_weight`` is
    unused, as in Gymnasium v5.

    Attributes:
        frame_skip: Physics steps per control step.
        timestep: Physics timestep.
        uph_cost_weight: Unused.
        ctrl_cost_weight: Weight of the squared control cost.
        impact_cost_weight: Weight of the squared contact force cost.
        impact_cost_range: Clipping range of the contact cost.
        reset_noise_scale: Half-width of the uniform reset noise.
        observation: Observed quantities.
    """

    frame_skip: int
    timestep: float
    uph_cost_weight: float
    ctrl_cost_weight: float
    impact_cost_weight: float
    impact_cost_range: tuple[float, float]
    reset_noise_scale: float
    observation: _HumanoidObs

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return self.observation(data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Torso height rate plus one, minus control and impact costs."""
        uph_cost = (next_data.qpos[2] - 0) / self.timestep
        quad_ctrl_cost = self.ctrl_cost_weight * _square_sum(next_data.ctrl)
        quad_impact_cost = jnp.clip(
            self.impact_cost_weight * _square_sum(next_data.cfrc_ext), *self.impact_cost_range
        )
        return uph_cost - quad_ctrl_cost - quad_impact_cost + 1

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class HopperRecipe:
    """Configuration of ``gymnasium/Hopper-v5``; fields follow ``HopperEnv``.

    Attributes:
        backend: Physics backend constructor.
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
    backend: Backend[Data] = physics.Mjx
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

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("hopper.xml", self.solver)
        task = Hopper(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            forward_reward_weight=self.forward_reward_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            healthy_reward=self.healthy_reward,
            terminate_when_unhealthy=self.terminate_when_unhealthy,
            healthy_state_range=self.healthy_state_range,
            healthy_z_range=self.healthy_z_range,
            healthy_angle_range=self.healthy_angle_range,
            reset_noise_scale=self.reset_noise_scale,
            exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
        )
        return _build(self.name, mj_model, task, self.backend, False, 1000)


@dataclasses.dataclass(frozen=True)
class Walker2dRecipe:
    """Configuration of ``gymnasium/Walker2d-v5``; fields follow ``Walker2dEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Open bounds of the torso height.
        healthy_angle_range: Open bounds of the torso angle.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/Walker2d-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 4
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-3
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (0.8, 2.0)
    healthy_angle_range: tuple[float, float] = (-1.0, 1.0)
    reset_noise_scale: float = 5e-3
    exclude_current_positions_from_observation: bool = True

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("walker2d_v5.xml", self.solver)
        task = Walker2d(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            forward_reward_weight=self.forward_reward_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            healthy_reward=self.healthy_reward,
            terminate_when_unhealthy=self.terminate_when_unhealthy,
            healthy_z_range=self.healthy_z_range,
            healthy_angle_range=self.healthy_angle_range,
            reset_noise_scale=self.reset_noise_scale,
            exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
        )
        return _build(self.name, mj_model, task, self.backend, False, 1000)


@dataclasses.dataclass(frozen=True)
class HalfCheetahRecipe:
    """Configuration of ``gymnasium/HalfCheetah-v5``; fields follow ``HalfCheetahEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/HalfCheetah-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 5
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 0.1
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("half_cheetah.xml", self.solver)
        task = HalfCheetah(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            forward_reward_weight=self.forward_reward_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            reset_noise_scale=self.reset_noise_scale,
            exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
        )
        return _build(self.name, mj_model, task, self.backend, False, 1000)


@dataclasses.dataclass(frozen=True)
class SwimmerRecipe:
    """Configuration of ``gymnasium/Swimmer-v5``; fields follow ``SwimmerEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
    """

    name: ClassVar[str] = "gymnasium/Swimmer-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 4
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-4
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("swimmer.xml", self.solver)
        task = Swimmer(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            forward_reward_weight=self.forward_reward_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            reset_noise_scale=self.reset_noise_scale,
            exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
        )
        return _build(self.name, mj_model, task, self.backend, False, 1000)


@dataclasses.dataclass(frozen=True)
class AntRecipe:
    """Configuration of ``gymnasium/Ant-v5``; fields follow ``AntEnv``.

    Attributes:
        backend: Physics backend constructor.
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
    backend: Backend[Data] = physics.Mjx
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

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("ant.xml", self.solver)
        task = Ant(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            forward_reward_weight=self.forward_reward_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            contact_cost_weight=self.contact_cost_weight,
            healthy_reward=self.healthy_reward,
            main_body=mj_model.body(self.main_body).id,
            terminate_when_unhealthy=self.terminate_when_unhealthy,
            healthy_z_range=self.healthy_z_range,
            contact_force_range=self.contact_force_range,
            reset_noise_scale=self.reset_noise_scale,
            exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
            include_cfrc_ext_in_observation=self.include_cfrc_ext_in_observation,
        )
        return _build(self.name, mj_model, task, self.backend, True, 1000)


@dataclasses.dataclass(frozen=True)
class HumanoidRecipe:
    """Configuration of ``gymnasium/Humanoid-v5``; fields follow ``HumanoidEnv``.

    The model requests the PGS solver, which only the ``Mujoco`` backend implements;
    set ``solver`` to ``"newton"`` or ``"cg"`` for the MJX backends.

    Attributes:
        backend: Physics backend constructor.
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
    backend: Backend[Data] = physics.Mujoco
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

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("humanoid.xml", self.solver)
        task = Humanoid(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            body_mass=tuple(float(m) for m in mj_model.body_mass),
            forward_reward_weight=self.forward_reward_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            contact_cost_weight=self.contact_cost_weight,
            contact_cost_range=self.contact_cost_range,
            healthy_reward=self.healthy_reward,
            terminate_when_unhealthy=self.terminate_when_unhealthy,
            healthy_z_range=self.healthy_z_range,
            reset_noise_scale=self.reset_noise_scale,
            observation=_HumanoidObs(
                exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
                include_cinert_in_observation=self.include_cinert_in_observation,
                include_cvel_in_observation=self.include_cvel_in_observation,
                include_qfrc_actuator_in_observation=self.include_qfrc_actuator_in_observation,
                include_cfrc_ext_in_observation=self.include_cfrc_ext_in_observation,
            ),
        )
        return _build(self.name, mj_model, task, self.backend, True, 1000)


@dataclasses.dataclass(frozen=True)
class HumanoidStandupRecipe:
    """Configuration of ``gymnasium/HumanoidStandup-v5``; fields follow ``HumanoidStandupEnv``.

    The model requests the PGS solver, which only the ``Mujoco`` backend implements;
    set ``solver`` to ``"newton"`` or ``"cg"`` for the MJX backends.

    Attributes:
        backend: Physics backend constructor.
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
    backend: Backend[Data] = physics.Mujoco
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

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("humanoidstandup.xml", self.solver)
        task = HumanoidStandup(
            frame_skip=self.frame_skip,
            timestep=float(mj_model.opt.timestep),
            uph_cost_weight=self.uph_cost_weight,
            ctrl_cost_weight=self.ctrl_cost_weight,
            impact_cost_weight=self.impact_cost_weight,
            impact_cost_range=self.impact_cost_range,
            reset_noise_scale=self.reset_noise_scale,
            observation=_HumanoidObs(
                exclude_current_positions_from_observation=self.exclude_current_positions_from_observation,
                include_cinert_in_observation=self.include_cinert_in_observation,
                include_cvel_in_observation=self.include_cvel_in_observation,
                include_qfrc_actuator_in_observation=self.include_qfrc_actuator_in_observation,
                include_cfrc_ext_in_observation=self.include_cfrc_ext_in_observation,
            ),
        )
        return _build(self.name, mj_model, task, self.backend, True, 1000)


RECIPES = (
    HopperRecipe(),
    Walker2dRecipe(),
    HalfCheetahRecipe(),
    SwimmerRecipe(),
    AntRecipe(),
    HumanoidRecipe(),
    HumanoidStandupRecipe(),
)
