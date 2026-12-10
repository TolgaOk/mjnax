"""Gymnasium MuJoCo v5 tasks, ported from Gymnasium 1.4.0.

Each task reproduces the observation, reward, termination, and reset distribution
of ``gymnasium/envs/mujoco/<task>_v5.py`` on the unmodified v5 models. Recipe fields
carry the keyword arguments of the Gymnasium constructor under the same names, plus
the physics backend and the constraint solver. On the ``Mujoco`` backend the tasks
match Gymnasium to floating-point rounding; resets match in distribution.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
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
    unsupported: tuple[type, ...] = (),
    reason: str = "",
) -> GymnasiumEnv:
    """Compose a backend and a task, deriving the observation shape from the task.

    Raises:
        ValueError: If the backend is one of ``unsupported``.
    """
    phys = backend(mj_model, contact_forces=contact_forces)
    if isinstance(phys, unsupported):
        raise ValueError(f"{name} does not support the {type(phys).__name__} backend: {reason}")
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


def _rejection_sample(
    key: jax.Array,
    sample: Callable[[jax.Array], jax.Array],
    accept: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Draw from ``sample`` until ``accept`` holds, as Gymnasium's resets do."""

    def redraw(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        """Draw a new candidate with a fresh key."""
        key, sub = jrd.split(carry[0])
        return key, sample(sub)

    key, sub = jrd.split(key)
    return jax.lax.while_loop(lambda c: ~accept(c[1]), redraw, (key, sample(sub)))[1]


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
class InvertedPendulum:
    """Balance a pole on a cart.

    Attributes:
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset noise.
    """

    frame_skip: int
    reset_noise_scale: float

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the pole stays up."""
        return 1.0 - self.term(data, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a non-finite observation or a pole angle beyond 0.2."""
        obs = self.obs(next_data)
        return ~jnp.all(jnp.isfinite(obs)) | (jnp.abs(obs[1]) > 0.2)


@dataclasses.dataclass(frozen=True)
class InvertedDoublePendulum:
    """Balance a two-link pole on a cart.

    Attributes:
        frame_skip: Physics steps per control step.
        healthy_reward: Reward per step before termination.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
    """

    frame_skip: int
    healthy_reward: float
    reset_noise_scale: float

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Cart position, link angle features, clipped velocities and constraint force."""
        return jnp.concatenate(
            [
                data.qpos[:1],
                jnp.sin(data.qpos[1:]),
                jnp.cos(data.qpos[1:]),
                jnp.clip(data.qvel, -10, 10),
                jnp.clip(data.qfrc_constraint, -10, 10)[:1],
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Alive bonus minus tip distance and link velocity penalties."""
        x, y = next_data.site_xpos[0, 0], next_data.site_xpos[0, 2]
        v1, v2 = next_data.qvel[1], next_data.qvel[2]
        dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
        alive_bonus = self.healthy_reward * (1 - self.term(data, act, next_data))
        return alive_bonus - dist_penalty - vel_penalty

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate once the tip falls to a height of one."""
        return next_data.site_xpos[0, 2] <= 1


@dataclasses.dataclass(frozen=True)
class Reacher:
    """Reach a random target with a two-link arm.

    Attributes:
        frame_skip: Physics steps per control step.
        fingertip: Body index of the fingertip.
        target: Body index of the target.
        reward_dist_weight: Weight of the fingertip distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    frame_skip: int
    fingertip: int
    target: int
    reward_dist_weight: float
    reward_control_weight: float

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
        key_pos, key_goal, key_vel = jrd.split(key, 3)
        nq, nv = phys.mj_model.nq, phys.mj_model.nv
        qpos = jrd.uniform(key_pos, (nq,), minval=-0.1, maxval=0.1) + jnp.asarray(
            phys.mj_model.qpos0
        )
        goal = _rejection_sample(
            key_goal,
            lambda k: jrd.uniform(k, (2,), minval=-0.2, maxval=0.2),
            lambda g: jnp.linalg.norm(g) < 0.2,
        )
        qvel = jrd.uniform(key_vel, (nv,), minval=-5e-3, maxval=5e-3)
        return phys.init(qpos.at[-2:].set(goal), qvel.at[-2:].set(0.0))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def offset(self, data: Data) -> jax.Array:
        """Fingertip position relative to the target."""
        return data.xpos[self.fingertip] - data.xpos[self.target]

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angle features, target position, joint velocities, and planar offset."""
        theta = data.qpos[:2]
        return jnp.concatenate(
            [jnp.cos(theta), jnp.sin(theta), data.qpos[2:], data.qvel[:2], self.offset(data)[:2]]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative fingertip distance minus the control cost, after the step."""
        reward_dist = -jnp.linalg.norm(self.offset(next_data)) * self.reward_dist_weight
        reward_ctrl = -_square_sum(act) * self.reward_control_weight
        return reward_dist + reward_ctrl

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class Pusher:
    """Push a cylinder to a goal with a seven-joint arm.

    Attributes:
        frame_skip: Physics steps per control step.
        tips_arm: Body index of the arm tip.
        object: Body index of the cylinder.
        goal: Body index of the goal.
        reward_near_weight: Weight of the tip-to-cylinder distance penalty.
        reward_dist_weight: Weight of the cylinder-to-goal distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    frame_skip: int
    tips_arm: int
    object: int
    goal: int
    reward_near_weight: float
    reward_dist_weight: float
    reward_control_weight: float

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw a cylinder position more than 0.17 from the goal at the origin."""
        key_cyl, key_vel = jrd.split(key)
        nv = phys.mj_model.nv
        goal = jnp.zeros(2)
        cylinder = _rejection_sample(
            key_cyl,
            lambda k: jrd.uniform(
                k, (2,), minval=jnp.array([-0.3, -0.2]), maxval=jnp.array([0.0, 0.2])
            ),
            lambda c: jnp.linalg.norm(c - goal) > 0.17,
        )
        qpos = jnp.asarray(phys.mj_model.qpos0).at[-4:-2].set(cylinder).at[-2:].set(goal)
        qvel = jrd.uniform(key_vel, (nv,), minval=-5e-3, maxval=5e-3).at[-4:].set(0.0)
        return phys.init(qpos, qvel)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Arm joint positions and velocities, and the tip, cylinder, and goal positions."""
        return jnp.concatenate(
            [
                data.qpos[:7],
                data.qvel[:7],
                data.xpos[self.tips_arm],
                data.xpos[self.object],
                data.xpos[self.goal],
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative distances and control cost, after the step."""
        obj = next_data.xpos[self.object]
        reward_near = (
            -jnp.linalg.norm(obj - next_data.xpos[self.tips_arm]) * self.reward_near_weight
        )
        reward_dist = -jnp.linalg.norm(obj - next_data.xpos[self.goal]) * self.reward_dist_weight
        reward_ctrl = -_square_sum(act) * self.reward_control_weight
        return reward_dist + reward_ctrl + reward_near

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

    Only the ``Mujoco`` backend is supported: both MJX implementations resolve the
    capsule-plane contacts inside the geom margin differently from C MuJoCo, which
    changes velocities after a single step.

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
    backend: Backend[Data] = physics.Mujoco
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
        return _build(
            self.name,
            mj_model,
            task,
            self.backend,
            True,
            1000,
            unsupported=(physics.Mjx, physics.MjxWarp),
            reason="MJX capsule-plane contacts differ from C MuJoCo within the geom margin",
        )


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


@dataclasses.dataclass(frozen=True)
class InvertedPendulumRecipe:
    """Configuration of ``gymnasium/InvertedPendulum-v5``; fields follow ``InvertedPendulumEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset noise.
    """

    name: ClassVar[str] = "gymnasium/InvertedPendulum-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 2
    reset_noise_scale: float = 1e-2

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("inverted_pendulum.xml", self.solver)
        task = InvertedPendulum(
            frame_skip=self.frame_skip, reset_noise_scale=self.reset_noise_scale
        )
        return _build(self.name, mj_model, task, self.backend, False, 1000)


@dataclasses.dataclass(frozen=True)
class InvertedDoublePendulumRecipe:
    """Configuration of ``gymnasium/InvertedDoublePendulum-v5``; fields follow
    ``InvertedDoublePendulumEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        healthy_reward: Reward per step before termination.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
    """

    name: ClassVar[str] = "gymnasium/InvertedDoublePendulum-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 5
    healthy_reward: float = 10.0
    reset_noise_scale: float = 0.1

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("inverted_double_pendulum.xml", self.solver)
        task = InvertedDoublePendulum(
            frame_skip=self.frame_skip,
            healthy_reward=self.healthy_reward,
            reset_noise_scale=self.reset_noise_scale,
        )
        return _build(self.name, mj_model, task, self.backend, False, 1000)


@dataclasses.dataclass(frozen=True)
class ReacherRecipe:
    """Configuration of ``gymnasium/Reacher-v5``; fields follow ``ReacherEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reward_dist_weight: Weight of the fingertip distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    name: ClassVar[str] = "gymnasium/Reacher-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 2
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 1.0

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("reacher.xml", self.solver)
        task = Reacher(
            frame_skip=self.frame_skip,
            fingertip=mj_model.body("fingertip").id,
            target=mj_model.body("target").id,
            reward_dist_weight=self.reward_dist_weight,
            reward_control_weight=self.reward_control_weight,
        )
        return _build(self.name, mj_model, task, self.backend, False, 50)


@dataclasses.dataclass(frozen=True)
class PusherRecipe:
    """Configuration of ``gymnasium/Pusher-v5``; fields follow ``PusherEnv``.

    Attributes:
        backend: Physics backend constructor.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reward_near_weight: Weight of the tip-to-cylinder distance penalty.
        reward_dist_weight: Weight of the cylinder-to-goal distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    name: ClassVar[str] = "gymnasium/Pusher-v5"
    backend: Backend[Data] = physics.Mjx
    solver: Solver = "newton"
    frame_skip: int = 5
    reward_near_weight: float = 0.5
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 0.1

    def build(self) -> GymnasiumEnv:
        """Build the environment."""
        mj_model = _load("pusher_v5.xml", self.solver)
        task = Pusher(
            frame_skip=self.frame_skip,
            tips_arm=mj_model.body("tips_arm").id,
            object=mj_model.body("object").id,
            goal=mj_model.body("goal").id,
            reward_near_weight=self.reward_near_weight,
            reward_dist_weight=self.reward_dist_weight,
            reward_control_weight=self.reward_control_weight,
        )
        return _build(self.name, mj_model, task, self.backend, False, 100)


RECIPES = (
    HopperRecipe(),
    Walker2dRecipe(),
    HalfCheetahRecipe(),
    SwimmerRecipe(),
    AntRecipe(),
    HumanoidRecipe(),
    HumanoidStandupRecipe(),
    InvertedPendulumRecipe(),
    InvertedDoublePendulumRecipe(),
    ReacherRecipe(),
    PusherRecipe(),
)
