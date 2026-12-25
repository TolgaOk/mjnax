"""Gymnasium MuJoCo v5 and v4 tasks, ported from Gymnasium 1.4.0.

Each task reproduces the observation, reward, termination, and reset distribution
of ``gymnasium/envs/mujoco/<task>_v5.py`` or ``<task>_v4.py`` on the unmodified models.
Task fields carry the keyword arguments of the Gymnasium constructor under the same
names, plus the physics backend, the MuJoCo engine, and the constraint solver, and
``build`` composes the task with its backend. Resets match in distribution.

On the ``Mujoco`` backend the v5 tasks match Gymnasium to floating-point rounding. An
``engine`` such as ``"3.1.6"`` steps that pinned MuJoCo release instead of the installed
one, as Minari's datasets were recorded on.

The v4 tasks are Gymnasium's v4 environments on MuJoCo 2.3.7, the last release before
MuJoCo 3, which ``Pusher-v4`` requires. MuJoCo 4.1 steps Hopper, Ant, Humanoid,
HumanoidStandup, and Pusher differently, so the v4 tasks step only the pinned MuJoCo 2.3.7
engine, on the ``Mujoco`` backend, and match Gymnasium on MuJoCo 2.3.7 from the same state.
Their frame skips are fixed, as the v4 constructors take none.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _enums as enums
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.engine import Engine
from mjnax.env.env import Backend, Box, Env, Physics, Spec, Task

_ASSETS = Path(__file__).parents[1] / "assets" / "gymnasium"
_SOLVERS = {
    "pgs": enums.mjtSolver.mjSOL_PGS,
    "cg": enums.mjtSolver.mjSOL_CG,
    "newton": enums.mjtSolver.mjSOL_NEWTON,
}
#: MuJoCo release the v4 tasks step.
V4_ENGINE = "2.3.7"

type Data = physics.Data[Any]
type GymnasiumEnv = Env[Data, jax.Array, jax.Array]
type Solver = Literal["pgs", "cg", "newton"]


def _load(xml: str, solver: Solver) -> structs.MjModel:
    """Load a v5 model with its constraint solver set."""
    spec = specs.MjSpec.from_file(str(_ASSETS / xml))
    spec.option.solver = _SOLVERS[solver]
    return physics.compile_model(spec)


def _physics(task: Any, contact_forces: bool = False) -> Physics[Data]:
    """Physics of a v5 task from its backend and engine settings."""
    engine = None if task.engine is None else Engine(task.engine, _ASSETS / task.xml)
    return physics.create(task.backend, task.mj_model, contact_forces=contact_forces, engine=engine)


def _env(
    name: str, task: Task[Data, jax.Array, jax.Array], phys: Physics[Data], max_eps_len: int
) -> GymnasiumEnv:
    """Compose a task with its physics, deriving the observation shape from the task."""
    mj_model = phys.mj_model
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


def _reacher_reset(key: jax.Array, phys: Physics[Data]) -> Data:
    """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
    key_pos, key_goal, key_vel = jrd.split(key, 3)
    nq, nv = phys.mj_model.nq, phys.mj_model.nv
    qpos = jrd.uniform(key_pos, (nq,), minval=-0.1, maxval=0.1) + jnp.asarray(phys.mj_model.qpos0)
    goal = _rejection_sample(
        key_goal,
        lambda k: jrd.uniform(k, (2,), minval=-0.2, maxval=0.2),
        lambda g: jnp.linalg.norm(g) < 0.2,
    )
    qvel = jrd.uniform(key_vel, (nv,), minval=-5e-3, maxval=5e-3)
    return phys.init(qpos.at[-2:].set(goal), qvel.at[-2:].set(0.0))


def _pusher_reset(key: jax.Array, phys: Physics[Data]) -> Data:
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


def _humanoid_obs(task: Humanoid | HumanoidStandup, data: Data) -> jax.Array:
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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        return rewards - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class Walker2d:
    """Walk forward with a two-legged planar robot; ``gymnasium/Walker2d-v5``.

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
        healthy_z_range: Open bounds of the torso height.
        healthy_angle_range: Open bounds of the torso angle.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/Walker2d-v5"
    xml: ClassVar[str] = "walker2d_v5.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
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

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + self.healthy(next_data) * (
            self.healthy_reward
        )
        return rewards - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class Swimmer:
    """Swim forward with a three-link robot in a viscous fluid; ``gymnasium/Swimmer-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
    """

    name: ClassVar[str] = "gymnasium/Swimmer-v5"
    xml: ClassVar[str] = "swimmer.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 4
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-4
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend.

        Raises:
            ValueError: If the backend is not ``Mujoco``.
        """
        phys = _physics(self, contact_forces=True)
        if not isinstance(phys, physics.Mujoco):
            raise ValueError(
                f"{self.name} does not support the {type(phys).__name__} backend: MJX "
                "capsule-plane contacts differ from C MuJoCo within the geom margin"
            )
        return _env(self.name, self, phys, 1000)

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
        body = self.mj_model.body(self.main_body).id
        x_velocity = (next_data.xpos[body, 0] - data.xpos[body, 0]) / self.dt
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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return _humanoid_obs(self, data)

    def mass_center(self, data: Data) -> jax.Array:
        """Horizontal position of the center of mass."""
        mass = jnp.asarray(self.mj_model.body_mass)
        return (mass @ data.xipos / jnp.sum(mass))[:2]

    def healthy(self, data: Data) -> jax.Array:
        """Whether the torso height lies inside its range."""
        return _within(data.qpos[2], self.healthy_z_range)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Center-of-mass velocity and health bonus minus control and contact costs."""
        x_velocity = (self.mass_center(next_data)[0] - self.mass_center(data)[0]) / self.dt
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
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return _humanoid_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Torso height rate plus one, minus control and impact costs."""
        uph_cost = (next_data.qpos[2] - 0) / float(self.mj_model.opt.timestep)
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
    """Balance a pole on a cart; ``gymnasium/InvertedPendulum-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset noise.
    """

    name: ClassVar[str] = "gymnasium/InvertedPendulum-v5"
    xml: ClassVar[str] = "inverted_pendulum.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 2
    reset_noise_scale: float = 1e-2

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 1000)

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
    """Balance a two-link pole on a cart; ``gymnasium/InvertedDoublePendulum-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        healthy_reward: Reward per step before termination.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
    """

    name: ClassVar[str] = "gymnasium/InvertedDoublePendulum-v5"
    xml: ClassVar[str] = "inverted_double_pendulum.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 5
    healthy_reward: float = 10.0
    reset_noise_scale: float = 0.1

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 1000)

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
    """Reach a random target with a two-link arm; ``gymnasium/Reacher-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reward_dist_weight: Weight of the fingertip distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    name: ClassVar[str] = "gymnasium/Reacher-v5"
    xml: ClassVar[str] = "reacher.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 2
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 1.0

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 50)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
        return _reacher_reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def offset(self, data: Data) -> jax.Array:
        """Fingertip position relative to the target."""
        fingertip, target = self.mj_model.body("fingertip").id, self.mj_model.body("target").id
        return data.xpos[fingertip] - data.xpos[target]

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
    """Push a cylinder to a goal with a seven-joint arm; ``gymnasium/Pusher-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reward_near_weight: Weight of the tip-to-cylinder distance penalty.
        reward_dist_weight: Weight of the cylinder-to-goal distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    name: ClassVar[str] = "gymnasium/Pusher-v5"
    xml: ClassVar[str] = "pusher_v5.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 5
    reward_near_weight: float = 0.5
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 0.1

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self), 100)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw a cylinder position more than 0.17 from the goal at the origin."""
        return _pusher_reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def positions(self, data: Data) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Positions of the arm tip, the cylinder, and the goal."""
        body = self.mj_model.body
        return (
            data.xpos[body("tips_arm").id],
            data.xpos[body("object").id],
            data.xpos[body("goal").id],
        )

    def obs(self, data: Data, /) -> jax.Array:
        """Arm joint positions and velocities, and the tip, cylinder, and goal positions."""
        return jnp.concatenate([data.qpos[:7], data.qvel[:7], *self.positions(data)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative distances and control cost, after the step."""
        tip, obj, goal = self.positions(next_data)
        reward_near = -jnp.linalg.norm(obj - tip) * self.reward_near_weight
        reward_dist = -jnp.linalg.norm(obj - goal) * self.reward_dist_weight
        reward_ctrl = -_square_sum(act) * self.reward_control_weight
        return reward_dist + reward_ctrl + reward_near

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def _v4_physics(task: Any, contact_forces: bool = False) -> Physics[Data]:
    """Physics of a v4 task on the MuJoCo 2.3.7 engine.

    Raises:
        ValueError: If the task's engine is not MuJoCo 2.3.7.
    """
    if task.engine != V4_ENGINE:
        stepped = "the installed MuJoCo" if task.engine is None else f"MuJoCo {task.engine}"
        raise ValueError(f"{task.name} runs only on the MuJoCo {V4_ENGINE} engine, not {stepped}")
    return _physics(task, contact_forces)


def _v4_health_bonus(task: Any, healthy: jax.Array) -> jax.Array:
    """Health bonus of v4, paid on every step when unhealthy states terminate."""
    return (healthy | task.terminate_when_unhealthy) * task.healthy_reward


def _humanoid_v4_obs(data: Data, skip: int) -> jax.Array:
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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + _v4_health_bonus(
            self, self.healthy(next_data)
        )
        return rewards - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


@dataclasses.dataclass(frozen=True)
class Walker2dV4:
    """Walk forward with a two-legged planar robot; ``gymnasium/Walker2d-v4``.

    Unlike v5, ``foot_geom`` has friction 0.9 instead of 1.9, like the other geoms except
    ``foot_left_geom``, and the health bonus is also paid on unhealthy steps when they
    terminate.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        healthy_reward: Reward per step while healthy.
        terminate_when_unhealthy: Terminate once unhealthy.
        healthy_z_range: Open bounds of the torso height.
        healthy_angle_range: Open bounds of the torso angle.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` position.
    """

    name: ClassVar[str] = "gymnasium/Walker2d-v4"
    xml: ClassVar[str] = "walker2d.xml"
    frame_skip: ClassVar[int] = 4
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-3
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (0.8, 2.0)
    healthy_angle_range: tuple[float, float] = (-1.0, 1.0)
    reset_noise_scale: float = 5e-3
    exclude_current_positions_from_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + _v4_health_bonus(
            self, self.healthy(next_data)
        )
        return rewards - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class SwimmerV4:
    """Swim forward with a three-link robot in a viscous fluid; ``gymnasium/Swimmer-v4``.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
        forward_reward_weight: Weight of the forward velocity reward.
        ctrl_cost_weight: Weight of the squared action cost.
        reset_noise_scale: Half-width of the uniform reset noise.
        exclude_current_positions_from_observation: Drop the ``x`` and ``y`` positions.
    """

    name: ClassVar[str] = "gymnasium/Swimmer-v4"
    xml: ClassVar[str] = "swimmer.xml"
    frame_skip: ClassVar[int] = 4
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-4
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 1000)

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
        x_velocity = (next_data.qpos[0] - data.qpos[0]) / self.dt
        return self.forward_reward_weight * x_velocity - self.ctrl_cost_weight * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        phys = _v4_physics(self, contact_forces=self.use_contact_forces)
        return _env(self.name, self, phys, 1000)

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
        rewards = x_velocity + _v4_health_bonus(self, self.healthy(next_data))
        costs = self.ctrl_cost_weight * _square_sum(act)
        if self.use_contact_forces:
            costs += self.contact_cost_weight * _square_sum(self.contact_forces(next_data))
        return rewards - costs

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when unhealthy, if enabled."""
        return ~self.healthy(next_data) & self.terminate_when_unhealthy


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
        return _load(self.xml, self.solver)

    @property
    def dt(self) -> float:
        """Duration of one control step."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions, velocities, inertias, body velocities, and forces."""
        return _humanoid_v4_obs(data, 2 * self.exclude_current_positions_from_observation)

    def mass_center(self, data: Data) -> jax.Array:
        """Horizontal position of the center of mass."""
        mass = jnp.asarray(self.mj_model.body_mass)
        return (mass @ data.xipos / jnp.sum(mass))[:2]

    def healthy(self, data: Data) -> jax.Array:
        """Whether the torso height lies inside its range."""
        return _within(data.qpos[2], self.healthy_z_range)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Center-of-mass velocity and health bonus minus the control cost."""
        x_velocity = (self.mass_center(next_data)[0] - self.mass_center(data)[0]) / self.dt
        rewards = self.forward_reward_weight * x_velocity + _v4_health_bonus(
            self, self.healthy(next_data)
        )
        return rewards - self.ctrl_cost_weight * _square_sum(next_data.ctrl)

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
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self, contact_forces=True), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly by ``1e-2``."""
        return _noisy_reset(key, phys, 1e-2, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without ``x`` and ``y``, velocities, inertias, body velocities, forces."""
        return _humanoid_v4_obs(data, 2)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Torso height rate plus one, minus control and impact costs."""
        uph_cost = (next_data.qpos[2] - 0) / float(self.mj_model.opt.timestep)
        quad_ctrl_cost = 0.1 * _square_sum(next_data.ctrl)
        quad_impact_cost = jnp.minimum(5e-7 * _square_sum(next_data.cfrc_ext), 10)
        return uph_cost - quad_ctrl_cost - quad_impact_cost + 1

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class InvertedPendulumV4:
    """Balance a pole on a cart; ``gymnasium/InvertedPendulum-v4``.

    Unlike v5, the reward is one on every step, including the terminating one.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/InvertedPendulum-v4"
    xml: ClassVar[str] = "inverted_pendulum.xml"
    frame_skip: ClassVar[int] = 2
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly by ``1e-2``."""
        return _noisy_reset(key, phys, 1e-2, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One on every step."""
        return jnp.asarray(1.0)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a non-finite observation or a pole angle beyond 0.2."""
        obs = self.obs(next_data)
        return ~jnp.all(jnp.isfinite(obs)) | (jnp.abs(obs[1]) > 0.2)


@dataclasses.dataclass(frozen=True)
class InvertedDoublePendulumV4:
    """Balance a two-link pole on a cart; ``gymnasium/InvertedDoublePendulum-v4``.

    Unlike v5, the observation carries the constraint forces of all three joints, and
    the alive bonus is paid on every step, including the terminating one.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/InvertedDoublePendulum-v4"
    xml: ClassVar[str] = "inverted_double_pendulum.xml"
    frame_skip: ClassVar[int] = 5
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally by ``0.1``."""
        return _noisy_reset(key, phys, 0.1, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Cart position, link angle features, clipped velocities and constraint forces."""
        return jnp.concatenate(
            [
                data.qpos[:1],
                jnp.sin(data.qpos[1:]),
                jnp.cos(data.qpos[1:]),
                jnp.clip(data.qvel, -10, 10),
                jnp.clip(data.qfrc_constraint, -10, 10),
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Alive bonus of ten minus tip distance and link velocity penalties."""
        x, y = next_data.site_xpos[0, 0], next_data.site_xpos[0, 2]
        v1, v2 = next_data.qvel[1], next_data.qvel[2]
        dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
        return 10 - dist_penalty - vel_penalty

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate once the tip falls to a height of one."""
        return next_data.site_xpos[0, 2] <= 1


@dataclasses.dataclass(frozen=True)
class ReacherV4:
    """Reach a random target with a two-link arm; ``gymnasium/Reacher-v4``.

    Unlike v5, the reward is computed before the step, and the observation carries the
    vertical fingertip offset as well.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/Reacher-v4"
    xml: ClassVar[str] = "reacher.xml"
    frame_skip: ClassVar[int] = 2
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 50)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
        return _reacher_reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def offset(self, data: Data) -> jax.Array:
        """Fingertip position relative to the target."""
        fingertip, target = self.mj_model.body("fingertip").id, self.mj_model.body("target").id
        return data.xpos[fingertip] - data.xpos[target]

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angle features, target position, joint velocities, and fingertip offset."""
        theta = data.qpos[:2]
        return jnp.concatenate(
            [jnp.cos(theta), jnp.sin(theta), data.qpos[2:], data.qvel[:2], self.offset(data)]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative fingertip distance minus the squared action, before the step."""
        return -jnp.linalg.norm(self.offset(data)) - _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class PusherV4:
    """Push a cylinder to a goal with a seven-joint arm; ``gymnasium/Pusher-v4``.

    Unlike v5, the reward is computed before the step, and the model's object is a
    cylinder and a sphere of density ``1e-5``. Gymnasium runs it only before MuJoCo 3.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/Pusher-v4"
    xml: ClassVar[str] = "pusher.xml"
    frame_skip: ClassVar[int] = 5
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _env(self.name, self, _v4_physics(self), 100)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw a cylinder position more than 0.17 from the goal at the origin."""
        return _pusher_reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def positions(self, data: Data) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Positions of the arm tip, the cylinder, and the goal."""
        body = self.mj_model.body
        return (
            data.xpos[body("tips_arm").id],
            data.xpos[body("object").id],
            data.xpos[body("goal").id],
        )

    def obs(self, data: Data, /) -> jax.Array:
        """Arm joint positions and velocities, and the tip, cylinder, and goal positions."""
        return jnp.concatenate([data.qpos[:7], data.qvel[:7], *self.positions(data)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative distances and control cost, before the step."""
        tip, obj, goal = self.positions(data)
        reward_near = -jnp.linalg.norm(obj - tip)
        reward_dist = -jnp.linalg.norm(obj - goal)
        reward_ctrl = -_square_sum(act)
        return reward_dist + 0.1 * reward_ctrl + 0.5 * reward_near

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


RECIPES = (
    Hopper(),
    Walker2d(),
    HalfCheetah(),
    Swimmer(),
    Ant(),
    Humanoid(),
    HumanoidStandup(),
    InvertedPendulum(),
    InvertedDoublePendulum(),
    Reacher(),
    Pusher(),
    HopperV4(),
    Walker2dV4(),
    HalfCheetahV4(),
    SwimmerV4(),
    AntV4(),
    HumanoidV4(),
    HumanoidStandupV4(),
    InvertedPendulumV4(),
    InvertedDoublePendulumV4(),
    ReacherV4(),
    PusherV4(),
)
