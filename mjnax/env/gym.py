"""Gym MuJoCo v2 locomotion tasks, as recorded in the D4RL datasets.

D4RL's locomotion datasets were collected with gym 0.23.1's v2 environments on
mujoco-py 2.1.2.14 and MuJoCo 2.1.0. Each task reproduces the observation, reward,
termination, and reset distribution of ``gym/envs/mujoco/<task>.py``.

The models are Gymnasium 1.4's local-coordinate conversions of gym's models, which
current MuJoCo can load; they compile to the same models up to the placement of the
foot body frames. Two compiler and engine rules changed after MuJoCo 2.1.0, and the
loader restores both before compiling, so that one control step matches MuJoCo 2.1.0
to floating-point rounding:

- Capsule masses and inertias are approximated by a cylinder of the capsule's radius
  and its cylindrical length plus one radius, as before MuJoCo 2.1.1.
- The margin of a contact is the larger of the two geom margins, as before MuJoCo
  3.5.0, by halving the geom margins, which are equal within each model.

MuJoCo 4.0 made RK4 fourth order for the orientations of free and ball joints, which
cannot be undone, so from MuJoCo 4.0 on Ant, which integrates its free torso with RK4,
requires ``engine="2.1.0"``.

With ``engine="2.1.0"``, the tasks step MuJoCo 2.1.0 itself on gym 0.23.1's original
models instead, which reproduces mujoco-py bit for bit; the converted models still
provide the constants the tasks read.

The datasets carry two limits of their own: Hopper and Walker2d record velocities
clipped to ``[-10, 10]`` like their observations, so states with a clipped velocity
cannot be restored exactly, and positions are rounded to float32.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.engine import Engine
from mjnax.env.env import Backend, Box, Env, Physics, Spec, Task

_ASSETS = Path(__file__).parents[1] / "assets" / "gym"
#: MuJoCo releases the tasks can step, with the models they compile.
ENGINES = {"2.1.0": _ASSETS / "original"}
#: Installed MuJoCo release as ``major * 1_000_000 + minor * 1_000 + patch``.
_MUJOCO = functions.mj_version()

type Data = physics.Data[Any]
type GymEnv = Env[Data, jax.Array, jax.Array]
type Inertia = tuple[float, np.ndarray, np.ndarray]


def _geom_inertia(kind: enums.mjtGeom, size: np.ndarray, density: float, legacy: bool) -> Inertia:
    """Mass, center, and inertia tensor of a sphere or capsule in its own frame.

    Raises:
        ValueError: If the geom is neither a sphere nor a capsule.
    """
    radius = float(size[0])
    if kind == enums.mjtGeom.mjGEOM_SPHERE:
        mass = density * 4 / 3 * np.pi * radius**3
        return mass, np.zeros(3), np.eye(3) * 0.4 * mass * radius**2
    if kind != enums.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError(f"Inertia of geom type {kind} is not implemented")
    half = float(size[1])
    if legacy:
        length = 2 * half + radius
        mass = density * np.pi * radius**2 * length
        side = mass * (3 * radius**2 + length**2) / 12
        return mass, np.zeros(3), np.diag([side, side, 0.5 * mass * radius**2])
    cylinder = density * np.pi * radius**2 * 2 * half
    caps = density * 4 / 3 * np.pi * radius**3
    side = cylinder * (3 * radius**2 + 4 * half**2) / 12
    side += caps * (0.4 * radius**2 + half**2 + 0.75 * half * radius)
    axial = 0.5 * cylinder * radius**2 + 0.4 * caps * radius**2
    return cylinder + caps, np.zeros(3), np.diag([side, side, axial])


def _body_inertias(mj_model: structs.MjModel, density: np.ndarray, legacy: bool) -> list[Inertia]:
    """Mass, center, and inertia tensor of every non-world body from its geoms."""
    inertias = []
    for body in range(1, mj_model.nbody):
        parts = []
        for geom in np.flatnonzero(mj_model.geom_bodyid == body):
            mass, _, tensor = _geom_inertia(
                mj_model.geom_type[geom], mj_model.geom_size[geom], density[geom], legacy
            )
            rot = np.zeros(9)
            functions.mju_quat2Mat(rot, mj_model.geom_quat[geom])
            rot = rot.reshape(3, 3)
            parts.append((mass, mj_model.geom_pos[geom], rot @ tensor @ rot.T))
        mass = sum(p[0] for p in parts)
        com = sum(p[0] * p[1] for p in parts) / mass
        tensor = sum(
            p[2]
            + p[0] * (np.dot(p[1] - com, p[1] - com) * np.eye(3) - np.outer(p[1] - com, p[1] - com))
            for p in parts
        )
        inertias.append((mass, com, tensor))
    return inertias


def _rescale(inertias: list[Inertia], total: float) -> list[Inertia]:
    """Scale masses and inertias to a total mass, as ``settotalmass`` does."""
    if total <= 0:
        return inertias
    scale = total / sum(i[0] for i in inertias)
    return [(mass * scale, com, tensor * scale) for mass, com, tensor in inertias]


def _principal(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal moments and the orientation quaternion of an inertia tensor."""
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    quat = np.zeros(4)
    functions.mju_mat2Quat(quat, axes.ravel())
    return moments, quat


def load(xml: str) -> structs.MjModel:
    """Compile a gym v2 model with MuJoCo 2.1.0's capsule inertias and contact margins.

    Args:
        xml: File name in ``mjnax/assets/gym``.

    Returns:
        The compiled model.

    Raises:
        ValueError: If the model's inertias are not derived from sphere and capsule
            densities, or if its geom margins differ.
    """
    path = _ASSETS / xml
    current = physics.load(path)
    spec = specs.MjSpec.from_file(str(path))
    density = np.array([geom.density for geom in spec.geoms])
    exact = _rescale(_body_inertias(current, density, legacy=False), spec.compiler.settotalmass)
    for body, (mass, com, tensor) in enumerate(exact, start=1):
        moments, _ = _principal(tensor)
        if not (
            np.isclose(mass, current.body_mass[body], rtol=1e-12)
            and np.allclose(com, current.body_ipos[body], atol=1e-12)
            and np.allclose(moments, np.sort(current.body_inertia[body]), rtol=1e-10)
        ):
            raise ValueError(f"Body {body} of {xml} has inertia not derived from geom densities")
    if len(np.unique(current.geom_margin)) > 1:
        raise ValueError(f"Geom margins of {xml} differ; the maximum rule cannot be restored")
    legacy = _rescale(_body_inertias(current, density, legacy=True), spec.compiler.settotalmass)
    spec.compiler.inertiafromgeom = enums.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.compiler.settotalmass = -1
    for body, (mass, com, tensor) in zip(spec.bodies[1:], legacy, strict=True):
        body.mass, body.ipos = mass, com
        body.inertia, body.iquat = _principal(tensor)
        body.explicitinertial = True
    for geom in spec.geoms:
        geom.margin = geom.margin / 2
    return physics.compile_model(spec)


def _physics(task: Any) -> Physics[Data]:
    """Physics of a v2 task from its backend and engine settings.

    Raises:
        ValueError: If the engine is not one the tasks can step.
    """
    if task.engine is not None and task.engine not in ENGINES:
        raise ValueError(
            f"{task.name} runs on MuJoCo engines {', '.join(ENGINES)}, not {task.engine}"
        )
    engine = None if task.engine is None else Engine(task.engine, ENGINES[task.engine] / task.xml)
    return physics.create(task.backend, task.mj_model, engine=engine)


def _check_integrator(name: str, phys: Physics[Data]) -> None:
    """Require MuJoCo 2.1.0 for RK4 on free or ball joints from MuJoCo 4.0 on.

    MuJoCo 4.0 made RK4 fourth order for the orientations of free and ball joints, which
    the loader cannot undo.

    Raises:
        ValueError: If such a model is not stepped on the MuJoCo 2.1.0 engine.
    """
    mj_model = phys.mj_model
    rotates = np.isin(mj_model.jnt_type, (enums.mjtJoint.mjJNT_FREE, enums.mjtJoint.mjJNT_BALL))
    stepped = isinstance(phys, physics.Mujoco) and phys.engine is not None
    rk4 = mj_model.opt.integrator == enums.mjtIntegrator.mjINT_RK4
    if _MUJOCO >= 4_000_000 and rk4 and rotates.any() and not stepped:
        raise ValueError(
            f"{name} integrates a free joint with RK4, which MuJoCo 4.0 changed: pass "
            'engine="2.1.0" to step MuJoCo 2.1.0, or install MuJoCo before 4.0'
        )


def _env(name: str, task: Task[Data, jax.Array, jax.Array], phys: Physics[Data]) -> GymEnv:
    """Compose a task with its physics, with gym's limit of 1000 steps per episode.

    Raises:
        ValueError: If the installed MuJoCo cannot step the model as MuJoCo 2.1.0 does.
    """
    _check_integrator(name, phys)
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
        max_eps_len=1000,
    )
    return Env(spec=spec, physics=phys, task=task)


def _uniform_reset(key: jax.Array, phys: Physics[Data], scale: float) -> Data:
    """Perturb the reference pose and zero velocity uniformly by ``scale``."""
    key_pos, key_vel = jrd.split(key)
    nq, nv = phys.mj_model.nq, phys.mj_model.nv
    qpos = jnp.asarray(phys.mj_model.qpos0) + jrd.uniform(
        key_pos, (nq,), minval=-scale, maxval=scale
    )
    return phys.init(qpos, jrd.uniform(key_vel, (nv,), minval=-scale, maxval=scale))


def _normal_reset(key: jax.Array, phys: Physics[Data], scale: float) -> Data:
    """Perturb the reference pose uniformly and the zero velocity normally by ``scale``."""
    key_pos, key_vel = jrd.split(key)
    nq, nv = phys.mj_model.nq, phys.mj_model.nv
    qpos = jnp.asarray(phys.mj_model.qpos0) + jrd.uniform(
        key_pos, (nq,), minval=-scale, maxval=scale
    )
    return phys.init(qpos, scale * jrd.normal(key_vel, (nv,)))


def _square_sum(x: jax.Array) -> jax.Array:
    """Sum of squared entries."""
    return jnp.sum(jnp.square(x))


@dataclasses.dataclass(frozen=True)
class Hopper:
    """Hop forward with a one-legged planar robot; ``gym/Hopper-v2``.

    Observation ``(11,)``: positions without ``x`` and velocities clipped to
    ``[-10, 10]``. Reward: forward velocity plus one minus ``1e-3`` times the squared
    action. Terminates when the state is not finite, any state entry after the first
    two reaches 100 in magnitude, the height falls to 0.7, or the angle reaches 0.2.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: MuJoCo release to step on gym's original model; only ``"2.1.0"``, which
            needs the ``engines`` extra and the ``Mujoco`` backend.
        frame_skip: Physics steps per control step.
    """

    name: ClassVar[str] = "gym/Hopper-v2"
    xml: ClassVar[str] = "hopper.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    frame_skip: int = 4

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model compiled with MuJoCo 2.1.0's rules."""
        return load(self.xml)

    def build(self) -> GymEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self))

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly by ``5e-3``."""
        return _uniform_reset(key, phys, 5e-3)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without ``x`` and clipped velocities."""
        return jnp.concatenate([data.qpos[1:], jnp.clip(data.qvel, -10, 10)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity plus the alive bonus minus the control cost."""
        dt = float(self.mj_model.opt.timestep) * self.frame_skip
        return (next_data.qpos[0] - data.qpos[0]) / dt + 1.0 - 1e-3 * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a non-finite or out-of-range state, a fall, or a tilt."""
        state = jnp.concatenate([next_data.qpos, next_data.qvel])
        height, angle = next_data.qpos[1], next_data.qpos[2]
        alive = (
            jnp.all(jnp.isfinite(state))
            & jnp.all(jnp.abs(state[2:]) < 100)
            & (height > 0.7)
            & (jnp.abs(angle) < 0.2)
        )
        return ~alive


@dataclasses.dataclass(frozen=True)
class Walker2d:
    """Walk forward with a two-legged planar robot; ``gym/Walker2d-v2``.

    Observation ``(17,)``: positions without ``x`` and velocities clipped to
    ``[-10, 10]``. Reward: forward velocity plus one minus ``1e-3`` times the squared
    action. Terminates when the height leaves ``(0.8, 2)`` or the angle leaves
    ``(-1, 1)``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: MuJoCo release to step on gym's original model; only ``"2.1.0"``, which
            needs the ``engines`` extra and the ``Mujoco`` backend.
        frame_skip: Physics steps per control step.
    """

    name: ClassVar[str] = "gym/Walker2d-v2"
    xml: ClassVar[str] = "walker2d.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    frame_skip: int = 4

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model compiled with MuJoCo 2.1.0's rules."""
        return load(self.xml)

    def build(self) -> GymEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self))

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly by ``5e-3``."""
        return _uniform_reset(key, phys, 5e-3)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without ``x`` and clipped velocities."""
        return jnp.concatenate([data.qpos[1:], jnp.clip(data.qvel, -10, 10)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity plus the alive bonus minus the control cost."""
        dt = float(self.mj_model.opt.timestep) * self.frame_skip
        return (next_data.qpos[0] - data.qpos[0]) / dt + 1.0 - 1e-3 * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate when the height or the angle leaves its range."""
        height, angle = next_data.qpos[1], next_data.qpos[2]
        return ~((height > 0.8) & (height < 2.0) & (angle > -1.0) & (angle < 1.0))


@dataclasses.dataclass(frozen=True)
class HalfCheetah:
    """Run forward with a planar cheetah; ``gym/HalfCheetah-v2``.

    Observation ``(17,)``: positions without ``x`` and velocities. Reward: forward
    velocity minus ``0.1`` times the squared action. Never terminates.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: MuJoCo release to step on gym's original model; only ``"2.1.0"``, which
            needs the ``engines`` extra and the ``Mujoco`` backend.
        frame_skip: Physics steps per control step.
    """

    name: ClassVar[str] = "gym/HalfCheetah-v2"
    xml: ClassVar[str] = "half_cheetah.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    frame_skip: int = 5

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model compiled with MuJoCo 2.1.0's rules."""
        return load(self.xml)

    def build(self) -> GymEnv:
        """Compose the task with its backend."""
        return _env(self.name, self, _physics(self))

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally by ``0.1``."""
        return _normal_reset(key, phys, 0.1)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without ``x`` and velocities."""
        return jnp.concatenate([data.qpos[1:], data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity minus the control cost."""
        dt = float(self.mj_model.opt.timestep) * self.frame_skip
        return (next_data.qpos[0] - data.qpos[0]) / dt - 0.1 * _square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class Ant:
    """Walk forward with a four-legged robot; ``gym/Ant-v2``.

    Observation ``(111,)``: positions without ``x`` and ``y``, velocities, and the
    clipped external forces of all 14 bodies. mujoco-py 2.1 never computed external
    forces, so they and the contact cost are zero, as in the D4RL datasets. Reward:
    forward velocity of the torso plus one minus half the squared action, where the
    torso position is ``xpos``, which a step leaves one physics step behind ``qpos``,
    as in gym. Terminates when the state is not finite or the height leaves
    ``[0.2, 1]``.

    Only the ``Mujoco`` backend is supported: both MJX implementations deviate from
    C MuJoCo in some contact states, by up to 0.2 in observations after one step.

    Attributes:
        backend: Physics backend constructor.
        engine: MuJoCo release to step on gym's original model; only ``"2.1.0"``, which
            needs the ``engines`` extra and the ``Mujoco`` backend, and is required from
            MuJoCo 4.0 on.
        frame_skip: Physics steps per control step.
    """

    name: ClassVar[str] = "gym/Ant-v2"
    xml: ClassVar[str] = "ant.xml"
    backend: Backend[Data] = physics.Mujoco
    engine: str | None = None
    frame_skip: int = 5

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model compiled with MuJoCo 2.1.0's rules."""
        return load(self.xml)

    def build(self) -> GymEnv:
        """Compose the task with its backend.

        Raises:
            ValueError: If the backend is not ``Mujoco``, or MuJoCo 4.0 or later is
                installed and the engine is not ``"2.1.0"``.
        """
        phys = _physics(self)
        if not isinstance(phys, physics.Mujoco):
            raise ValueError(
                f"{self.name} does not support the {type(phys).__name__} backend: MJX "
                "contacts deviate from C MuJoCo in some states"
            )
        return _env(self.name, self, phys)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally by ``0.1``."""
        return _normal_reset(key, phys, 0.1)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without ``x`` and ``y``, velocities, and zero external forces."""
        forces = jnp.zeros(6 * self.mj_model.nbody, data.qpos.dtype)
        return jnp.concatenate([data.qpos[2:], data.qvel, forces])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Forward velocity of the torso plus the alive bonus minus the control cost."""
        torso = self.mj_model.body("torso").id
        dt = float(self.mj_model.opt.timestep) * self.frame_skip
        forward = (next_data.xpos[torso, 0] - data.xpos[torso, 0]) / dt
        return forward - 0.5 * _square_sum(act) + 1.0

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a non-finite state or a height outside ``[0.2, 1]``."""
        state = jnp.concatenate([next_data.qpos, next_data.qvel])
        height = next_data.qpos[2]
        return ~(jnp.all(jnp.isfinite(state)) & (height >= 0.2) & (height <= 1.0))


RECIPES = (Hopper(), Walker2d(), HalfCheetah(), Ant())
