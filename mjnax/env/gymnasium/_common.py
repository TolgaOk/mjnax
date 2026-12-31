"""Shared parts of the Gymnasium tasks: model files, physics, and helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _enums as enums
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.engine import Engine
from mjnax.env.env import Box, Env, Physics, Spec, Task

ASSETS = Path(__file__).parents[2] / "assets" / "gymnasium"
SOLVERS = {
    "pgs": enums.mjtSolver.mjSOL_PGS,
    "cg": enums.mjtSolver.mjSOL_CG,
    "newton": enums.mjtSolver.mjSOL_NEWTON,
}
#: MuJoCo release the v4 tasks step.
V4_ENGINE = "2.3.7"

type Data = physics.Data[Any]
type GymnasiumEnv = Env[Data, jax.Array, jax.Array]
type Solver = Literal["pgs", "cg", "newton"]


def load(xml: str, solver: Solver) -> structs.MjModel:
    """Load a v5 model with its constraint solver set."""
    spec = specs.MjSpec.from_file(str(ASSETS / xml))
    spec.option.solver = SOLVERS[solver]
    return physics.compile_model(spec)


def make_physics(task: Any, contact_forces: bool = False) -> Physics[Data]:
    """Physics of a v5 task from its backend and engine settings."""
    engine = None if task.engine is None else Engine(task.engine, ASSETS / task.xml)
    return physics.create(task.backend, task.mj_model, contact_forces=contact_forces, engine=engine)


def build(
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


def noisy_reset(key: jax.Array, phys: Physics[Data], scale: float, normal_qvel: bool) -> Data:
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


def rejection_sample(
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


def square_sum(x: jax.Array) -> jax.Array:
    """Sum of squared entries."""
    return jnp.sum(jnp.square(x))


def within(x: jax.Array, bounds: tuple[float, float]) -> jax.Array:
    """Whether every entry lies strictly inside ``bounds``."""
    return jnp.all((bounds[0] < x) & (x < bounds[1]))


def planar_obs(data: Data, skip: int, clip_qvel: bool) -> jax.Array:
    """Positions without the first ``skip`` entries and optionally clipped velocities."""
    qvel = jnp.clip(data.qvel, -10, 10) if clip_qvel else data.qvel
    return jnp.concatenate([data.qpos[skip:], qvel])


def v4_physics(task: Any, contact_forces: bool = False) -> Physics[Data]:
    """Physics of a v4 task on the MuJoCo 2.3.7 engine.

    Raises:
        ValueError: If the task's engine is not MuJoCo 2.3.7.
    """
    if task.engine != V4_ENGINE:
        stepped = "the installed MuJoCo" if task.engine is None else f"MuJoCo {task.engine}"
        raise ValueError(f"{task.name} runs only on the MuJoCo {V4_ENGINE} engine, not {stepped}")
    return make_physics(task, contact_forces)


def v4_health_bonus(task: Any, healthy: jax.Array) -> jax.Array:
    """Health bonus of v4, paid on every step when unhealthy states terminate."""
    return (healthy | task.terminate_when_unhealthy) * task.healthy_reward
