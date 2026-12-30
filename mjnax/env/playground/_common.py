"""Shared parts of MuJoCo Playground's tasks: model files, backends, and helpers."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Backend, Box, Env, Physics, Spec
from mjnax.env.rewards import tolerance

ASSETS = Path(__file__).parents[2] / "assets" / "playground" / "dm_control_suite"
EPISODE_LENGTH = 1000

type Data = physics.Data[Any]
type PlaygroundEnv = Env[Data, jax.Array, jax.Array]


def warp(naconmax: int, njmax: int) -> Backend[Data]:
    """``MjxWarp`` with Playground's contact and constraint capacities."""
    return functools.partial(physics.MjxWarp, naconmax=naconmax, njmax=njmax)


@functools.cache
def assets() -> dict[str, bytes]:
    """Shared include files, keyed by file name as Playground passes them."""
    return {f.name: f.read_bytes() for f in sorted((ASSETS / "common").glob("*.xml"))}


def text(xml: str) -> str:
    """Text of a model file."""
    return (ASSETS / xml).read_text()


def compile_text(text: str, sim_dt: float) -> structs.MjModel:
    """Compile model text with the shared includes at the physics timestep."""
    return compile_spec(specs.MjSpec.from_string(text, assets()), sim_dt)


def compile_spec(spec: specs.MjSpec, sim_dt: float) -> structs.MjModel:
    """Compile an edited model specification at the physics timestep."""
    spec.option.timestep = sim_dt
    return physics.compile_model(spec)


def frame_skip(task: Any) -> int:
    """Physics steps per control step, as Playground rounds them."""
    return int(round(task.ctrl_dt / task.sim_dt))


def build(task: Any) -> PlaygroundEnv:
    """Compose a task with its backend, deriving the observation shape from a reset."""
    phys = task.backend(task.mj_model)
    obs = jax.eval_shape(lambda: task.obs(task.reset(jrd.key(0), phys)))
    ctrlrange = task.mj_model.actuator_ctrlrange
    spec = Spec(
        name=task.name,
        obs=Box(shape=obs.shape),
        act=Box(shape=(task.mj_model.nu,), low=ctrlrange[:, 0].copy(), high=ctrlrange[:, 1].copy()),
        dt=task.ctrl_dt,
        max_eps_len=task.episode_length,
    )
    return Env(spec=spec, physics=phys, task=task)


def init(phys: Physics[Data], qpos: jax.Array) -> Data:
    """Forward-computed data at ``qpos`` with zero velocity."""
    return phys.init(qpos, jnp.zeros(phys.mj_model.nv))


def unstable(data: Data) -> jax.Array:
    """Whether the state holds a NaN."""
    return jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()


def sensor(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Readings of a named sensor."""
    sensor = mj_model.sensor(name)
    adr, dim = mj_model.sensor_adr[sensor.id], mj_model.sensor_dim[sensor.id]
    return data.sensordata[adr : adr + dim]


def small_control(act: jax.Array) -> jax.Array:
    """Mean quadratic tolerance of the action around zero."""
    return tolerance(act, margin=1, value_at_margin=0, sigmoid="quadratic").mean()


def joint_reset(key: jax.Array, mj_model: structs.MjModel) -> jax.Array:
    """Planar root angle and limited joints drawn uniformly, as Hopper and Walker do."""
    _, key1, key2 = jrd.split(key, 3)
    nq = mj_model.nq
    qpos = jnp.zeros(nq)
    qpos = qpos.at[2].set(jrd.uniform(key1, (), minval=-jnp.pi, maxval=jnp.pi))
    return qpos.at[3:].set(
        jrd.uniform(
            key2, (nq - 3,), minval=mj_model.jnt_range[3:, 0], maxval=mj_model.jnt_range[3:, 1]
        )
    )
