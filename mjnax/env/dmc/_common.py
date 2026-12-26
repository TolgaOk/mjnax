"""Shared parts of the DeepMind Control Suite tasks: model files, backends, and helpers."""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _enums as enums
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Box, Env, Physics, Spec

ASSETS = Path(__file__).parents[2] / "assets" / "dmc"

type Data = physics.Data[Any]
type DmcEnv = Env[Data, jax.Array, jax.Array]


class Backend(Protocol):
    """Constructor of a physics backend whose steps may end with ``mj_step1``."""

    def __call__(
        self, mj_model: structs.MjModel, /, *, contact_forces: bool = False, step1: bool = False
    ) -> Physics[Data]: ...


@functools.cache
def assets() -> dict[str, bytes]:
    """dm_control's shared include files, keyed as ``dm_control.suite.common`` keys them."""
    return {
        f"./common/{path.name}": path.read_bytes()
        for path in sorted((ASSETS / "common").glob("*.xml"))
    }


def compile_xml(xml: str) -> structs.MjModel:
    """Compile one of dm_control's model files with the shared includes.

    Clears the energy flag that Cartpole sets, which MJX rejects; energy fills only
    ``mjData.energy``, which no task reads, and changes no other quantity.
    """
    spec = specs.MjSpec.from_string((ASSETS / xml).read_text(), assets())
    spec.option.enableflags &= ~int(enums.mjtEnableBit.mjENBL_ENERGY)
    return physics.compile_model(spec)


def frame_skip(task: Any) -> int:
    """Physics steps per control step, as dm_control's ``compute_n_steps`` rounds them."""
    if task.control_timestep is None:
        return 1
    return int(round(task.control_timestep / task.mj_model.opt.timestep))


def build(task: Any) -> DmcEnv:
    """Compose a task with its backend, deriving the observation shape from a reset."""
    phys = task.backend(task.mj_model, step1=True)
    obs = jax.eval_shape(lambda: task.obs(task.reset(jrd.key(0), phys)))
    ctrlrange = task.mj_model.actuator_ctrlrange
    dt = task.mj_model.opt.timestep * task.frame_skip
    spec = Spec(
        name=task.name,
        obs=Box(shape=obs.shape),
        act=Box(shape=(task.mj_model.nu,), low=ctrlrange[:, 0].copy(), high=ctrlrange[:, 1].copy()),
        dt=dt,
        max_eps_len=None if math.isinf(task.time_limit) else math.ceil(task.time_limit / dt),
    )
    return Env(spec=spec, physics=phys, task=task)


def limited_and_rotational(key: jax.Array, mj_model: structs.MjModel) -> jax.Array:
    """Joint positions drawn as dm_control's ``randomize_limited_and_rotational_joints``.

    Limited hinges and slides are uniform in their ranges and unlimited hinges in
    ``[-pi, pi]``; other joints keep their reference positions.

    Raises:
        ValueError: If the model has ball or free joints, which are not ported.
    """
    qpos = jnp.asarray(mj_model.qpos0)
    keys = jrd.split(key, mj_model.njnt)
    for joint in range(mj_model.njnt):
        kind = enums.mjtJoint(mj_model.jnt_type[joint])
        adr = int(mj_model.jnt_qposadr[joint])
        if kind not in (enums.mjtJoint.mjJNT_HINGE, enums.mjtJoint.mjJNT_SLIDE):
            raise ValueError(f"randomizing {kind.name} joints is not ported")
        if mj_model.jnt_limited[joint]:
            low, high = mj_model.jnt_range[joint]
        elif kind == enums.mjtJoint.mjJNT_HINGE:
            low, high = -jnp.pi, jnp.pi
        else:
            continue
        qpos = qpos.at[adr].set(jrd.uniform(keys[joint], (), minval=low, maxval=high))
    return qpos


def sensor(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Readings of a named sensor."""
    sensor = mj_model.sensor(name)
    adr, dim = mj_model.sensor_adr[sensor.id], mj_model.sensor_dim[sensor.id]
    return data.sensordata[adr : adr + dim]
