"""Shared parts of the DeepMind Control Suite tasks: model files, backends, and helpers."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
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

    Limited hinges and slides are uniform in their ranges, unlimited hinges in
    ``[-pi, pi]``. A limited ball joint turns by an angle uniform up to its limit about a
    random axis; an unlimited one takes a quaternion uniform on the unit sphere. A free
    joint keeps its position and takes the normalized quaternion of four draws uniform in
    ``[0, 1)``, dm_control's choice, kept for its benchmarks. Unlimited slides keep their
    reference positions.
    """
    qpos = jnp.asarray(mj_model.qpos0)
    keys = jrd.split(key, mj_model.njnt)
    joint = enums.mjtJoint
    for j in range(mj_model.njnt):
        kind = joint(mj_model.jnt_type[j])
        adr = int(mj_model.jnt_qposadr[j])
        low, high = (float(x) for x in mj_model.jnt_range[j])
        if mj_model.jnt_limited[j] and kind in (joint.mjJNT_HINGE, joint.mjJNT_SLIDE):
            qpos = qpos.at[adr].set(jrd.uniform(keys[j], (), minval=low, maxval=high))
        elif mj_model.jnt_limited[j] and kind == joint.mjJNT_BALL:
            axis_key, angle_key = jrd.split(keys[j])
            axis = jrd.normal(axis_key, (3,))
            axis = axis / jnp.linalg.norm(axis)
            half = jrd.uniform(angle_key, ()) * high / 2
            quat = jnp.concatenate([jnp.cos(half)[None], jnp.sin(half) * axis])
            qpos = qpos.at[adr : adr + 4].set(quat)
        elif kind == joint.mjJNT_HINGE:
            qpos = qpos.at[adr].set(jrd.uniform(keys[j], (), minval=-jnp.pi, maxval=jnp.pi))
        elif kind == joint.mjJNT_BALL:
            quat = jrd.normal(keys[j], (4,))
            qpos = qpos.at[adr : adr + 4].set(quat / jnp.linalg.norm(quat))
        elif kind == joint.mjJNT_FREE:
            quat = jrd.uniform(keys[j], (4,))
            qpos = qpos.at[adr + 3 : adr + 7].set(quat / jnp.linalg.norm(quat))
    return qpos


def collision_free(
    phys: Physics[Data], key: jax.Array, draw: Callable[[jax.Array], jax.Array]
) -> Data:
    """Data at rest at the first positions from ``draw`` at which nothing touches.

    dm_control redraws until ``ncon`` is zero after a forward pass. The loop carries each
    world's key, positions, and whether they touch, never the data, whose buffers the
    worlds of a batch may share; the data of the accepted positions is made once more.
    """
    nv = phys.mj_model.nv

    def touching(qpos: jax.Array) -> jax.Array:
        return phys.init(qpos, jnp.zeros(nv)).ncon > 0

    def redraw(
        carry: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        key, _, _ = carry
        key, sub = jrd.split(key)
        qpos = draw(sub)
        return key, qpos, touching(qpos)

    key, sub = jrd.split(key)
    first = draw(sub)
    _, qpos, _ = jax.lax.while_loop(lambda c: c[2], redraw, (key, first, touching(first)))
    return phys.init(qpos, jnp.zeros(nv))


def sensor(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Readings of a named sensor."""
    sensor = mj_model.sensor(name)
    adr, dim = mj_model.sensor_adr[sensor.id], mj_model.sensor_dim[sensor.id]
    return data.sensordata[adr : adr + dim]
