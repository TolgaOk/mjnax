"""The planar arm that Stacker and Manipulator share, from their ``Physics`` classes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Data

#: The arm's joints, whose angles and velocities are observed.
JOINTS = (
    "arm_root",
    "arm_shoulder",
    "arm_elbow",
    "arm_wrist",
    "finger",
    "fingertip",
    "thumb",
    "thumbtip",
)


def addresses(mj_model: structs.MjModel, joints: tuple[str, ...], kind: str) -> jax.Array:
    """Position or velocity addresses of single-coordinate joints."""
    table = mj_model.jnt_qposadr if kind == "qpos" else mj_model.jnt_dofadr
    return jnp.asarray([int(table[mj_model.joint(name).id]) for name in joints])


def angles(key: jax.Array, mj_model: structs.MjModel, qpos: jax.Array) -> jax.Array:
    """``qpos`` with arm angles uniform in their ranges, or in ``[-pi, pi]`` where unlimited,
    and the finger at the thumb's angle, the hand symmetric."""
    ids = [mj_model.joint(name).id for name in JOINTS]
    limited = mj_model.jnt_limited[ids].astype(bool)
    low = jnp.where(limited, mj_model.jnt_range[ids, 0], -jnp.pi)
    high = jnp.where(limited, mj_model.jnt_range[ids, 1], jnp.pi)
    adr = addresses(mj_model, JOINTS, "qpos")
    qpos = qpos.at[adr].set(jrd.uniform(key, (len(JOINTS),), minval=low, maxval=high))
    finger, thumb = (int(mj_model.jnt_qposadr[mj_model.joint(n).id]) for n in ("finger", "thumb"))
    return qpos.at[finger].set(qpos[thumb])


def arm(mj_model: structs.MjModel, data: Data, touch: jax.Array) -> jax.Array:
    """Each arm angle's sine and cosine, the arm's velocities, and ``log1p`` of the touch
    sensors ``touch``."""
    pos = data.qpos[addresses(mj_model, JOINTS, "qpos")]
    bounded = jnp.stack([jnp.sin(pos), jnp.cos(pos)], axis=-1).reshape(-1)
    vel = data.qvel[addresses(mj_model, JOINTS, "qvel")]
    return jnp.concatenate([bounded, vel, jnp.log1p(touch)])


def pose(mj_model: structs.MjModel, data: Data, body: str) -> jax.Array:
    """A body's position in the plane, x and z, then its quaternion's w and y."""
    b = mj_model.body(body).id
    return jnp.concatenate([data.xpos[b, jnp.asarray([0, 2])], data.xquat[b, jnp.asarray([0, 2])]])


def site_distance(mj_model: structs.MjModel, data: Data, site1: str, site2: str) -> jax.Array:
    """Distance between two sites."""
    a, b = mj_model.site(site1).id, mj_model.site(site2).id
    return _common.norm(data.site_xpos[a] - data.site_xpos[b])
