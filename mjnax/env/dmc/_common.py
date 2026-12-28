"""Shared parts of the DeepMind Control Suite tasks: model files, backends, and helpers."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, Protocol
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _constants as constants
from mujoco import _enums as enums
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Box, Env, Physics, Spec

ASSETS = Path(__file__).parents[2] / "assets" / "dmc"

type Data = physics.Data[Any]
type DmcEnv = Env[Data, jax.Array, jax.Array]


class Backend(Protocol):
    """Constructor of a physics backend whose steps may end with ``mj_step1`` and whose
    ``init`` may run its forward pass under disable flags."""

    def __call__(
        self,
        mj_model: structs.MjModel,
        /,
        *,
        contact_forces: bool = False,
        step1: bool = False,
        init_disable: int = 0,
    ) -> Physics[Data]: ...


@functools.cache
def assets() -> dict[str, bytes]:
    """dm_control's shared include files, keyed as ``dm_control.suite.common`` keys them."""
    return {
        f"./common/{path.name}": path.read_bytes()
        for path in sorted((ASSETS / "common").glob("*.xml"))
    }


def compile_xml(
    xml: str,
    mocap: tuple[str, ...] = (),
    edit: Callable[[specs.MjSpec], None] | None = None,
    make: Callable[[ElementTree.Element], None] | None = None,
    files: dict[str, bytes] | None = None,
) -> structs.MjModel:
    """Compile one of dm_control's model files with the shared includes.

    Clears the energy flag that Cartpole sets, which MJX rejects; energy fills only
    ``mjData.energy``, which no task reads, and changes no other quantity.

    Args:
        xml: Name of the model file.
        mocap: Names of world bodies, geoms, or sites that dm_control moves each episode by
            writing the model, so that each world carries their poses in ``mocap_pos`` and
            ``mocap_quat``. A body becomes a mocap body in place; a geom or site moves into a
            mocap body of its name appended to the world, where a geom weighs nothing. Where
            dm_control reads the element's world position, the tasks read ``mocap_pos``,
            which holds the same numbers.
        edit: Change to the specification, for the constants that dm_control writes into the
            model each episode, which feed no quantity that compiling derives.
        make: Change to the parsed model file, for the models that dm_control makes by
            editing its files; it mirrors dm_control's edits element by element, and runs
            after the target moves into its mocap body.
        files: Files the model reads when compiled, such as meshes, keyed by their paths
            from the model's directories.
    """
    text = (ASSETS / xml).read_text()
    if make is not None or mocap:
        root = ElementTree.fromstring(text)
        for name in mocap:
            _into_mocap(root, name)
        if make is not None:
            make(root)
        text = ElementTree.tostring(root, encoding="unicode")
    spec = specs.MjSpec.from_string(text, include=assets(), assets=files)
    spec.option.enableflags &= ~int(enums.mjtEnableBit.mjENBL_ENERGY)
    if edit is not None:
        edit(spec)
    return physics.compile_model(spec)


def _into_mocap(root: ElementTree.Element, name: str) -> None:
    """Make the world body ``name`` a mocap body, or move the world geom or site ``name``
    into a mocap body of that name.

    Raises:
        ValueError: If the world has no body, geom, or site of that name.
    """
    world = root.find("worldbody")
    kinds = ("body", "geom", "site")
    found = (
        None
        if world is None
        else next((e for e in world if e.tag in kinds and e.get("name") == name), None)
    )
    if world is None or found is None:
        raise ValueError(f"the world has no body, geom, or site named {name!r}")
    if found.tag == "body":
        found.set("mocap", "true")
        return
    world.remove(found)
    body = ElementTree.SubElement(world, "body", name=name, pos=found.get("pos", "0 0 0"))
    body.set("mocap", "true")
    found.set("pos", "0 0 0")
    if found.tag == "geom":
        found.set("mass", "0")
    body.append(found)


def norm(x: jax.Array) -> jax.Array:
    """Euclidean norm of a short vector as numpy's ``linalg.norm`` computes it.

    numpy takes the root of ``dot(x, x)``, which sums the rounded squares left to right.
    XLA would fuse a square and a sum into one multiply-add, rounding once instead of
    twice, so the squares are kept apart by an optimization barrier.
    """
    squares = jax.lax.optimization_barrier(x * x)
    total = squares[0]
    for k in range(1, x.shape[0]):
        total = total + squares[k]
    return jnp.sqrt(total)


def frame_skip(task: Any) -> int:
    """Physics steps per control step, as dm_control's ``compute_n_steps`` rounds them."""
    if task.control_timestep is None:
        return 1
    return int(round(task.control_timestep / task.mj_model.opt.timestep))


#: Disable flags of dm_control's ``after_reset``, the forward pass that ends every reset.
_AFTER_RESET = int(enums.mjtDisableBit.mjDSBL_ACTUATION)


def build(task: Any) -> DmcEnv:
    """Compose a task with its backend, deriving the observation shape from a reset.

    As in dm_control, an actuator without a control range takes actions within MuJoCo's
    largest value, ``mjMAXVAL``.
    """
    phys = task.backend(task.mj_model, step1=True, init_disable=_AFTER_RESET)
    obs = jax.eval_shape(lambda: task.obs(task.reset(jrd.key(0), phys)))
    limited = task.mj_model.actuator_ctrllimited.astype(bool)[:, None]
    bounds = np.where(
        limited, task.mj_model.actuator_ctrlrange, [-constants.mjMAXVAL, constants.mjMAXVAL]
    )
    dt = task.mj_model.opt.timestep * task.frame_skip
    spec = Spec(
        name=task.name,
        obs=Box(shape=obs.shape),
        act=Box(shape=(task.mj_model.nu,), low=bounds[:, 0].copy(), high=bounds[:, 1].copy()),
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


class Start(NamedTuple):
    """The fields of ``mjData`` that dm_control's resets write before the forward pass, and
    the model fields they write.

    Attributes:
        qpos: Positions ``(nq,)``.
        qvel: Velocities ``(nv,)``.
        act: Actuator activations ``(na,)``.
        mocap_pos: Positions of the mocap bodies ``(nmocap, 3)``.
        mocap_quat: Orientations of the mocap bodies ``(nmocap, 4)``.
        model_fields: The world's own values of model fields.
    """

    qpos: jax.Array
    qvel: jax.Array
    act: jax.Array
    mocap_pos: jax.Array
    mocap_quat: jax.Array
    model_fields: dict[str, jax.Array]


def rest(mj_model: structs.MjModel, model_fields: tuple[str, ...] = ()) -> Start:
    """The start of reset data: reference positions, at rest, no activations, mocap bodies
    at their poses in the model, and the model's own values of the fields ``model_fields``."""
    fields = physics.start(mj_model, mj_model.qpos0, np.zeros(mj_model.nv))
    own = physics.own_fields(mj_model, {name: getattr(mj_model, name) for name in model_fields})
    return Start(**{name: jnp.asarray(value) for name, value in fields.items()}, model_fields=own)


def init(phys: Physics[Data], start: Start) -> Data:
    """Forward-computed data at ``start``."""
    return phys.init(
        start.qpos,
        start.qvel,
        act=start.act,
        mocap_pos=start.mocap_pos,
        mocap_quat=start.mocap_quat,
        model_fields=start.model_fields,
    )


def collision_free(
    phys: Physics[Data], key: jax.Array, attempt: Callable[[jax.Array, Start], Start]
) -> Start:
    """The first start that ``attempt`` writes at which nothing touches.

    dm_control writes each attempt into the same data and accepts it once ``ncon`` is
    zero after a forward pass. ``attempt`` takes a key and the start of the attempt before,
    the first from reset data, and returns its own; what it leaves keeps that value, as in
    dm_control. The loop carries each world's key, start, and whether it touches, never
    data, whose buffers the worlds of a batch may share.
    """

    def touching(start: Start) -> jax.Array:
        return init(phys, start).ncon > 0

    def redraw(carry: tuple[jax.Array, Start, jax.Array]) -> tuple[jax.Array, Start, jax.Array]:
        key, start, _ = carry
        key, sub = jrd.split(key)
        start = attempt(sub, start)
        return key, start, touching(start)

    key, sub = jrd.split(key)
    first = attempt(sub, rest(phys.mj_model))
    _, start, _ = jax.lax.while_loop(lambda c: c[2], redraw, (key, first, touching(first)))
    return start


def sensor(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Readings of a named sensor."""
    sensor = mj_model.sensor(name)
    adr, dim = mj_model.sensor_adr[sensor.id], mj_model.sensor_dim[sensor.id]
    return data.sensordata[adr : adr + dim]
