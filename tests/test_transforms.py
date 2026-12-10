"""Consistency of every physics backend under ``jit``, ``vmap``, and ``scan``.

Each transformed rollout must reproduce a reference that steps each world on its
own with a jitted single-world step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Physics

XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body pos="0 0 0.12">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
    <body pos="0.5 0 0.3">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="x" ctrlrange="-5 5"/>
  </actuator>
</mujoco>
"""
SHAPE = (2, 3)
STEPS = 12
FRAME_SKIP = 2
BACKENDS = {
    "Mjx": (lambda m: physics.Mjx(m, contact_forces=True), False),
    "Mjx-x64": (lambda m: physics.Mjx(m, contact_forces=True), True),
    "MjxWarp": (lambda m: physics.MjxWarp(m, contact_forces=True, naconmax=512, njmax=128), False),
    "Mujoco": (lambda m: physics.Mujoco(m, contact_forces=True), False),
    "Mujoco-x64": (lambda m: physics.Mujoco(m, contact_forces=True), True),
}
TOLERANCE = {
    "Mjx": (1e-5, 1e-2),
    "Mjx-x64": (1e-10, 1e-6),
    "MjxWarp": (1e-5, 1e-3),
    "Mujoco": (0.0, 0.0),
    "Mujoco-x64": (0.0, 0.0),
}

type Data = physics.Data[Any]
type Trajectory = tuple[jax.Array, jax.Array]


@pytest.fixture(scope="module", params=list(BACKENDS))
def backend(request) -> Iterator[tuple[str, Physics[Data]]]:
    """One backend per module at its precision, so device models are built once.

    Batched float32 kernels round differently from single-world ones, which
    contacts amplify; the float64 variants hold every transform to tight bounds.
    """
    build, x64 = BACKENDS[request.param]
    with jax.enable_x64(x64):
        yield request.param, build(structs.MjModel.from_xml_string(XML))


def worlds(mj_model: structs.MjModel) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Initial positions, velocities, and controls of a ``SHAPE`` grid of worlds."""
    count = int(np.prod(SHAPE))
    qpos = np.tile(mj_model.qpos0, (count, 1))
    qpos[:, 1] += np.linspace(0.0, 0.05, count)
    qpos[:, 4] -= np.linspace(0.0, 0.2, count)
    ctrl = np.linspace(-3.0, 3.0, count)[:, None]
    reshape = lambda x: jnp.asarray(x.reshape(*SHAPE, -1))  # noqa: E731
    return reshape(qpos), jnp.zeros((*SHAPE, mj_model.nv)), reshape(ctrl)


def rollout(phys: Physics[Data], qpos: jax.Array, qvel: jax.Array, ctrl: jax.Array) -> Trajectory:
    """Positions and contact forces of one world after each control step."""

    def body(data: Data, _: None) -> tuple[Data, Trajectory]:
        data = phys.step(data, ctrl, FRAME_SKIP)
        return data, (data.qpos, data.cfrc_ext)

    return jax.lax.scan(body, phys.init(qpos, qvel), None, length=STEPS)[1]


def reference(phys: Physics[Data], qpos: jax.Array, qvel: jax.Array, ctrl: jax.Array) -> Trajectory:
    """Step every world on its own with a jitted single-world step."""
    init, step = jax.jit(phys.init), jax.jit(phys.step, static_argnums=2)
    trajectories = []
    for index in np.ndindex(*SHAPE):
        data = init(qpos[index], qvel[index])
        frames = []
        for _ in range(STEPS):
            data = step(data, ctrl[index], FRAME_SKIP)
            frames.append((data.qpos, data.cfrc_ext))
        trajectories.append(jax.tree.map(lambda *x: jnp.stack(x), *frames))
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *trajectories)
    return jax.tree.map(lambda x: x.reshape(*SHAPE, *x.shape[1:]), stacked)


def flat(x: jax.Array) -> jax.Array:
    """Merge the ``SHAPE`` batch axes."""
    return x.reshape(-1, *x.shape[len(SHAPE) :])


def unflat(x: jax.Array) -> jax.Array:
    """Split the leading axis into ``SHAPE``."""
    return x.reshape(*SHAPE, *x.shape[1:])


def per_world(fn: Callable) -> Callable:
    """Loop ``fn`` over every world of the grid."""

    def run(phys, qpos, qvel, ctrl):
        out = [fn(phys)(qpos[i], qvel[i], ctrl[i]) for i in np.ndindex(*SHAPE)]
        return jax.tree.map(lambda *x: unflat(jnp.stack(x)), *out)

    return run


def flat_batch(fn: Callable) -> Callable:
    """Apply ``fn`` to the grid flattened into one batch axis."""

    def run(phys, qpos, qvel, ctrl):
        return jax.tree.map(unflat, fn(phys)(flat(qpos), flat(qvel), flat(ctrl)))

    return run


def scan_of_vmap(phys: Physics[Data]) -> Callable:
    """Loop over time outside a ``vmap`` over worlds."""
    init, step = jax.vmap(phys.init), jax.vmap(lambda d, c: phys.step(d, c, FRAME_SKIP))

    def run(qpos, qvel, ctrl):
        def body(data, _):
            data = step(data, ctrl)
            return data, (data.qpos, data.cfrc_ext)

        trajectory = jax.lax.scan(body, init(qpos, qvel), None, length=STEPS)[1]
        return jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trajectory)

    return jax.jit(run)


def roll(phys: Physics[Data]) -> Callable:
    """Single-world rollout bound to a backend."""
    return lambda qpos, qvel, ctrl: rollout(phys, qpos, qvel, ctrl)


TRANSFORMS = {
    "jit-scan": per_world(lambda p: jax.jit(roll(p))),
    "vmap": flat_batch(lambda p: jax.vmap(roll(p))),
    "jit-vmap": flat_batch(lambda p: jax.jit(jax.vmap(roll(p)))),
    "vmap-jit": flat_batch(lambda p: jax.vmap(jax.jit(roll(p)))),
    "nested-vmap": lambda p, *args: jax.jit(jax.vmap(jax.vmap(roll(p))))(*args),
    "scan-of-vmap": flat_batch(scan_of_vmap),
}


def assert_close(name: str, got: Trajectory, expected: Trajectory) -> None:
    """Compare positions and contact forces at the backend's tolerance."""
    atol_qpos, atol_force = TOLERANCE[name]
    np.testing.assert_allclose(got[0], expected[0], atol=atol_qpos, rtol=0)
    np.testing.assert_allclose(got[1], expected[1], atol=atol_force, rtol=0)


@pytest.fixture(scope="module")
def expected(backend) -> Trajectory:
    """Reference trajectories of the grid."""
    _, phys = backend
    return reference(phys, *worlds(phys.mj_model))


def test_reference_has_contacts_and_actuation(backend, expected):
    qpos, forces = expected
    assert float(jnp.abs(forces).max()) > 5.0
    assert float(jnp.abs(qpos[0, 0, -1, 0] - qpos[1, 2, -1, 0])) > 1e-3


@pytest.mark.parametrize("transform", list(TRANSFORMS))
def test_transform_matches_reference(backend, expected, transform):
    name, phys = backend
    got = TRANSFORMS[transform](phys, *worlds(phys.mj_model))
    assert got[0].shape == expected[0].shape
    assert_close(name, got, expected)


def test_eager_matches_reference(backend, expected):
    name, phys = backend
    qpos, qvel, ctrl = worlds(phys.mj_model)
    data = phys.init(qpos[0, 0], qvel[0, 0])
    frames = []
    for _ in range(STEPS):
        data = phys.step(data, ctrl[0, 0], FRAME_SKIP)
        frames.append((data.qpos, data.cfrc_ext))
    got = jax.tree.map(lambda *x: jnp.stack(x), *frames)
    assert_close(name, got, jax.tree.map(lambda x: x[0, 0], expected))


def test_shared_control_broadcasts_over_worlds(backend):
    name, phys = backend
    qpos, qvel, ctrl = worlds(phys.mj_model)
    shared = jnp.broadcast_to(ctrl[0, 0], ctrl.shape)
    got = jax.jit(jax.vmap(roll(phys), in_axes=(0, 0, None)))(flat(qpos), flat(qvel), ctrl[0, 0])
    assert_close(name, jax.tree.map(unflat, got), reference(phys, qpos, qvel, shared))


def test_where_under_nested_vmap(backend):
    name, phys = backend
    qpos, qvel, ctrl = worlds(phys.mj_model)
    done = jnp.array([[True, False, True], [False, True, False]])
    init = jax.vmap(jax.vmap(phys.init))
    step = jax.vmap(jax.vmap(lambda d, c: phys.step(d, c, STEPS * FRAME_SKIP)))
    where = jax.vmap(jax.vmap(phys.where))

    def run(qpos, qvel, ctrl):
        fresh = init(qpos, qvel)
        running = step(fresh, ctrl)
        merged = step(where(done, fresh, running), ctrl)
        return running, step(running, ctrl), merged

    once, twice, merged = jax.jit(run)(qpos, qvel, ctrl)
    mask = done[..., None]
    np.testing.assert_allclose(
        merged.qpos, jnp.where(mask, once.qpos, twice.qpos), atol=TOLERANCE[name][0], rtol=0
    )
    np.testing.assert_allclose(
        merged.cfrc_ext,
        jnp.where(mask[..., None], once.cfrc_ext, twice.cfrc_ext),
        atol=TOLERANCE[name][1],
        rtol=0,
    )
