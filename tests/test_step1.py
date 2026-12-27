"""Backends whose steps end with ``mj_step1``, as dm_control's steps do: ``step1=True``.

On ``Mujoco`` a step is one program of the ffi library; the references are C MuJoCo through
the bindings, world by world and as one continuing loop. On the MJX backends, the step must
leave the position- and velocity-dependent quantities of a forward pass at the new state and
the rest of the step's.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from host import host
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _structs as structs

from mjnax.env import native, physics

pytestmark = pytest.mark.skipif(not native.available(), reason=str(native.reason()))

#: A model with sensors of every stage, a contact sensor, an activation, a mocap body, and
#: contacts.
XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body name="target" mocap="true" pos="0.5 0 0.3">
      <geom type="box" size=".05 .05 .05" contype="0" conaffinity="0"/>
    </body>
    <body name="arm" pos="0 0 0.5">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
      <site name="tip" pos="0.3 0 0"/>
    </body>
    <body name="ball" pos="0.2 0 0.04">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.05"/>
      <site name="ball" size="0.06"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="hinge"/>
    <general name="servo" joint="hinge" dyntype="filter" dynprm="0.05" gainprm="10"
             biastype="affine" biasprm="0 -10 0"/>
  </actuator>
  <sensor>
    <framepos objtype="site" objname="tip"/>
    <framepos objtype="body" objname="target"/>
    <jointpos joint="hinge"/>
    <contact geom1="ball" geom2="floor" num="1" data="found dist"/>
    <velocimeter site="ball"/>
    <subtreelinvel body="arm"/>
    <gyro site="ball"/>
    <accelerometer site="ball"/>
    <touch site="ball"/>
    <actuatorfrc actuator="servo"/>
  </sensor>
</mujoco>
"""
#: The model without the sensors MJX does not implement.
MJX_XML = XML.replace('    <touch site="ball"/>\n', "").replace(
    '    <contact geom1="ball" geom2="floor" num="1" data="found dist"/>\n', ""
)
FIELDS = (*physics.STATE, *physics.DERIVED)
WARP = functools.partial(physics.MjxWarp, naconmax=64, njmax=64)


@functools.cache
def model() -> structs.MjModel:
    """The test model."""
    return structs.MjModel.from_xml_string(XML)


def sensors(mj_model: structs.MjModel, step1: bool) -> np.ndarray:
    """Mask of the sensor readings that ``mj_step1`` computes, or of the others."""
    stage = np.asarray(mj_model.sensor_needstage) <= int(enums.mjtStage.mjSTAGE_VEL)
    return np.repeat(stage == step1, mj_model.sensor_dim)


def start(sim: Any, mj_model: structs.MjModel) -> Any:
    """Data of ``sim`` at a perturbed start, with the mocap body moved."""
    qvel = jnp.linspace(-1.0, 1.0, mj_model.nv)
    data = sim.init(jnp.asarray(mj_model.qpos0), qvel)
    return sim.replace(data, mocap_pos=jnp.full((mj_model.nmocap, 3), 0.4))


def test_the_model_has_what_the_tests_need():
    mj_model = model()
    stages = set(np.asarray(mj_model.sensor_needstage).tolist())
    assert stages == {int(enums.mjtStage.mjSTAGE_POS), int(enums.mjtStage.mjSTAGE_VEL)} | {
        int(enums.mjtStage.mjSTAGE_ACC)
    }
    contact = list(mj_model.sensor_type).index(enums.mjtSensor.mjSENS_CONTACT)
    assert mj_model.sensor_needstage[contact] == enums.mjtStage.mjSTAGE_POS
    assert mj_model.na == 1 and mj_model.nmocap == 1
    mj_data = structs.MjData(mj_model)
    functions.mj_forward(mj_model, mj_data)
    assert mj_data.ncon > 0


@pytest.mark.parametrize("contact_forces", [False, True])
def test_steps_run_as_one_continuing_mujoco_loop(contact_forces):
    """dm_control's step: ``mj_step`` for each physics step, then ``mj_step1``."""
    mj_model = model()
    with jax.enable_x64(True):
        sim = physics.Mujoco(mj_model, contact_forces=contact_forces, step1=True)
        data = start(sim, mj_model)
        mj_data = structs.MjData(mj_model)
        mj_data.qvel[:] = np.asarray(data.qvel)
        mj_data.mocap_pos[:] = 0.4
        functions.mj_forward(mj_model, mj_data)
        step = jax.jit(sim.step, static_argnums=2)
        ctrls = np.random.default_rng(0).uniform(-1, 1, (20, mj_model.nu))
        for t, ctrl in enumerate(ctrls):
            data = step(data, jnp.asarray(ctrl), 4)
            mj_data.ctrl[:] = ctrl
            functions.mj_step(mj_model, mj_data, 4)
            if contact_forces:
                functions.mj_rnePostConstraint(mj_model, mj_data)
            functions.mj_step1(mj_model, mj_data)
            for name in FIELDS:
                theirs = np.asarray(getattr(mj_data, name))
                ours = np.asarray(getattr(data, name)).reshape(theirs.shape)
                np.testing.assert_array_equal(ours, theirs, err_msg=f"{name} at step {t}")
            np.testing.assert_array_equal(data.native, mj_data.qacc_warmstart)


@pytest.mark.parametrize("x64", [False, True])
def test_batches_match_the_host_reference_and_restart_with_mj_forward(x64):
    mj_model, n = model(), 6
    with jax.enable_x64(x64):
        sim = physics.Mujoco(mj_model, contact_forces=True, step1=True)
        qpos = jnp.tile(jnp.asarray(mj_model.qpos0), (n, 1))
        qvel = jnp.linspace(-1.0, 1.0, n)[:, None] * jnp.ones(mj_model.nv)
        ctrl = jnp.linspace(-1.0, 1.0, n)[:, None] * jnp.ones(mj_model.nu)
        done = jnp.arange(n) % 2 == 0
        results = []
        for phys in (sim, host(sim)):
            data = jax.vmap(phys.init)(qpos, qvel)
            data = jax.jit(jax.vmap(lambda d, u, p=phys: p.step(d, u, 3)))(data, ctrl)

            def restart(d: Any, u: Any, f: Any, q: Any, v: Any, p: Any = phys) -> Any:
                return p.step_or_init(d, u, 3, f, q, v)

            results.append(jax.jit(jax.vmap(restart))(data, ctrl, done, qpos, qvel))
    ours, theirs = results
    for name in (*FIELDS, "native"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name), err_msg=name)


def test_step1_changes_only_what_mj_step1_computes():
    mj_model = model()
    with jax.enable_x64(True):
        plain = physics.Mujoco(mj_model, contact_forces=True)
        synced = physics.Mujoco(mj_model, contact_forces=True, step1=True)
        data = start(plain, mj_model)
        ctrl = jnp.array([0.3, 0.2])
        before = jax.jit(plain.step, static_argnums=2)(data, ctrl, 4)
        after = jax.jit(synced.step, static_argnums=2)(data, ctrl, 4)
    recomputed = set(physics.STEP1) | {"sensordata"}
    for name in (*FIELDS, "native"):
        if name not in recomputed:
            np.testing.assert_array_equal(getattr(after, name), getattr(before, name), name)
    acc = sensors(mj_model, step1=False)
    np.testing.assert_array_equal(after.sensordata[acc], before.sensordata[acc])
    for name in ("xpos", "cvel", "sensordata"):
        assert not np.array_equal(getattr(after, name), getattr(before, name)), name


def test_dm_controls_step_is_mj_step_then_mj_step1():
    """dm_control runs ``mj_step2`` and ``mj_step(n - 1)`` from the closing ``mj_step1`` of
    the last step; from the same state, that is ``mj_step(n)`` then ``mj_step1``."""
    mj_model = model()
    theirs, ours = structs.MjData(mj_model), structs.MjData(mj_model)
    for mj_data in (theirs, ours):
        mj_data.qvel[:] = np.linspace(-1.0, 1.0, mj_model.nv)
        functions.mj_forward(mj_model, mj_data)
    for ctrl in np.random.default_rng(0).uniform(-1, 1, (20, mj_model.nu)):
        theirs.ctrl[:] = ours.ctrl[:] = ctrl
        functions.mj_step2(mj_model, theirs)
        functions.mj_step(mj_model, theirs, 3)
        functions.mj_step1(mj_model, theirs)
        functions.mj_step(mj_model, ours, 4)
        functions.mj_step1(mj_model, ours)
        for name in (*FIELDS, "qacc_warmstart"):
            np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name), name)


@pytest.mark.parametrize(
    ("backend", "x64", "tol"), [(physics.Mjx, True, 1e-10), (WARP, False, 1e-4)]
)
def test_mjx_backends_end_steps_with_mj_step1(backend, x64, tol):
    """The step's forces and acceleration-stage sensors, and the position- and
    velocity-dependent quantities of a forward pass at the new state."""
    mj_model = structs.MjModel.from_xml_string(MJX_XML)
    with jax.enable_x64(x64):
        plain, synced = backend(mj_model), backend(mj_model, step1=True)
        qpos = jnp.asarray(mj_model.qpos0) + 0.05
        qvel = jnp.linspace(-1.0, 1.0, mj_model.nv)
        ctrl = jnp.array([0.3, 0.2])
        before = jax.jit(plain.step, static_argnums=2)(plain.init(qpos, qvel), ctrl, 4)
        after = jax.jit(synced.step, static_argnums=2)(synced.init(qpos, qvel), ctrl, 4)
        fresh = plain.init(after.qpos, after.qvel)

    def close(ours: Any, theirs: Any, name: str) -> None:
        np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol, err_msg=name)

    for name in (*physics.STATE, *physics._AFTER_STEP):
        close(getattr(after, name), getattr(before, name), name)
    for name in physics.STEP1:
        close(getattr(after, name), getattr(fresh, name), name)
    mask = sensors(mj_model, step1=True)
    close(np.asarray(after.sensordata)[mask], np.asarray(fresh.sensordata)[mask], "pos/vel")
    close(np.asarray(after.sensordata)[~mask], np.asarray(before.sensordata)[~mask], "acc")
    close(after.native.qacc_warmstart, before.native.qacc_warmstart, "qacc_warmstart")
