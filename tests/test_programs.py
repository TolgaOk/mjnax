"""The rules of the ffi library's programs, which make a world's outputs its own.

Each pool thread steps world after world on one reused ``mjData``, which last held another
world. The library refuses programs that would read that world's values and models whose
state it would drop, and resets every field a program neither loads nor computes. The
references are C MuJoCo on a fresh ``mjData`` through the bindings, and each world run
alone or in another order.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mjnax_engines
import numpy as np
import pytest
from mujoco import _functions as functions
from mujoco import _structs as structs

from mjnax.env import native, physics
from mjnax.env.engine import Engine

pytestmark = pytest.mark.skipif(not native.available(), reason=str(native.reason()))

#: A ball that touches the floor, a servo with an activation, and sensors of every stage.
XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body name="arm" pos="0 0 0.5">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
      <site name="tip" pos="0.3 0 0"/>
    </body>
    <body name="ball" pos="0.2 0 0.04">
      <freejoint/>
      <geom type="sphere" size="0.05"/>
      <site name="ball" size="0.06"/>
    </body>
  </worldbody>
  <actuator>
    <general joint="hinge" dyntype="filter" dynprm="0.05" gainprm="10"
             biastype="affine" biasprm="0 -10 0"/>
  </actuator>
  <sensor>
    <framepos objtype="site" objname="tip"/>
    <velocimeter site="ball"/>
    <touch site="ball"/>
  </sensor>
</mujoco>
"""
STEP_INPUTS = ("qpos", "qvel", "act", "time", "mocap_pos", "mocap_quat", "qacc_warmstart", "ctrl")
FIELDS = (*physics.STATE, *physics.DERIVED)
SHIPPED = mjnax_engines.versions()


@functools.cache
def model() -> structs.MjModel:
    """The test model."""
    return structs.MjModel.from_xml_string(XML)


def sim_and_context() -> tuple[physics.Mujoco, native.Context]:
    """A backend of the test model and its context."""
    sim = physics.Mujoco(model())
    return sim, native.context(sim, model())


def test_programs_call_four_functions_in_this_order():
    _, ctx = sim_and_context()
    assert ctx.functions == ("mj_step", "mj_forward", "mj_step1", "mj_rnePostConstraint")


@pytest.mark.parametrize(
    ("calls", "inputs", "match"),
    [
        ((("mj_nothing", 1),), (), "programs call only mj_step"),
        ((("mj_step", 0),), STEP_INPUTS, "mj_step must run at least once, not 0"),
        ((("mj_rnePostConstraint", 1),), STEP_INPUTS, "needs mjSTAGE_ACC"),
        (
            (("mj_step", 1), ("mj_step1", 1), ("mj_rnePostConstraint", 1)),
            STEP_INPUTS,
            "mj_rnePostConstraint needs mjSTAGE_ACC",
        ),
        ((("mj_forward", 1),), ("qpos", "xpos"), "loads only state fields, not xpos"),
        ((("mj_forward", 1),), ("qpos", "qpos"), "loads qpos twice"),
        ((("mj_forward", 1),), ("velocity",), "velocity is not a field"),
        ((("mj_forward", 1),), ("qpos", "wrap_prm", "wrap_prm"), "loads wrap_prm twice"),
        ((("mj_forward", 1),), ("body_mass",), "body_mass is not a field of OUTPUTS or"),
        ((("mj_step", 1),) * 17, STEP_INPUTS, "at most 16"),
    ],
)
def test_the_library_refuses_bad_programs(calls, inputs, match):
    sim, ctx = sim_and_context()
    arrays = [jnp.zeros(1)] * len(inputs)
    with pytest.raises(ValueError, match=match):
        native.call(ctx, native.Program(calls, inputs), arrays, sim._shapes())


def test_inputs_must_match_the_fields_a_program_loads():
    sim, ctx = sim_and_context()
    program = native.Program((("mj_forward", 1),), ("qpos", "qvel"))
    with pytest.raises(ValueError, match="loads 2 fields, given 1"):
        native.call(ctx, program, [jnp.zeros(model().nq)], sim._shapes())


def test_a_step_runs_at_least_one_physics_step():
    sim, _ = sim_and_context()
    data = sim.init(jnp.asarray(model().qpos0), jnp.zeros(model().nv))
    with pytest.raises(ValueError, match="mj_step must run at least once"):
        sim.step(data, jnp.zeros(model().nu), 0)


def host_world(calls: tuple[str, ...], state: dict[str, np.ndarray], nstep: int) -> dict:
    """Fields of a fresh ``mjData`` set to ``state`` after ``calls``, as the bindings run them."""
    mj_model = model()
    mj_data = structs.MjData(mj_model)
    for name, value in state.items():
        if name == "time":
            mj_data.time = float(value)
        else:
            getattr(mj_data, name)[:] = value.reshape(getattr(mj_data, name).shape)
    for call in calls:
        if call == "mj_step":
            functions.mj_step(mj_model, mj_data, nstep)
        else:
            getattr(functions, call)(mj_model, mj_data)
    return {name: np.asarray(getattr(mj_data, name)).ravel() for name in native.OUTPUTS}


def test_fields_a_program_does_not_compute_are_those_of_a_reset_world():
    """Worlds alternate between a program that computes every field and ``mj_step1``,
    which computes no forces and no acceleration-stage sensors: those come back zero,
    whatever world ran before on the thread, as on a fresh ``mjData``."""
    mj_model, (sim, ctx), n = model(), sim_and_context(), 32
    with jax.enable_x64(True):
        qvel = jnp.linspace(-1.0, 1.0, n)[:, None] * jnp.ones(mj_model.nv)
        qpos = jnp.tile(jnp.asarray(mj_model.qpos0), (n, 1))
        data = jax.vmap(sim.init)(qpos, qvel)
        ctrl = jnp.linspace(-1.0, 1.0, n)[:, None] * jnp.ones(mj_model.nu)
        data = jax.vmap(lambda d, u: sim.step(d, u, 3))(data, ctrl)
        inputs = jax.vmap(sim._step_inputs)(data, ctrl)
        full = native.Program((("mj_step", 2), ("mj_rnePostConstraint", 1)), STEP_INPUTS)
        step1 = native.Program((("mj_step1", 1),), STEP_INPUTS)
        flag = (jnp.arange(n) % 2).astype(jnp.float64)

        def run(f: jax.Array, *x: jax.Array) -> list[jax.Array]:
            return native.call(ctx, full, x, sim._shapes(), (f, step1, x))

        outs = jax.jit(jax.vmap(run))(flag, *inputs)
    for i in range(n):
        state = {name: np.asarray(x)[i] for name, x in zip(STEP_INPUTS, inputs, strict=True)}
        calls = ("mj_step1",) if i % 2 else ("mj_step", "mj_rnePostConstraint")
        theirs = host_world(calls, state, 2)
        for name, ours in zip(native.OUTPUTS, outs, strict=True):
            np.testing.assert_array_equal(
                np.asarray(ours[i]).ravel(), theirs[name], err_msg=f"{name} of world {i}"
            )
    odd = np.asarray(outs[native.OUTPUTS.index("qfrc_actuator")])[1::2]
    assert (odd == 0).all() and (
        np.asarray(outs[native.OUTPUTS.index("cfrc_ext")])[1::2] == 0
    ).all()


def boxes(version: str | None, tmp_path: Path) -> physics.Mujoco:
    """Ten boxes that fall onto a floor, stepped by a release, ending steps with ``mj_step1``."""
    bodies = "".join(
        f'<body pos="{i} 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
        for i in range(10)
    )
    xml = f'<mujoco><worldbody>{bodies}<geom type="plane" size="50 50 .1"/></worldbody></mujoco>'
    installed = structs.MjModel.from_xml_string(xml)
    if version is None:
        return physics.Mujoco(installed, contact_forces=True, step1=True)
    path = tmp_path / "boxes.xml"
    path.write_text(xml)
    return physics.Mujoco(installed, contact_forces=True, step1=True, engine=Engine(version, path))


@pytest.mark.parametrize("version", [None, *SHIPPED])
def test_every_world_steps_as_it_would_alone(version, tmp_path):
    """Worlds that restart and worlds in contact interleave on each thread; whatever the
    order, each world returns what it returns alone."""
    sim, n = boxes(version, tmp_path), 12
    with jax.enable_x64(True):
        heights = jnp.linspace(0.05, 0.3, n)
        qpos = jnp.tile(jnp.array([0, 0, 0.0, 1, 0, 0, 0]), (n, 10))
        qpos = qpos.at[:, 2::7].set(heights[:, None] + 0.1 * jnp.arange(10) / 10)
        qpos = qpos.at[:, 0::7].set(jnp.arange(10, dtype=float))
        qvel = jnp.zeros((n, 60))
        data = jax.vmap(sim.init)(qpos, qvel)
        data = jax.vmap(lambda d: sim.step(d, jnp.zeros(0), 20))(data)
        done = jnp.arange(n) % 3 == 0

        @jax.jit
        def run(d: Any, f: jax.Array, q: jax.Array, v: jax.Array) -> Any:
            return jax.vmap(lambda *x: sim.step_or_init(x[0], jnp.zeros(0), 5, *x[1:]))(d, f, q, v)

        def take(idx: Any) -> Any:
            return run(*jax.tree.map(lambda x: x[idx], (data, done, qpos, qvel)))

        batch, reverse = take(slice(None)), take(slice(None, None, -1))
        alone = [take(slice(i, i + 1)) for i in range(n)]
    assert np.asarray(batch.cfrc_ext)[~np.asarray(done)].any()
    for name in (*FIELDS, "native"):
        ours = np.asarray(getattr(batch, name))
        np.testing.assert_array_equal(ours, np.asarray(getattr(reverse, name))[::-1], err_msg=name)
        for i in range(n):
            np.testing.assert_array_equal(
                ours[i], np.asarray(getattr(alone[i], name))[0], err_msg=f"{name} of world {i}"
            )
    np.testing.assert_array_equal(np.asarray(batch.cfrc_ext)[np.asarray(done)], 0.0)


@pytest.mark.parametrize("version", [None, *SHIPPED])
def test_a_world_whose_state_goes_bad_fails_the_call(version, tmp_path):
    """MuJoCo resets a world whose velocity is not a number and warns; the call fails,
    naming the warning and the world, instead of returning the reset world."""
    sim, n = boxes(version, tmp_path), 4
    with jax.enable_x64(True):
        qpos = jnp.tile(jnp.array([0, 0, 0.3, 1, 0, 0, 0]), (n, 10))
        qpos = qpos.at[:, 0::7].set(jnp.arange(10, dtype=float))
        data = jax.vmap(sim.init)(qpos, jnp.zeros((n, 60)))
        step = jax.jit(jax.vmap(lambda d: sim.step(d, jnp.zeros(0), 5)))
        bad = dataclasses.replace(data, qvel=data.qvel.at[2, 7].set(jnp.nan))
        with pytest.raises(
            Exception, match=r"MuJoCo warning in world 2, from time 0: mjWARN_BADQVEL"
        ):
            jax.block_until_ready(step(bad))
        after = step(data)
    assert np.isfinite(np.asarray(after.qpos)).all() and (np.asarray(after.time) > 0).all()


def test_a_bad_control_fails_the_call():
    """MuJoCo ignores a control that is not a number and warns; the call fails."""
    sim, _ = sim_and_context()
    with jax.enable_x64(True):
        data = sim.init(jnp.asarray(model().qpos0), jnp.zeros(model().nv))
        with pytest.raises(Exception, match="MuJoCo warning in world 0.*mjWARN_BADCTRL"):
            jax.block_until_ready(sim.step(data, jnp.array([jnp.nan]), 1))


BODY = '<worldbody><body><joint name="j" type="hinge"/><geom size=".1"/></body></worldbody>'


@pytest.mark.parametrize(
    ("xml", "match"),
    [
        (f'{BODY}<actuator><motor joint="j" delay="0.01" nsample="3"/></actuator>', "delay"),
        (f'{BODY}<sensor><jointpos joint="j" delay="0.01" nsample="3"/></sensor>', "delay"),
        (f'<option><flag sleep="enable"/></option>{BODY}', "sleep"),
        (f'<option integrator="discrete"><flag ipc="enable"/></option>{BODY}', "IPC"),
    ],
)
def test_a_model_with_state_the_programs_drop_is_refused(xml, match):
    mj_model = structs.MjModel.from_xml_string(f"<mujoco>{xml}</mujoco>")
    sim = physics.Mujoco(mj_model)
    with pytest.raises(ValueError, match=f"do not carry between calls: .*{match}"):
        sim.init(jnp.zeros(mj_model.nq), jnp.zeros(mj_model.nv))


def test_a_plugin_that_keeps_its_state_in_act_steps_as_c_mujoco():
    """The PID plugin integrates its error into an activation, which steps carry."""
    plugin = (
        '<extension><plugin plugin="mujoco.pid"><instance name="pid">'
        '<config key="kp" value="4"/><config key="ki" value="2"/></instance></plugin>'
        f"</extension>{BODY}"
        '<actuator><plugin joint="j" plugin="mujoco.pid" instance="pid" actdim="1"/></actuator>'
    )
    mj_model = structs.MjModel.from_xml_string(f"<mujoco>{plugin}</mujoco>")
    assert mj_model.nplugin == 1 and mj_model.npluginstate == 0 and mj_model.na == 1
    with jax.enable_x64(True):
        sim = physics.Mujoco(mj_model)
        data = sim.init(jnp.zeros(1), jnp.zeros(1))
        mj_data = structs.MjData(mj_model)
        functions.mj_forward(mj_model, mj_data)
        step = jax.jit(sim.step, static_argnums=2)
        for t in range(10):
            data = step(data, jnp.array([0.5]), 3)
            mj_data.ctrl[:] = 0.5
            functions.mj_step(mj_model, mj_data, 3)
            for name in FIELDS:
                theirs = np.asarray(getattr(mj_data, name))
                ours = np.asarray(getattr(data, name)).reshape(theirs.shape)
                np.testing.assert_array_equal(ours, theirs, err_msg=f"{name} at step {t}")
