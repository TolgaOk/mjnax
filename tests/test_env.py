"""Tests of the physics backends, environment, and registry."""

from __future__ import annotations

import copy
import dataclasses
import functools
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _structs as structs
from mujoco.mjx.warp import types as warp_types

from mjnax.env import physics, registry
from mjnax.env.env import Box, Env, Physics, Spec, check_space

ASSET = Path(__file__).parents[1] / "mjnax" / "assets" / "pendulum.xml"
WARP = functools.partial(physics.MjxWarp, naconmax=256, njmax=128)
BACKENDS = [physics.Mjx, WARP, physics.Mujoco]
CONTACT_XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body pos="0 0 0.3">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
    <body pos="0.5 0 0.3">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

MOCAP_XML = """
<mujoco>
  <worldbody>
    <body name="target" mocap="true" pos="0.1 0.2 0.3">
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
    </body>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
</mujoco>
"""

#: A ball over a slab carried by a mocap body, which collide.
SLAB_XML = """
<mujoco>
  <worldbody>
    <body name="slab" mocap="true" pos="0 0 -1">
      <geom type="box" size="0.3 0.3 0.05"/>
    </body>
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

#: A point mass that two actuators push along fixed tendons, whose coefficients
#: (``wrap_prm``) set the direction each pushes, as in dm_control's point_mass.
TENDONS_XML = """
<mujoco>
  <option timestep="0.02"/>
  <worldbody>
    <body name="mass">
      <joint name="x" type="slide" axis="1 0 0" damping="1"/>
      <joint name="y" type="slide" axis="0 1 0" damping="1"/>
      <geom type="sphere" size="0.05" mass="0.3"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t1"><joint joint="x" coef="1"/><joint joint="y" coef="0"/></fixed>
    <fixed name="t2"><joint joint="x" coef="0"/><joint joint="y" coef="1"/></fixed>
  </tendon>
  <actuator>
    <motor tendon="t1" ctrllimited="true" ctrlrange="-1 1"/>
    <motor tendon="t2" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

#: A ball over a 3 x 3 height field, whose heights (``hfield_data``) start at zero.
TERRAIN_XML = """
<mujoco>
  <asset><hfield name="ground" nrow="3" ncol="3" size="1 1 0.5 0.1"/></asset>
  <worldbody>
    <geom type="hfield" hfield="ground"/>
    <body name="ball" pos="0 0 0.3">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

type Data = physics.Data[Any]
type Named = dict[str, jax.Array]


@dataclasses.dataclass(frozen=True)
class HoldTask:
    """Minimal task that applies the action as control and rewards the hinge angle."""

    frame_skip: int = 2

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Start at the model's reference pose with a random velocity."""
        qvel = jax.random.uniform(key, (phys.mj_model.nv,))
        return phys.init(jnp.asarray(phys.mj_model.qpos0), qvel)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Observe the generalized position and velocity."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Reward the change of the hinge angle."""
        return next_data.qpos[0] - data.qpos[0]

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class NamedTask:
    """Task with dictionary observations and actions."""

    frame_skip: int = 1

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Start at the model's reference pose at rest."""
        return phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))

    def ctrl(self, act: Named, /) -> jax.Array:
        """Apply the named torque as control."""
        return act["torque"]

    def obs(self, data: Data, /) -> Named:
        """Observe named position and velocity."""
        return {"qpos": data.qpos, "qvel": data.qvel}

    def reward(self, data: Data, act: Named, next_data: Data, /) -> jax.Array:
        """Penalize torque."""
        return -jnp.sum(act["torque"] ** 2)

    def term(self, data: Data, act: Named, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def make_env(backend: Any = physics.Mjx) -> Env[Data, jax.Array, jax.Array]:
    """Build the test environment on a backend."""
    mj_model = physics.load(ASSET)
    spec = Spec(
        name="test/Hold",
        obs=Box(shape=(2,)),
        act=Box(shape=(1,), low=-1.0, high=1.0),
        dt=2 * float(mj_model.opt.timestep),
        max_eps_len=None,
    )
    return Env(spec=spec, physics=backend(mj_model), task=HoldTask())


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_step_advances_time(backend):
    phys = backend(physics.load(ASSET))
    data = phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))
    data = jax.jit(phys.step, static_argnums=2)(data, jnp.zeros(phys.mj_model.nu), 3)
    assert np.isclose(float(data.time), 3 * phys.mj_model.opt.timestep)
    assert data.xmat.shape == (phys.mj_model.nbody, 3, 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_rejects_unimplemented_solver(backend):
    mj_model = physics.load(ASSET)
    mj_model.opt.solver = enums.mjtSolver.mjSOL_PGS
    cls = backend.func if isinstance(backend, functools.partial) else backend
    if enums.mjtSolver.mjSOL_PGS in cls.solvers:
        backend(mj_model)
    else:
        with pytest.raises(ValueError, match="PGS solver"):
            backend(mj_model)


def test_mjx_refuses_a_model_that_asks_for_the_no_slip_solver():
    """MJX's JAX implementation has no no-slip solver and would skip it silently."""
    mj_model = structs.MjModel.from_xml_string(CONTACT_XML)
    mj_model.opt.noslip_iterations = 4
    with pytest.raises(ValueError, match="Mjx does not implement the no-slip solver"):
        physics.Mjx(mj_model)
    WARP(mj_model)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_init_checks_shapes(backend):
    phys = backend(physics.load(ASSET))
    with pytest.raises(AssertionError):
        phys.init(jnp.zeros(phys.mj_model.nq + 1), jnp.zeros(phys.mj_model.nv))


@pytest.mark.parametrize("backend", BACKENDS)
def test_replace_writes_state_that_the_next_steps_keep(backend):
    phys = backend(structs.MjModel.from_xml_string(MOCAP_XML))
    target = phys.mj_model.body("target").id
    data = phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))
    np.testing.assert_allclose(data.mocap_pos, [[0.1, 0.2, 0.3]], atol=1e-7)
    moved = phys.replace(data, time=jnp.asarray(5.0), mocap_pos=jnp.array([[1.0, 2.0, 3.0]]))
    np.testing.assert_allclose(moved.mocap_pos, [[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(moved.xpos[target], [0.1, 0.2, 0.3], atol=1e-7)
    step = jax.jit(phys.step, static_argnums=2)
    for _ in range(2):
        moved = step(moved, jnp.zeros(phys.mj_model.nu), 1)
        np.testing.assert_allclose(moved.xpos[target], [1.0, 2.0, 3.0], atol=1e-6)
    assert np.isclose(float(moved.time), 5.0 + 2 * phys.mj_model.opt.timestep)
    np.testing.assert_allclose(moved.xanchor[0], [0.0, 0.0, 1.0], atol=1e-6)
    assert moved.geom_xmat.shape == (phys.mj_model.ngeom, 3, 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_init_writes_mocap_poses_before_the_forward_pass(backend):
    mj_model = structs.MjModel.from_xml_string(SLAB_XML)
    phys = backend(mj_model)
    pos, quat = np.array([[0.0, 0.0, 0.42]]), np.array([[np.cos(0.1), np.sin(0.1), 0.0, 0.0]])
    data = phys.init(
        jnp.asarray(mj_model.qpos0), jnp.zeros(mj_model.nv), mocap_pos=pos, mocap_quat=quat
    )
    mj_data = structs.MjData(mj_model)
    mj_data.mocap_pos[:], mj_data.mocap_quat[:] = pos, quat
    functions.mj_forward(mj_model, mj_data)
    assert mj_data.ncon > 0
    assert int(data.ncon) == mj_data.ncon
    for name in ("mocap_pos", "mocap_quat", "xpos", "xquat", "geom_xpos", "cfrc_ext"):
        np.testing.assert_allclose(
            getattr(data, name), getattr(mj_data, name), atol=1e-5, err_msg=name
        )
    rest = phys.init(jnp.asarray(mj_model.qpos0), jnp.zeros(mj_model.nv))
    np.testing.assert_allclose(rest.mocap_pos, [[0.0, 0.0, -1.0]])
    np.testing.assert_allclose(rest.mocap_quat, [[1.0, 0.0, 0.0, 0.0]])
    assert int(rest.ncon) == 0


#: A hinge driven by an actuator whose force follows its activation, a low-pass filter.
FILTER_XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <general joint="hinge" dyntype="filter" dynprm="0.1" gainprm="2" ctrllimited="true"
      ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


@pytest.mark.parametrize("backend", BACKENDS)
def test_init_writes_activations_before_the_forward_pass(backend):
    phys = backend(structs.MjModel.from_xml_string(FILTER_XML))
    zeros = jnp.zeros(1)
    data = phys.init(zeros, zeros, act=jnp.array([0.7]))
    np.testing.assert_allclose(data.act, [0.7], atol=1e-7)
    np.testing.assert_allclose(data.qfrc_actuator, [1.4], atol=1e-6)
    rest = phys.init(zeros, zeros)
    np.testing.assert_allclose(rest.act, [0.0])
    np.testing.assert_allclose(rest.qfrc_actuator, [0.0])
    with pytest.raises(AssertionError):
        phys.init(zeros, zeros, act=jnp.zeros(2))


@pytest.mark.parametrize("backend", BACKENDS)
def test_init_runs_its_forward_pass_under_its_disable_flags(backend):
    """As dm_control's ``after_reset``: no actuator forces at the start, while the
    activations stay for the steps, which run with the model's flags."""
    mj_model = structs.MjModel.from_xml_string(FILTER_XML)
    actuation = int(enums.mjtDisableBit.mjDSBL_ACTUATION)
    plain, after_reset = backend(mj_model), backend(mj_model, init_disable=actuation)
    zeros, act = jnp.zeros(1), jnp.array([0.7])
    start = after_reset.init(zeros, zeros, act=act)
    np.testing.assert_allclose(start.act, [0.7], atol=1e-7)
    np.testing.assert_allclose(start.qfrc_actuator, [0.0])
    step = jax.jit(lambda p, d: p.step(d, jnp.zeros(1), 3), static_argnums=0)
    stepped = step(after_reset, start)
    np.testing.assert_allclose(stepped.qpos, step(plain, plain.init(zeros, zeros, act=act)).qpos)
    assert abs(float(stepped.qpos[0])) > 0
    assert int(mj_model.opt.disableflags) & actuation == 0


def test_a_restart_runs_its_forward_pass_under_the_disable_flags():
    with jax.enable_x64(True):
        mj_model = structs.MjModel.from_xml_string(FILTER_XML)
        phys = physics.Mujoco(mj_model, init_disable=int(enums.mjtDisableBit.mjDSBL_ACTUATION))
        zeros = jnp.zeros((2, 1))
        data = jax.vmap(lambda q: phys.init(q, q))(zeros)
        fused = jax.vmap(
            lambda d, f, q: phys.step_or_init(d, jnp.ones(1), 2, f, q, q, act=jnp.array([0.7]))
        )(data, jnp.array([True, False]), zeros)
        np.testing.assert_allclose(fused.act[0], [0.7])
        np.testing.assert_allclose(fused.qfrc_actuator[0], [0.0])
        assert abs(float(fused.qfrc_actuator[1, 0])) > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_init_checks_mocap_shapes(backend):
    phys = backend(structs.MjModel.from_xml_string(SLAB_XML))
    qpos, qvel = jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv)
    with pytest.raises(AssertionError):
        phys.init(qpos, qvel, mocap_pos=jnp.zeros((2, 3)))
    with pytest.raises(AssertionError):
        phys.init(qpos, qvel, mocap_quat=jnp.zeros(4))


def _written(mj_model: structs.MjModel, **fields: np.ndarray) -> structs.MjModel:
    """A copy of ``mj_model`` with model fields written, as dm_control writes them."""
    written = copy.deepcopy(mj_model)
    for name, value in fields.items():
        getattr(written, name)[:] = value
    return written


def _c_mujoco(
    mj_model: structs.MjModel, ctrl: np.ndarray, steps: int, qpos: np.ndarray | None = None
) -> structs.MjData:
    """C MuJoCo's data after ``mj_forward`` at ``qpos``, then ``steps`` steps under ``ctrl``."""
    mj_data = structs.MjData(mj_model)
    if qpos is not None:
        mj_data.qpos[:] = qpos
    functions.mj_forward(mj_model, mj_data)
    mj_data.ctrl[:] = ctrl
    functions.mj_step(mj_model, mj_data, steps)
    return mj_data


def test_each_world_steps_with_its_own_model_fields():
    mj_model = structs.MjModel.from_xml_string(TENDONS_XML)
    phys = physics.Mujoco(mj_model)
    prms = np.array([[0.6, 0.8, -0.8, 0.6], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    ctrl = np.array([0.5, -0.3])
    qpos, qvel = jnp.zeros((3, mj_model.nq)), jnp.zeros((3, mj_model.nv))
    data = jax.vmap(lambda q, v, p: phys.init(q, v, model_fields={"wrap_prm": p}))(
        qpos, qvel, jnp.asarray(prms)
    )
    step = jax.jit(jax.vmap(lambda d: phys.step(d, jnp.asarray(ctrl), 10)))
    for _ in range(2):
        data = step(data)
    for k, prm in enumerate(prms):
        reference = _c_mujoco(_written(mj_model, wrap_prm=prm), ctrl, 20)
        np.testing.assert_allclose(data.qpos[k], reference.qpos, atol=1e-5, err_msg=str(k))
        np.testing.assert_allclose(data.qfrc_actuator[k], reference.qfrc_actuator, atol=1e-5)
        np.testing.assert_allclose(data.model_fields["wrap_prm"][k], prm, atol=1e-7)
    fresh = phys.snapshot(jax.tree.map(lambda x: x[0], data))
    chosen = phys.where(jnp.bool_(True), fresh, jax.tree.map(lambda x: x[1], data))
    np.testing.assert_allclose(chosen.model_fields["wrap_prm"], prms[0], atol=1e-7)


def test_a_restart_takes_its_own_model_fields_in_the_step():
    with jax.enable_x64(True):
        mj_model = structs.MjModel.from_xml_string(TENDONS_XML)
        phys = physics.Mujoco(mj_model)
        prms = jnp.array([[0.6, 0.8, -0.8, 0.6], [0.0, 1.0, 1.0, 0.0]])
        zeros = jnp.zeros((2, mj_model.nq))
        data = jax.vmap(lambda q, p: phys.init(q, q, model_fields={"wrap_prm": p}))(zeros, prms)
        done = jnp.array([True, False])
        ctrl = jnp.asarray([[0.5, -0.3]] * 2)
        fused = jax.vmap(
            lambda d, c, f, q, p: phys.step_or_init(d, c, 5, f, q, q, model_fields={"wrap_prm": p})
        )(data, ctrl, done, zeros, prms[::-1])
        np.testing.assert_array_equal(fused.model_fields["wrap_prm"], prms[::-1].at[1].set(prms[1]))
        reference = _c_mujoco(
            _written(mj_model, wrap_prm=np.asarray(prms[1])), np.asarray(ctrl[1]), 5
        )
        np.testing.assert_array_equal(fused.qpos[1], reference.qpos)
        np.testing.assert_array_equal(fused.qpos[0], zeros[0])


def test_a_world_without_model_fields_runs_the_models_own():
    """Worlds of one model share each thread's copy of it; a world that wrote a model field
    leaves no trace in the worlds after it that do not carry the field."""
    with jax.enable_x64(True):
        mj_model = structs.MjModel.from_xml_string(TENDONS_XML)
        ctrl = jnp.array([0.5, -0.3])
        carrier, plain = physics.Mujoco(mj_model), physics.Mujoco(mj_model)
        zeros = jnp.zeros(mj_model.nq)
        moved = carrier.init(zeros, zeros, model_fields={"wrap_prm": jnp.array([0, 1, 1, 0])})
        carrier.step(moved, ctrl, 5)
        stepped = plain.step(plain.init(zeros, zeros), ctrl, 5)
        np.testing.assert_array_equal(stepped.qpos, _c_mujoco(mj_model, np.asarray(ctrl), 5).qpos)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
def test_mjx_refuses_model_fields_it_holds_static(backend):
    phys = backend(structs.MjModel.from_xml_string(TENDONS_XML))
    zeros = jnp.zeros(phys.mj_model.nq)
    with pytest.raises(ValueError, match="own wrap_prm: MJX holds it as a static numpy array"):
        phys.init(zeros, zeros, model_fields={"wrap_prm": jnp.array([0.0, 1.0, 1.0, 0.0])})


@pytest.mark.parametrize("backend", [physics.Mjx, physics.Mujoco])
def test_each_world_collides_with_its_own_terrain(backend):
    """The Mujoco backend against C MuJoCo, Mjx against itself on the written model, since
    its height field collisions differ from C MuJoCo's."""
    with jax.enable_x64(True):
        mj_model = structs.MjModel.from_xml_string(TERRAIN_XML)
        phys = backend(mj_model)
        flat, bump = np.zeros(9), np.zeros(9)
        bump[4] = 0.5
        qpos = jnp.tile(jnp.asarray(mj_model.qpos0), (2, 1))
        terrains = jnp.asarray(np.stack([flat, bump]))
        data = jax.vmap(
            lambda q, h: phys.init(q, jnp.zeros(mj_model.nv), model_fields={"hfield_data": h})
        )(qpos, terrains)
        data = jax.jit(jax.vmap(lambda d: phys.step(d, jnp.zeros(0), 25)))(data)
        for k, heights in enumerate((flat, bump)):
            written = _written(mj_model, hfield_data=heights)
            if backend is physics.Mujoco:
                reference = _c_mujoco(written, np.zeros(0), 25)
            else:
                alone = backend(written)
                start = alone.init(qpos[k], jnp.zeros(mj_model.nv))
                reference = alone.step(start, jnp.zeros(0), 25)
            np.testing.assert_allclose(data.qpos[k], reference.qpos, atol=1e-9, err_msg=str(k))
            assert int(data.ncon[k]) == int(reference.ncon)
        assert data.qpos[1, 2] > data.qpos[0, 2] + 0.04


def test_mjx_warp_refuses_model_fields_that_mujoco_warp_cannot_batch():
    phys = WARP(structs.MjModel.from_xml_string(TERRAIN_XML))
    qpos, qvel = jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv)
    with pytest.raises(ValueError, match="own hfield_data: mujoco_warp does not batch it"):
        phys.init(qpos, qvel, model_fields={"hfield_data": jnp.zeros(9)})


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_world_carries_only_allowed_model_fields(backend):
    phys = backend(structs.MjModel.from_xml_string(TENDONS_XML))
    zeros = jnp.zeros(phys.mj_model.nq)
    with pytest.raises(ValueError, match="own values of only hfield_data, wrap_prm, not body_mass"):
        phys.init(zeros, zeros, model_fields={"body_mass": jnp.ones(2)})


def _dot_precisions(jaxpr: Any) -> list[Any]:
    """Precisions of every matrix product in ``jaxpr`` and the jaxprs nested in it."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            found.append(eqn.params["precision"])
        for value in eqn.params.values():
            for item in value if isinstance(value, tuple | list) else (value,):
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    found += _dot_precisions(inner)
    return found


def test_mjx_runs_its_physics_at_full_matmul_precision():
    """JAX would compute float32 products on GPUs in TF32, with 10 mantissa bits, which
    turns dmc/Swimmer15 NaN within a step."""
    mj_model = structs.MjModel.from_xml_string(CONTACT_XML)
    phys = physics.Mjx(mj_model, contact_forces=True, step1=True)
    qpos, qvel = jnp.asarray(mj_model.qpos0), jnp.zeros(mj_model.nv)
    data = phys.init(qpos, qvel)
    jaxprs = [
        jax.make_jaxpr(phys.init)(qpos, qvel),
        jax.make_jaxpr(lambda d: phys.step(d, jnp.zeros(mj_model.nu), 2))(data),
    ]
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
    for jaxpr in jaxprs:
        precisions = _dot_precisions(jaxpr.jaxpr)
        assert precisions
        assert all(p == highest for p in precisions), set(map(str, precisions))


def test_mjx_matches_mujoco_in_float64():
    with jax.enable_x64(True):
        mj_model = physics.load(ASSET)
        mjx_backend, mujoco = physics.Mjx(mj_model), physics.Mujoco(mj_model)
        qpos, qvel, ctrl = jnp.array([0.3]), jnp.array([-0.5]), jnp.array([0.7])
        data_a, data_b = mjx_backend.init(qpos, qvel), mujoco.init(qpos, qvel)
        for _ in range(25):
            data_a = mjx_backend.step(data_a, ctrl, 4)
            data_b = mujoco.step(data_b, ctrl, 4)
        for name in physics.STATE + physics.DERIVED:
            np.testing.assert_allclose(
                getattr(data_a, name), getattr(data_b, name), atol=1e-10, err_msg=name
            )


@pytest.mark.parametrize(
    ("backend", "x64", "atol"), [(physics.Mjx, True, 1e-8), (WARP, False, 1e-4)]
)
def test_contact_forces_match_mujoco(backend, x64, atol):
    with jax.enable_x64(x64):
        mj_model = structs.MjModel.from_xml_string(CONTACT_XML)
        phys = backend(mj_model, contact_forces=True)
        reference = physics.Mujoco(mj_model, contact_forces=True)
        qpos = np.tile(mj_model.qpos0, (3, 1))
        qpos[:, 2] -= np.array([0.0, 0.1, 0.2])
        qpos = qpos.astype(np.float32)

        def rollout(phys: Physics[Data]) -> Data:
            """Drop the bodies from three float32-representable heights for 40 steps."""
            data = jax.vmap(phys.init)(jnp.asarray(qpos), jnp.zeros((3, mj_model.nv)))
            return jax.vmap(lambda d: phys.step(d, jnp.zeros(0), 40))(data)

        data, expected = jax.jit(rollout, static_argnums=0)(phys), rollout(reference)
        assert float(jnp.abs(expected.cfrc_ext).max()) > 5.0
        np.testing.assert_allclose(data.qpos, expected.qpos, atol=atol)
        np.testing.assert_allclose(data.cfrc_ext, expected.cfrc_ext, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_casts_inputs_to_its_precision(backend):
    with jax.enable_x64(True):
        phys = backend(physics.load(ASSET))
        data = phys.init(jnp.zeros(1, jnp.float32), jnp.zeros(1, jnp.float32))
        stepped = jax.jit(phys.step, static_argnums=2)(data, jnp.ones(1, jnp.float32), 2)
        assert stepped.qpos.dtype == data.qpos.dtype


def test_mujoco_keeps_float64_in_callbacks():
    mj_model = physics.load(ASSET)
    expected = []
    for angle in (0.1, 0.3):
        mj_data = structs.MjData(mj_model)
        mj_data.qpos[:] = angle
        mj_data.ctrl[:] = 0.7
        functions.mj_step(mj_model, mj_data, 6)
        expected.append(mj_data.qpos.copy())
    with jax.enable_x64(True):
        phys = physics.Mujoco(mj_model)
        step = lambda d, _: (phys.step(d, jnp.array([0.7]), 2), None)  # noqa: E731
        rollout = lambda q: jax.lax.scan(step, phys.init(q, jnp.zeros(1)), None, length=3)[0]  # noqa: E731
        data = jax.vmap(rollout)(jnp.array([[0.1], [0.3]]))
        assert data.qpos.dtype == jnp.float64
        np.testing.assert_array_equal(data.qpos, np.array(expected))


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
def test_backend_builds_inside_jit(backend):
    phys = backend(physics.load(ASSET))
    qpos, qvel = jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv)
    data = jax.jit(phys.init)(qpos, qvel)
    data = jax.jit(phys.step, static_argnums=2)(data, jnp.zeros(phys.mj_model.nu), 2)
    assert np.isfinite(np.asarray(data.qpos)).all()


BOXES = (
    '<mujoco><worldbody><geom type="plane" size="5 5 .1"/>'
    + "".join(
        f'<body pos="{i} 0 .09"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
        for i in range(3)
    )
    + "</worldbody></mujoco>"
)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ncon_counts_contacts_as_mujoco(backend):
    """Worlds with three, two, one, and no boxes on the floor, alone, in a batch, in a nested
    batch, carried between steps, and selected by ``where``."""
    mj_model = structs.MjModel.from_xml_string(BOXES)
    qpos = np.tile(np.asarray(mj_model.qpos0), (4, 1))
    for world, lifted in enumerate(([], [2], [2, 9], [2, 9, 16])):
        qpos[world, lifted] = 1.0
    expected = []
    for q in qpos:
        mj_data = structs.MjData(mj_model)
        mj_data.qpos[:] = q
        functions.mj_forward(mj_model, mj_data)
        expected.append(mj_data.ncon)
    assert expected == [12, 8, 4, 0]
    sim = backend(mj_model)
    qvel = jnp.zeros((4, mj_model.nv))
    one = sim.init(jnp.asarray(qpos[0]), qvel[0])
    batch = jax.jit(jax.vmap(sim.init))(jnp.asarray(qpos), qvel)
    nested = jax.jit(jax.vmap(jax.vmap(sim.init)))(
        jnp.asarray(qpos).reshape(2, 2, -1), qvel.reshape(2, 2, -1)
    )
    carried = jax.vmap(sim.attach)(jax.vmap(sim.detach)(batch))
    reverse = jax.jit(jax.vmap(sim.init))(jnp.asarray(qpos[::-1]), qvel)
    mixed = jax.vmap(sim.where)(jnp.array([True, False, True, False]), batch, reverse)
    assert one.ncon.dtype == jnp.int32 and int(one.ncon) == 12
    assert np.asarray(batch.ncon).tolist() == expected
    assert np.asarray(nested.ncon).ravel().tolist() == expected
    assert np.asarray(carried.ncon).tolist() == expected
    assert np.asarray(mixed.ncon).tolist() == [12, 4, 4, 12]


@pytest.mark.parametrize("backend", BACKENDS)
def test_where_resets_some_worlds_of_a_batch(backend):
    mj_model = structs.MjModel.from_xml_string(CONTACT_XML)
    phys = backend(mj_model, contact_forces=True)
    qpos = jnp.tile(jnp.asarray(mj_model.qpos0), (4, 1)).at[:, 2].add(-jnp.linspace(0, 0.2, 4))
    init = jax.jit(jax.vmap(phys.init))
    step = jax.jit(jax.vmap(lambda d: phys.step(d, jnp.zeros(0), 20)))
    done = jnp.array([True, False, True, False])
    fresh = init(qpos, jnp.zeros((4, mj_model.nv)))
    running = step(fresh)
    merged = step(jax.jit(jax.vmap(phys.where))(done, fresh, running))
    expected = jax.tree.map(
        lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
        (running.qpos, running.cfrc_ext),
        (step(running).qpos, step(running).cfrc_ext),
    )
    np.testing.assert_allclose(merged.qpos, expected[0], atol=1e-5)
    np.testing.assert_allclose(merged.cfrc_ext, expected[1], atol=1e-3)


def test_env_where_selects_reset_state():
    env = make_env()
    keys = jax.random.split(jax.random.key(0), 2)
    reset_state = jax.vmap(env.init)(keys)
    _, state = jax.vmap(env.step)(keys, jnp.ones((2, 1)), reset_state)
    merged = jax.vmap(env.where)(jnp.array([True, False]), reset_state, state)
    np.testing.assert_allclose(
        env.obs(jax.tree.map(lambda x: x[0], merged)),
        env.obs(jax.tree.map(lambda x: x[0], reset_state)),
    )
    np.testing.assert_allclose(
        env.obs(jax.tree.map(lambda x: x[1], merged)), env.obs(jax.tree.map(lambda x: x[1], state))
    )
    with pytest.raises(AssertionError):
        env.where(jnp.array([True]), reset_state, state)


def test_warp_computes_in_float32_under_x64():
    with jax.enable_x64(True):
        phys = WARP(physics.load(ASSET))
        data = phys.init(jnp.array([0.3]), jnp.array([-0.5]))
        data = phys.step(data, jnp.array([0.7]), 4)
        assert data.qpos.dtype == jnp.float32
        assert np.isfinite(np.asarray(data.qpos)).all()


def test_warp_allocates_requested_buffers():
    phys = physics.MjxWarp(structs.MjModel.from_xml_string(CONTACT_XML), naconmax=7, njmax=11)
    data = phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))
    impl = data.native._impl
    assert isinstance(impl, warp_types.DataWarp)
    assert (impl.naconmax, impl.njmax) == (7, 11)


def test_boxes_touch_on_warp_as_on_c_mujoco():
    """A box resting on another, overlapping it by 1e-5, touches it at four corners."""
    box = '<geom type="box" size=".02 .02 .02"/>'
    body = f'<body><joint type="slide" axis="0 0 1"/>{box}</body>'
    mj_model = structs.MjModel.from_xml_string(
        f"<mujoco><worldbody>{box}{body}</worldbody></mujoco>"
    )
    mj_data = structs.MjData(mj_model)
    phys = physics.MjxWarp(mj_model, naconmax=8, njmax=32)
    for overlap in (1e-5, 1e-3):
        mj_data.qpos[:] = 0.04 - overlap
        functions.mj_forward(mj_model, mj_data)
        data = phys.init(jnp.array(mj_data.qpos), jnp.zeros(1))
        assert int(data.ncon) == mj_data.ncon == 4, overlap


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_ctrl_steps_a_batch_of_worlds(backend):
    phys = backend(physics.load(ASSET))
    qpos = jnp.linspace(0.0, 1.0, 3)[:, None]
    data = jax.vmap(phys.init)(qpos, jnp.zeros((3, 1)))
    step = jax.jit(jax.vmap(phys.step, in_axes=(0, None, None)), static_argnums=2)
    stepped = step(data, jnp.ones(1), 2)
    np.testing.assert_array_equal(stepped.ctrl, jnp.ones((3, 1), stepped.ctrl.dtype))
    single = jax.jit(phys.step, static_argnums=2)(phys.init(qpos[1], jnp.zeros(1)), jnp.ones(1), 2)
    np.testing.assert_array_equal(stepped.qpos[1], single.qpos)


@pytest.mark.parametrize("backend", BACKENDS)
def test_donating_data_keeps_its_inputs_and_init_usable(backend):
    phys = backend(structs.MjModel.from_xml_string(CONTACT_XML))
    qpos, qvel = jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv)
    time = jnp.asarray(0.5, phys.init(qpos, qvel).time.dtype)
    data = phys.replace(phys.init(qpos, qvel), time=time)
    step = jax.jit(phys.step, static_argnums=2, donate_argnums=0)
    jax.block_until_ready(step(data, jnp.zeros(phys.mj_model.nu), 1))
    np.testing.assert_array_equal(phys.init(qpos, qvel).qpos, qpos)
    assert float(time) == 0.5


def test_warp_requires_buffer_sizes():
    with pytest.raises(TypeError, match="naconmax"):
        physics.MjxWarp(physics.load(ASSET))  # ty: ignore[missing-argument]


@pytest.mark.parametrize("backend", BACKENDS)
def test_env_step_returns_transition_matching_spec(backend):
    env = make_env(backend)
    key = jax.random.key(0)
    obs, state = env.reset(key, env.init(key))
    out, state = jax.jit(env.step)(key, jnp.ones(1), state)
    assert isinstance(out, Env.Step)
    check_space(obs, env.spec.obs)
    check_space(out.nobs, env.spec.obs)
    assert out.rew.shape == () and out.term.dtype == jnp.bool_
    assert not bool(out.trun)
    np.testing.assert_allclose(env.obs(state), out.nobs)


def test_env_step_rejects_wrong_action_shape():
    env = make_env()
    state = env.init(jax.random.key(0))
    with pytest.raises(AssertionError):
        env.step(jax.random.key(1), jnp.ones(2), state)


def test_env_reset_depends_on_key():
    env = make_env()
    obs_a, _ = env.reset(jax.random.key(0), env.init(jax.random.key(0)))
    obs_b, _ = env.reset(jax.random.key(1), env.init(jax.random.key(0)))
    obs_c, _ = env.reset(jax.random.key(0), env.init(jax.random.key(2)))
    assert not np.allclose(obs_a, obs_b)
    np.testing.assert_allclose(obs_a, obs_c)


@pytest.mark.parametrize("backend", BACKENDS)
def test_env_vectorizes_over_worlds(backend):
    env = make_env(backend)
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    out, state = jax.jit(jax.vmap(env.step))(keys, jnp.zeros((4, 1)), state)
    assert out.nobs.shape == (4, 2)
    assert out.rew.shape == (4,)


def test_env_accepts_pytree_spaces():
    mj_model = physics.load(ASSET)
    spec = Spec(
        name="test/Named",
        obs={"qpos": Box(shape=(1,)), "qvel": Box(shape=(1,))},
        act={"torque": Box(shape=(1,), low=-1.0, high=1.0)},
        dt=float(mj_model.opt.timestep),
        max_eps_len=None,
    )
    env = Env(spec=spec, physics=physics.Mjx(mj_model), task=NamedTask())
    key = jax.random.key(0)
    out, _ = jax.jit(env.step)(key, {"torque": jnp.ones(1)}, env.init(key))
    check_space(out.nobs, spec.obs)
    unnamed: Any = jnp.ones(1)
    with pytest.raises(AssertionError):
        env.step(key, unnamed, env.init(key))


def test_box_rejects_bounds_that_do_not_broadcast():
    with pytest.raises(ValueError):
        Box(shape=(2,), low=np.zeros(3))


def test_make_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown environment"):
        registry.make("unknown/Env-v0")


def test_make_overrides_recipe_fields_without_changing_default():
    env = registry.make("mjnax/Pendulum-v0", frame_skip=2, backend=physics.Mujoco)
    assert np.isclose(env.spec.dt, 2 * env.physics.mj_model.opt.timestep)
    assert isinstance(env.physics, physics.Mujoco)
    default = registry.make("mjnax/Pendulum-v0")
    assert np.isclose(default.spec.dt, 4 * default.physics.mj_model.opt.timestep)
    assert isinstance(default.physics, physics.Mjx)


def test_make_rejects_unknown_override():
    with pytest.raises(TypeError):
        registry.make("mjnax/Pendulum-v0", unknown=1)


def _model_bytes(mj_model: structs.MjModel) -> bytes:
    """Binary serialization of a model."""
    buffer = np.zeros(functions.mj_sizeModel(mj_model), np.uint8)
    functions.mj_saveModel(mj_model, None, buffer)
    return buffer.tobytes()


@pytest.mark.parametrize("name", registry.names())
def test_recipe_model_compiles_from_its_spec(name):
    mj_model = registry.recipe(name).mj_model
    assert _model_bytes(physics.spec_of(mj_model).compile()) == _model_bytes(mj_model)


def test_spec_of_needs_a_model_compiled_by_mjnax():
    with pytest.raises(ValueError, match="not compiled by mjnax"):
        physics.spec_of(structs.MjModel.from_xml_string("<mujoco/>"))


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
def test_mjx_view_fields_are_not_separate_leaves(backend):
    phys = backend(physics.load(ASSET))
    data = phys.init(jnp.zeros(1), jnp.zeros(1))
    assert len(jax.tree.leaves(data)) == len(jax.tree.leaves(data.native)) + 1  # and ncon
    stepped = jax.jit(lambda d: phys.step(d, jnp.ones(1), 2))(data)
    assert stepped.qpos is stepped.native.qpos
    np.testing.assert_array_equal(jax.tree.map(lambda x: x, stepped).xpos, stepped.xpos)


def test_mujoco_view_fields_stay_leaves():
    phys = physics.Mujoco(physics.load(ASSET))
    data = phys.init(jnp.zeros(1), jnp.zeros(1))
    assert len(jax.tree.leaves(data)) == len(physics.STATE + physics.DERIVED) + 1


def test_field_replaced_alone_stays_a_leaf():
    phys = physics.Mjx(physics.load(ASSET))
    data = phys.init(jnp.zeros(1), jnp.zeros(1))
    moved = dataclasses.replace(data, qpos=jnp.ones(1))
    assert len(jax.tree.leaves(moved)) == len(jax.tree.leaves(data)) + 1
    np.testing.assert_array_equal(jax.tree.map(lambda x: x, moved).qpos, jnp.ones(1))
    np.testing.assert_array_equal(jax.tree.map(lambda x: x, moved).native.qpos, jnp.zeros(1))


@pytest.mark.parametrize("backend", BACKENDS)
def test_donated_steps_match_undonated_steps(backend):
    env = make_env(backend)
    keys = jax.random.split(jax.random.key(0), 3)
    step = jax.vmap(lambda k, s: env.step(k, jnp.ones(1), s)[1])
    plain, donated = jax.jit(step), jax.jit(step, donate_argnums=1)
    a = b = jax.vmap(env.init)(keys)
    b = jax.tree.map(jnp.copy, b)
    for _ in range(3):
        a, b = plain(keys, a), donated(keys, b)
    np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
    np.testing.assert_array_equal(a.data.xpos, b.data.xpos)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
def test_flattening_mjx_data_reads_no_deprecated_fields(backend):
    data = backend(physics.load(ASSET)).init(jnp.zeros(1), jnp.zeros(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        leaves, treedef = jax.tree.flatten(data)
        jax.tree.unflatten(treedef, leaves)
