"""Tests of tasks stepped on pinned MuJoCo engines.

The fixtures replay recorded trajectories: Minari's own episodes for MuJoCo 3.1.6 and 3.2.3,
gym 0.23.1 on mujoco-py with MuJoCo 2.1.0 for the D4RL tasks, and Gymnasium 1.4.0 on
MuJoCo 2.3.7 for the Gymnasium v4 tasks. Observations are compared bit for bit on Linux
x86_64, the platform all were recorded on, and to floating-point rounding elsewhere; there,
the v4 observations may differ by one unit in the last place, as XLA rounds sines and
cosines differently from numpy.
"""

import copy
import ctypes
import gc
import json
import platform
import sys
import threading
import weakref
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import jax.random as jrd
import mjnax_engines
import numpy as np
import pytest
from mujoco import _enums as enums
from mujoco import _structs as structs

import mjnax.data
import mjnax.env
from mjnax.env import native, physics
from mjnax.env.engine import Engine
from mjnax.env.env import Box

DATA = Path(__file__).parent / "data"
SHIPPED = mjnax_engines.versions()
EXACT = sys.platform == "linux" and platform.machine() == "x86_64"
MINARI = json.loads((DATA / "minari_engines.json").read_text())["cases"]
MUJOCO_PY = json.loads((DATA / "mujoco210_engines.json").read_text())["cases"]
GYMNASIUM_V4 = json.loads((DATA / "gymnasium237_engines.json").read_text())["cases"]


def _case_id(case: dict) -> str:
    """Test id of a Gymnasium v4 case from its env, seed, and options."""
    options = [f"{key}={value}" for key, value in case["env_kwargs"].items() if key != "engine"]
    return ",".join([case["env"], f"seed={case['seed']}", *options])


def _replay(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observations, rewards, and terminations of a case's actions from its reset state,
    in float64."""
    engine = case["env_kwargs"]["engine"]
    if engine not in SHIPPED:
        pytest.skip(f"MuJoCo {engine} is not shipped for this platform")
    with jax.enable_x64(True):
        env = mjnax.env.make(case["env"], **case["env_kwargs"])
        phys, task = env.physics, env.task
        step = jax.jit(lambda data, act: phys.step(data, task.ctrl(act), task.frame_skip))
        obs, reward, term = jax.jit(task.obs), jax.jit(task.reward), jax.jit(task.term)
        data = phys.init(jnp.asarray(case["qpos"]), jnp.asarray(case["qvel"]))
        observations, rewards, terminations = [], [], []
        for act in map(jnp.asarray, case["actions"]):
            following = step(data, act)
            observations.append(np.asarray(obs(following)))
            rewards.append(float(reward(data, act, following)))
            terminations.append(bool(term(data, act, following)))
            data = following
    return np.array(observations), np.array(rewards), np.array(terminations)


def _assert_reproduced(ours: np.ndarray, recorded: list) -> None:
    """Bit for bit on the recording platform, else to floating-point rounding."""
    if EXACT:
        np.testing.assert_array_equal(ours, np.asarray(recorded))
    else:
        np.testing.assert_allclose(ours, np.asarray(recorded), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("case", MINARI, ids=[case["dataset"] for case in MINARI])
def test_engine_reproduces_minari_observations(case):
    observations, _, _ = _replay(case)
    _assert_reproduced(observations, case["observations"])


@pytest.mark.parametrize("case", MUJOCO_PY, ids=[case["env"] for case in MUJOCO_PY])
def test_engine_reproduces_mujoco_py(case):
    """Observations match bit for bit and rewards to 1e-12, as XLA fuses their arithmetic, on
    the recording platform; elsewhere both match to floating-point rounding."""
    observations, rewards, _ = _replay(case)
    _assert_reproduced(observations, case["observations"])
    if EXACT:
        np.testing.assert_allclose(rewards, case["rewards"], rtol=0, atol=1e-12)
    else:
        _assert_reproduced(rewards, case["rewards"])


@pytest.mark.parametrize("case", GYMNASIUM_V4, ids=[_case_id(case) for case in GYMNASIUM_V4])
def test_engine_reproduces_gymnasium_v4(case):
    """Observations match to one unit in the last place, as XLA rounds sines and cosines
    differently from numpy, and rewards to 1e-12 on the recording platform; elsewhere both
    match to floating-point rounding. Terminations match everywhere."""
    observations, rewards, terminations = _replay(case)
    if EXACT:
        np.testing.assert_array_max_ulp(observations, np.asarray(case["observations"]), maxulp=1)
        np.testing.assert_allclose(rewards, case["rewards"], rtol=0, atol=1e-12)
    else:
        _assert_reproduced(observations, case["observations"])
        _assert_reproduced(rewards, case["rewards"])
    np.testing.assert_array_equal(terminations, case["terminations"])


@pytest.mark.parametrize("version", [v for v in SHIPPED if v.startswith("3.")])
@pytest.mark.parametrize("name", ["gymnasium/Humanoid-v5", "gymnasium/HumanoidStandup-v5"])
def test_engine_compiles_the_masses_tasks_read(name, version):
    """Releases may round compiled masses by one ulp. Tasks read the installed compile, so
    the center of mass, and with it Humanoid's reward (``1.25 * dx / 0.015``), moves by
    under ``1e-12``."""
    with jax.enable_x64(True):
        phys = cast(physics.Mujoco, mjnax.env.make(name, engine=version).physics)
        assert phys.engine is not None
        installed, engine = phys.mj_model.body_mass, phys.engine.model.body_mass
        np.testing.assert_array_max_ulp(installed, engine, maxulp=1)
        data = phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))
        xipos = np.asarray(data.xipos)
        np.testing.assert_allclose(
            installed @ xipos / installed.sum(), engine @ xipos / engine.sum(), rtol=0, atol=1e-15
        )


def test_engine_steps_batches_like_single_worlds():
    with jax.enable_x64(True):
        env = mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6")
        keys = jrd.split(jrd.PRNGKey(0), 3)
        shape = cast(Box, env.spec.act).shape
        acts = jrd.uniform(jrd.PRNGKey(1), (3, *shape), minval=-1, maxval=1)
        batch = jax.jit(jax.vmap(env.step))(keys, acts, jax.vmap(env.init)(keys))[0].nobs
        for i in range(3):
            single = env.step(keys[i], acts[i], env.init(keys[i]))[0].nobs
            np.testing.assert_array_equal(batch[i], single)


def test_dataset_makes_its_recording_engine():
    empty = np.zeros(0)
    data = mjnax.data.Transitions(
        obs=empty, act=empty, nobs=empty, rew=empty, term=empty, trun=empty
    )
    dataset = mjnax.data.Dataset(
        name="test/set", env="gymnasium/Hopper-v5", data=data, env_kwargs={"engine": "3.1.6"}
    )
    phys = dataset.make().physics
    assert isinstance(phys, physics.Mujoco)
    assert phys.engine is not None and phys.engine.version == "3.1.6"
    assert isinstance(dataset.make(engine=None).physics, physics.Mjx)


def test_engine_selects_the_mujoco_backend():
    phys = mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6").physics
    assert isinstance(phys, physics.Mujoco)
    assert phys.engine is not None and phys.engine.version == "3.1.6"


def test_an_engine_without_its_library_raises(monkeypatch):
    env = mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6")
    monkeypatch.setitem(native._natives, "3.1.6", "no library here")
    with pytest.raises(RuntimeError, match="MuJoCo 3.1.6 only through its ffi.*no library here"):
        env.physics.init(jnp.asarray(env.physics.mj_model.qpos0), jnp.zeros(6))


@pytest.mark.parametrize("version", SHIPPED)
def test_a_mujoco_error_in_an_engine_raises_and_the_next_call_works(version, tmp_path):
    boxes = "".join(
        f'<body pos="{i} 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
        for i in range(10)
    )
    xml = f'<mujoco><worldbody>{boxes}<geom type="plane" size="50 50 .1"/></worldbody></mujoco>'
    path = tmp_path / "boxes.xml"
    small = '<mujoco><size nstack="8000"/>' if version == "2.1.0" else "<mujoco>"
    path.write_text(xml.replace("<mujoco>", small))
    installed = structs.MjModel.from_xml_string(xml)
    sim = physics.Mujoco(installed, engine=Engine(version, path))
    assert sim.engine is not None
    if version != "2.1.0":
        sim.engine.model.opt.integrator = 99
    overlap = jnp.tile(jnp.array([0, 0, 0.05, 1, 0, 0, 0.0]), (4, 10))
    qvel = jnp.zeros((4, 60))

    def run() -> physics.Data:
        data = jax.vmap(sim.init)(overlap, qvel)
        return jax.vmap(lambda d: sim.step(d, jnp.zeros(0), 1))(data)

    with pytest.raises(Exception, match="MuJoCo error"):
        jax.block_until_ready(jax.jit(run)())
    name = "gym/Hopper-v2" if version == "2.1.0" else "gymnasium/Hopper-v5"
    env = mjnax.env.make(name, engine=version)
    state = jax.jit(jax.vmap(env.init))(jrd.split(jrd.key(0), 4))
    assert np.isfinite(np.asarray(state.data.qpos)).all()


@pytest.mark.parametrize("version", [v for v in SHIPPED if not v.startswith("4.")])
def test_a_swapped_error_handler_stops_engine_batches(version):
    name = "gym/Hopper-v2" if version == "2.1.0" else "gymnasium/Hopper-v5"
    env = mjnax.env.make(name, engine=version)
    init = jax.jit(jax.vmap(env.init))
    jax.block_until_ready(init(jrd.split(jrd.key(0), 2)))
    hook = ctypes.c_void_p.in_dll(native._loaded(version).mj, "mju_user_error")
    ours = hook.value
    hook.value = None
    try:
        with pytest.raises(Exception, match="handler was set"):
            jax.block_until_ready(init(jrd.split(jrd.key(1), 2)))
    finally:
        hook.value = ours
    jax.block_until_ready(init(jrd.split(jrd.key(2), 2)))


def test_batches_wait_while_their_engine_is_paused():
    env = mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6")
    init = jax.jit(jax.vmap(env.init))
    keys = jrd.split(jrd.key(0), 2)
    jax.block_until_ready(init(keys))
    done = threading.Event()

    def run() -> None:
        jax.block_until_ready(init(keys))
        done.set()

    with native.paused("3.1.6"):
        thread = threading.Thread(target=run)
        thread.start()
        assert not done.wait(0.5)
    thread.join(timeout=60)
    assert done.is_set()


def test_engine_physics_deep_copies_and_steps_as_the_original():
    phys = cast(physics.Mujoco, mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6").physics)
    twin = copy.deepcopy(phys)
    assert twin.engine is phys.engine
    qpos = jnp.tile(jnp.asarray(phys.mj_model.qpos0), (4, 1))
    qvel = jnp.linspace(-1, 1, 24).reshape(4, 6)
    ours, theirs = (jax.jit(jax.vmap(p.init))(qpos, qvel) for p in (phys, twin))
    np.testing.assert_array_equal(np.asarray(ours.xpos), np.asarray(theirs.xpos))


def test_engine_arrays_keep_their_engine_alive():
    path = cast(physics.Mujoco, mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6").physics)
    engine = Engine("3.1.6", cast(Engine, path.engine).path)
    qpos0, opt = engine.model.qpos0, engine.model.opt
    expected = qpos0.copy()
    ref = weakref.ref(engine)
    del engine
    gc.collect()
    assert ref() is not None
    del opt
    gc.collect()
    assert ref() is not None
    np.testing.assert_array_equal(qpos0, expected)


def test_a_shared_engine_refuses_a_second_solver():
    hopper = cast(physics.Mujoco, mjnax.env.make("gymnasium/Hopper-v5", engine="3.1.6").physics)
    path = cast(Engine, hopper.engine).path
    engine = Engine("3.1.6", path)
    newton = structs.MjModel.from_xml_path(str(path))
    newton.opt.solver = enums.mjtSolver.mjSOL_NEWTON
    pgs = structs.MjModel.from_xml_path(str(path))
    pgs.opt.solver = enums.mjtSolver.mjSOL_PGS
    physics.Mujoco(newton, engine=engine)
    physics.Mujoco(newton, engine=engine)
    with pytest.raises(ValueError, match="solver"):
        physics.Mujoco(pgs, engine=engine)


def test_engine_rejects_mjx_backends():
    with pytest.raises(ValueError, match="only on the Mujoco backend, not Mjx"):
        mjnax.env.make("gymnasium/Hopper-v5", backend=physics.Mjx, engine="3.1.6")


def test_gym_tasks_reject_other_engines():
    with pytest.raises(ValueError, match="runs on MuJoCo engines 2.1.0, not 3.1.6"):
        mjnax.env.make("gym/Hopper-v2", engine="3.1.6")


def test_unshipped_engine_raises():
    with pytest.raises(ValueError, match="is not shipped"):
        mjnax.env.make("gymnasium/Hopper-v5", engine="1.0.0")
