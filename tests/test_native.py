"""The ffi library steps exactly as each world alone on the host, safely across threads."""

from __future__ import annotations

import copy
import dataclasses
import gc
import os
import pickle
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from host import host
from mujoco import _callbacks as callbacks
from mujoco import _structs as structs

import mjnax.env as mx
from mjnax.env import native, physics
from mjnax.env.env import Box, Discrete

pytestmark = pytest.mark.skipif(not native.available(), reason=str(native.reason()))

WORLDS, STEPS = 6, 8
ENGINES = {"gym/Ant-v2", *(name for name in mx.registry.names() if name.endswith("-v4"))}


def pair(name: str, autoreset: Any = "sync") -> tuple[Any, Any]:
    """The env and the same env on the host reference, with episodes of three steps."""
    env = mx.make(name, autoreset=autoreset, backend=physics.Mujoco)
    env = dataclasses.replace(env, spec=dataclasses.replace(env.spec, max_eps_len=3))
    assert isinstance(env.physics, physics.Mujoco)
    python = dataclasses.replace(env, physics=host(env.physics))
    return env, python


def rollout(env: Any, steps: int = STEPS, worlds: int = WORLDS) -> list[Any]:
    """Outcomes and data of a random-action rollout."""
    keys = jax.random.split(jax.random.key(0), (steps, worlds))
    space = env.spec.act
    if isinstance(space, Discrete):
        acts = jax.random.randint(jax.random.key(1), (steps, worlds), 0, space.n)
    else:
        assert isinstance(space, Box)
        acts = jax.random.uniform(jax.random.key(1), (steps, worlds, *space.shape), minval=-1)
    step, state = jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(env.init))(keys[0])
    out = []
    for key, act in zip(keys, acts, strict=True):
        res, state = step(key, act, state)
        out.append((res, state))
    return out


def assert_bits_equal(a: Any, b: Any) -> None:
    """Assert two pytrees are equal leaf by leaf, bit for bit."""
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


#: Tasks whose worlds carry their own model fields, which the host reference does not.
OWN_MODEL_FIELDS = {"dmc/PointMassHard", "dmc/QuadrupedEscape"}


@pytest.mark.parametrize("name", sorted(set(mx.registry.names()) - ENGINES - OWN_MODEL_FIELDS))
def test_native_steps_every_env_as_the_host_reference(name):
    env, python = pair(name)
    assert_bits_equal(rollout(env), rollout(python))


@pytest.mark.parametrize("name", ["gymnasium/Hopper-v5", "gymnasium/Humanoid-v5"])
def test_native_steps_as_the_host_reference_in_double_precision(name):
    with jax.enable_x64(True):
        env, python = pair(name)
        assert_bits_equal(rollout(env), rollout(python))


def test_restart_modes_match_the_host_reference():
    for autoreset, restart in [("nosync", "fresh"), ("sync", "cached"), ("off", "fresh")]:
        env, python = pair("playground/FingerTurnEasy", autoreset)
        env, python = (dataclasses.replace(e, restart=restart) for e in (env, python))
        assert_bits_equal(rollout(env), rollout(python))


def test_python_threads_on_one_env_step_exactly():
    env, python = pair("gymnasium/Hopper-v5")
    expected = rollout(python)
    results: list[Any] = [None] * 4

    def run(index: int) -> None:
        results[index] = rollout(env)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for result in results:
        assert_bits_equal(result, expected)


def test_two_envs_in_one_jit_step_exactly():
    hopper, hopper_py = pair("gymnasium/Hopper-v5")
    walker, walker_py = pair("gymnasium/Walker2d-v5")

    def both(h: Any, w: Any) -> Any:
        keys = jax.random.split(jax.random.key(0), WORLDS)
        hs, ws = jax.vmap(h.init)(keys), jax.vmap(w.init)(keys)
        act = jnp.full((WORLDS, 3), 0.3)
        return jax.vmap(h.step)(keys, act, hs), jax.vmap(w.step)(
            keys, jnp.full((WORLDS, 6), 0.3), ws
        )

    assert_bits_equal(jax.jit(lambda: both(hopper, walker))(), both(hopper_py, walker_py))


def test_a_compiled_step_outlives_its_env():
    def compiled() -> Any:
        env, _ = pair("gymnasium/Hopper-v5")
        state = jax.vmap(env.init)(jax.random.split(jax.random.key(0), WORLDS))
        act = jnp.zeros((WORLDS, 3))
        fn = jax.jit(jax.vmap(env.step)).lower(
            jax.random.split(jax.random.key(1), WORLDS), act, state
        )
        return fn.compile(), state, act

    fn, state, act = compiled()
    gc.collect()
    res, _ = fn(jax.random.split(jax.random.key(1), WORLDS), act, state)
    assert np.isfinite(np.asarray(res.rew)).all()


def test_physics_pickles_and_copies_after_native_steps():
    env, _ = pair("gymnasium/Hopper-v5")
    rollout(env, steps=1)
    for clone in (pickle.loads(pickle.dumps(env.physics)), copy.deepcopy(env.physics)):
        again = dataclasses.replace(env, physics=clone)
        assert_bits_equal(rollout(again, steps=2), rollout(env, steps=2))


def test_a_mujoco_error_in_a_world_raises_and_the_next_call_works():
    boxes = "".join(
        f'<body pos="{i} 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
        for i in range(10)
    )
    xml = f'<mujoco><size memory="16K"/><worldbody>{boxes}<geom type="plane" size="50 50 .1"/>'
    small = physics.Mujoco(structs.MjModel.from_xml_string(xml + "</worldbody></mujoco>"))
    overlap = jnp.tile(jnp.array([0, 0, 0.05, 1, 0, 0, 0.0]), (WORLDS, 10))
    with pytest.raises(Exception, match="MuJoCo error: mj_stackAlloc"):
        jax.block_until_ready(jax.jit(jax.vmap(small.init))(overlap, jnp.zeros((WORLDS, 60))))
    env, python = pair("gymnasium/Hopper-v5")
    assert_bits_equal(rollout(env, steps=2), rollout(python, steps=2))


ERRORS_SCRIPT = """
import dataclasses, jax, jax.numpy as jnp, numpy as np
from host import host
from mujoco import _structs as structs
from mjnax.env import physics
boxes = "".join(
    f'<body pos="{i} 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>' for i in range(10)
)
xml = f'<mujoco><size memory="16K"/><worldbody>{boxes}<geom type="plane" size="50 50 .1"/>'
model = structs.MjModel.from_xml_string(xml + "</worldbody></mujoco>")
small = physics.Mujoco(model)
init = jax.jit(small.init)
qvel = jnp.zeros(60)
for _ in range(6):
    try:
        jax.block_until_ready(init(jnp.tile(jnp.array([0, 0, 0.05, 1, 0, 0, 0.0]), 10), qvel))
    except Exception:
        pass
qpos = np.asarray(model.qpos0).copy()
qpos[2] = 0.09  # one box on the floor: its contacts fit in the arena, so MuJoCo does not warn
native = init(jnp.asarray(qpos), qvel)
python = jax.jit(host(small).init)(jnp.asarray(qpos), qvel)
same = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(native), jax.tree.leaves(python)))
print(same)
"""


def test_worlds_after_mujoco_errors_on_the_same_data_step_exactly():
    env = {**os.environ, "MJNAX_NTHREAD": "1", "PYTHONPATH": str(Path(__file__).parent)}
    done = subprocess.run(
        [sys.executable, "-c", ERRORS_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    assert done.stdout.split()[-1] == "True"


FREE = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'


def test_lowering_for_a_gpu_warns_once_that_worlds_step_on_the_cpu():
    sim = physics.Mujoco(structs.MjModel.from_xml_string(FREE))
    traced = jax.jit(sim.init).trace(jnp.zeros(7).at[3].set(1.0), jnp.zeros(6))
    native._warn_gpu.cache_clear()
    with pytest.warns(UserWarning, match=f"on the CPU.*on {native.threads()} CPU threads"):
        text = traced.lower(lowering_platforms=("cuda",)).as_text()
    assert "mjnax" in text and "callback" not in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traced.lower(lowering_platforms=("cuda",))
        traced.lower(lowering_platforms=("cpu",))


@pytest.mark.parametrize("platform", ["rocm", "tpu"])
def test_lowering_for_another_accelerator_names_the_fix(platform):
    sim = physics.Mujoco(structs.MjModel.from_xml_string(FREE))
    traced = jax.jit(sim.init).trace(jnp.zeros(7).at[3].set(1.0), jnp.zeros(6))
    assert "mjnax" in traced.lower(lowering_platforms=("cpu",)).as_text()
    with pytest.raises(RuntimeError, match=f"compiled for {platform}.*with jax.default_device"):
        traced.lower(lowering_platforms=(platform,))


@pytest.mark.parametrize("autoreset", ["sync", "nosync"])
def test_a_compiled_step_calls_the_ffi_and_no_python(autoreset):
    env, _ = pair("gymnasium/Hopper-v5", autoreset)
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    hlo = jax.jit(jax.vmap(env.step)).lower(keys, jnp.zeros((4, 3)), state).as_text()
    assert "mjnax" in hlo and "callback" not in hlo


def test_a_callback_set_before_tracing_raises():
    env, _ = pair("gymnasium/Hopper-v5")
    callbacks.set_mjcb_control(lambda m, d: None)
    try:
        with pytest.raises(RuntimeError, match="a MuJoCo callback or handler is set"):
            jax.vmap(env.init)(jax.random.split(jax.random.key(0), 2))
    finally:
        callbacks.set_mjcb_control(None)
    assert native.available()


def test_a_missing_library_raises(monkeypatch: Any):
    env, _ = pair("gymnasium/Hopper-v5")
    monkeypatch.setitem(native._natives, None, "no library here")
    with pytest.raises(RuntimeError, match="only through its ffi library.*no library here"):
        env.init(jax.random.key(0))


def test_a_callback_set_after_tracing_raises():
    env, _ = pair("gymnasium/Hopper-v5")
    keys = jax.random.split(jax.random.key(0), WORLDS)
    init = jax.jit(jax.vmap(env.init))
    jax.block_until_ready(init(keys))
    callbacks.set_mjcb_control(lambda m, d: None)
    try:
        with pytest.raises(Exception, match="callback or handler was set after tracing"):
            jax.block_until_ready(init(keys))
    finally:
        callbacks.set_mjcb_control(None)


SCRIPT = """
import sys, numpy as np, jax
import mjnax.env as mx
from mjnax.env import physics
from mjnax.env import native
env = mx.make("gymnasium/Hopper-v5", autoreset="sync", backend=physics.Mujoco)
n = int(sys.argv[2])
keys = jax.random.split(jax.random.key(0), n)
state = jax.jit(jax.vmap(env.init))(keys)
acts = jax.random.uniform(jax.random.key(1), (n, 3), minval=-1)
step = jax.jit(jax.vmap(env.step))
for _ in range(3):
    res, state = step(keys, acts, state)
np.save(sys.argv[1], np.asarray(state.data.qpos))
print(native.threads(), sys.argv[3] if len(sys.argv) > 3 else "")
"""


def run_script(tmp_path: Any, nthread: int, worlds: int) -> tuple[np.ndarray, str]:
    """Run ``SCRIPT`` in a fresh process with a pool of ``nthread`` threads."""
    out = tmp_path / f"qpos_{nthread}_{worlds}.npy"
    env = {**os.environ, "MJNAX_NTHREAD": str(nthread)}
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(out), str(worlds)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    return np.load(out), done.stdout.splitlines()[-1].split()[0]


def test_thread_count_does_not_change_results(tmp_path):
    one, size_one = run_script(tmp_path, 1, 33)
    many, size_many = run_script(tmp_path, 3, 33)
    assert (size_one, size_many) == ("1", "3")
    np.testing.assert_array_equal(one, many)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts threads in /proc")
def test_a_large_batch_runs_on_the_pool_threads_only(tmp_path):
    script = SCRIPT + "\nimport os\nprint(len(os.listdir('/proc/self/task')))\n"
    env = {**os.environ, "MJNAX_NTHREAD": "4"}
    out = tmp_path / "qpos.npy"
    done = subprocess.run(
        [sys.executable, "-c", script, str(out), "16384"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=900,
    )
    assert int(done.stdout.split()[-1]) < 200


def test_contexts_are_freed_with_their_owners_and_executables():
    lib = native._loaded().lib
    xml = '<mujoco model="freed"><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    gc.collect()
    start = lib.mjnax_context_count()
    one = physics.Mujoco(structs.MjModel.from_xml_string(xml))
    two = physics.Mujoco(structs.MjModel.from_xml_string(xml))
    qpos, qvel = jnp.zeros((4, 7)).at[:, 3].set(1.0), jnp.zeros((4, 6))
    init_one, init_two = jax.jit(jax.vmap(one.init)), jax.jit(jax.vmap(two.init))
    jax.block_until_ready((init_one(qpos, qvel), init_two(qpos, qvel)))
    assert lib.mjnax_context_count() == start + 1
    del one, init_one
    gc.collect()
    assert lib.mjnax_context_count() == start + 1
    del two, init_two
    gc.collect()
    assert lib.mjnax_context_count() == start


def test_contexts_of_eager_calls_are_freed_with_their_owners():
    lib = native._loaded().lib
    gc.collect()
    start = lib.mjnax_context_count()
    qpos, qvel = jnp.zeros(7).at[3].set(1.0), jnp.zeros(6)
    for i in range(20):
        xml = (
            f'<mujoco model="eager{i}"><worldbody><body><freejoint/>'
            f'<geom size=".{i + 1:03d}"/></body></worldbody></mujoco>'
        )
        sim = physics.Mujoco(structs.MjModel.from_xml_string(xml))
        jax.block_until_ready(sim.step(sim.init(qpos, qvel), jnp.zeros(0), 2))
    assert lib.mjnax_context_count() == start + 1
    del sim
    gc.collect()
    assert lib.mjnax_context_count() == start


def test_eager_calls_under_disable_jit_match_jitted_calls():
    xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    sim = physics.Mujoco(structs.MjModel.from_xml_string(xml))
    qpos, qvel = jnp.zeros(7).at[3].set(1.0), jnp.ones(6)
    with jax.disable_jit():
        eager = sim.step(sim.init(qpos, qvel), jnp.zeros(0), 2)
    jitted = jax.jit(lambda q, v: sim.step(sim.init(q, v), jnp.zeros(0), 2))(qpos, qvel)
    np.testing.assert_array_equal(np.asarray(eager.qpos), np.asarray(jitted.qpos))


LOAD_SCRIPT = """
import threading
from mjnax.env import native
loads = []
init = native._Native.__init__
def counted(self, version):
    loads.append(version)
    init(self, version)
native._Native.__init__ = counted
barrier = threading.Barrier(8)
def load():
    barrier.wait()
    native._native(None)
threads = [threading.Thread(target=load) for _ in range(8)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(len(loads), native.available())
"""


def test_concurrent_first_calls_load_the_library_once():
    done = subprocess.run(
        [sys.executable, "-c", LOAD_SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1].split() == ["1", "True"]


@pytest.mark.parametrize("value", ["abc", "0", "-2"])
def test_a_bad_thread_count_names_the_variable(value: str, monkeypatch: Any):
    monkeypatch.setenv("MJNAX_NTHREAD", value)
    with pytest.raises(ValueError, match="MJNAX_NTHREAD"):
        native._default_threads()


@pytest.mark.parametrize(
    ("files", "cpus", "expected"),
    [
        ({"cpu.max": "1020000 100000\n"}, 64, 10),
        ({"cpu.max": "1020000 100000\n"}, 4, 4),
        ({"cpu.max": "50000 100000\n"}, 64, 1),
        ({"cpu.max": "max 100000\n"}, 64, 64),
        ({"cpu.max": "garbage\n"}, 64, 64),
        ({"cpu/cpu.cfs_quota_us": "250000\n", "cpu/cpu.cfs_period_us": "100000\n"}, 64, 2),
        ({"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, 64, 64),
        ({}, 64, 64),
    ],
)
def test_the_default_thread_count_stays_within_the_cpu_quota(
    files: dict[str, str], cpus: int, expected: int, tmp_path: Path, monkeypatch: Any
):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(native, "_CGROUP", tmp_path, raising=False)
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus)
    monkeypatch.delenv("MJNAX_NTHREAD", raising=False)
    assert native._default_threads() == expected


def test_dropping_an_env_with_an_equal_model_keeps_the_other_compiling():
    keys = jax.random.split(jax.random.key(0), 4)
    train = mx.make("gymnasium/Hopper-v5", backend=physics.Mujoco)
    init = jax.jit(jax.vmap(train.init))
    jax.block_until_ready(jax.jit(lambda k: init(k))(keys))
    evaluation = mx.make("gymnasium/Hopper-v5", backend=physics.Mujoco)
    jax.block_until_ready(jax.jit(jax.vmap(evaluation.init))(keys))
    del evaluation
    gc.collect()
    jax.block_until_ready(jax.jit(lambda k: init(k))(keys))


def test_mujoco_timers_are_off_and_restoring_them_keeps_native_steps():
    loaded = native._loaded()
    timer = loaded.fixed[native.FIXED.index("mjcb_time")]
    assert timer.value is None
    env, python = pair("gymnasium/Hopper-v5")
    callbacks.set_mjcb_time(None)
    try:
        assert timer.value is not None and native.available()
        assert_bits_equal(rollout(env, steps=2), rollout(python, steps=2))
    finally:
        timer.value = None


DAMPED = (
    '<mujoco><option gravity="0 0 0"/><worldbody><body><joint type="hinge" damping=".5"/>'
    '<geom type="capsule" size=".05" fromto="0 0 0 0 0 1"/></body></worldbody></mujoco>'
)


@pytest.mark.parametrize("x64", [False, True])
def test_subnormal_numbers_step_as_the_host_reference(x64):
    with jax.enable_x64(x64):
        model = structs.MjModel.from_xml_string(DAMPED)
        sim = physics.Mujoco(model)
        python = host(sim)
        dtype = jnp.result_type(float)
        tiny = np.finfo(dtype).smallest_normal
        qvel = jnp.asarray(np.geomspace(64 * tiny, tiny / 64, 256), dtype)[:, None]
        qpos = jnp.zeros((256, 1), dtype)

        def run(p):
            data = jax.vmap(p.init)(qpos, qvel)
            return jax.vmap(lambda d: p.step(d, jnp.zeros(0), 3))(data)

        native, reference = jax.jit(lambda: run(sim))(), jax.jit(lambda: run(python))()
        assert_bits_equal(native, reference)
        values = np.abs(np.asarray(reference.qvel))
        assert ((values > 0) & (values < tiny)).any()


FORK_SCRIPT = """
import ctypes, os, sys, numpy as np, jax, jax.numpy as jnp
from mujoco import _structs as structs
from mjnax.env import physics
from mjnax.env import native

model = structs.MjModel.from_xml_string(sys.argv[1])
sim = physics.Mujoco(model)
n = 64
qpos, qvel = np.zeros((n, model.nq)), np.linspace(-1, 1, n * model.nv).reshape(n, model.nv)
jax.block_until_ready(jax.jit(jax.vmap(sim.init))(jnp.asarray(qpos), jnp.asarray(qvel)))
ctx = native.context(sim, model)
lib = native._loaded().lib
lib.mjnax_run_batch.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
lib.mjnax_run_batch.argtypes += [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
lib.mjnax_run_batch.argtypes += [ctypes.c_void_p, ctypes.c_void_p]
calls = np.array([ctx.functions.index("mj_forward"), 1], np.int64)
fields = np.array([native.OUTPUTS.index("qpos"), native.OUTPUTS.index("qvel")], np.int64)
data = structs.MjData(model)
names = ["qacc_warmstart" if name == "native" else name for name in native.OUTPUTS]
sizes = [1 if name == "time" else np.asarray(getattr(data, name)).size for name in names]


def run():
    outs = [np.zeros((n, size)) for size in sizes]
    ins = (ctypes.c_void_p * 2)(qpos.ctypes.data, qvel.ctypes.data)
    ptrs = (ctypes.c_void_p * len(outs))(*[out.ctypes.data for out in outs])
    program = (calls.ctypes.data, 2, fields.ctypes.data, 2)
    assert lib.mjnax_run_batch(*ctx.key, *program, n, ins, ptrs) == 0
    return np.concatenate([out.ravel() for out in outs])


parent = run()
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    os.write(write, run().tobytes())
    os._exit(0)
os.close(write)
chunks = []
while chunk := os.read(read, 1 << 16):
    chunks.append(chunk)
os.waitpid(pid, 0)
child = np.frombuffer(b"".join(chunks))
print(native.threads() > 1 and np.array_equal(parent, child))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs fork")
def test_a_forked_child_runs_batches_on_a_new_pool():
    xml = (
        '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body>'
        '<geom type="plane" size="5 5 .1"/></worldbody></mujoco>'
    )
    done = subprocess.run(
        [sys.executable, "-c", FORK_SCRIPT, xml],
        env={**os.environ, "MJNAX_NTHREAD": "4"},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert done.stdout.split()[-1] == "True"
