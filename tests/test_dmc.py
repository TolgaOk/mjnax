"""Parity of the ported DeepMind Control Suite tasks with dm_control 1.0.53."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import math
import multiprocessing
from collections.abc import Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dmc_reference import model, resets, rollout, saved

import mjnax.env
from mjnax.env import dmc, physics
from mjnax.env.env import Box

SUITE = {
    "dmc/AcrobotSwingup": ("acrobot", "swingup"),
    "dmc/AcrobotSwingupSparse": ("acrobot", "swingup_sparse"),
    "dmc/BallInCupCatch": ("ball_in_cup", "catch"),
    "dmc/CartpoleBalance": ("cartpole", "balance"),
    "dmc/CartpoleBalanceSparse": ("cartpole", "balance_sparse"),
    "dmc/CartpoleSwingup": ("cartpole", "swingup"),
    "dmc/CartpoleSwingupSparse": ("cartpole", "swingup_sparse"),
    "dmc/CartpoleTwoPoles": ("cartpole", "two_poles"),
    "dmc/CartpoleThreePoles": ("cartpole", "three_poles"),
    "dmc/CheetahRun": ("cheetah", "run"),
    "dmc/DogStand": ("dog", "stand"),
    "dmc/DogWalk": ("dog", "walk"),
    "dmc/DogTrot": ("dog", "trot"),
    "dmc/DogRun": ("dog", "run"),
    "dmc/DogFetch": ("dog", "fetch"),
    "dmc/FingerSpin": ("finger", "spin"),
    "dmc/FingerTurnEasy": ("finger", "turn_easy"),
    "dmc/FingerTurnHard": ("finger", "turn_hard"),
    "dmc/FishUpright": ("fish", "upright"),
    "dmc/FishSwim": ("fish", "swim"),
    "dmc/HopperStand": ("hopper", "stand"),
    "dmc/HopperHop": ("hopper", "hop"),
    "dmc/HumanoidStand": ("humanoid", "stand"),
    "dmc/HumanoidWalk": ("humanoid", "walk"),
    "dmc/HumanoidRun": ("humanoid", "run"),
    "dmc/HumanoidRunPureState": ("humanoid", "run_pure_state"),
    "dmc/HumanoidCMUStand": ("humanoid_CMU", "stand"),
    "dmc/HumanoidCMUWalk": ("humanoid_CMU", "walk"),
    "dmc/HumanoidCMURun": ("humanoid_CMU", "run"),
    "dmc/Lqr21": ("lqr", "lqr_2_1"),
    "dmc/Lqr62": ("lqr", "lqr_6_2"),
    "dmc/ManipulatorBringBall": ("manipulator", "bring_ball"),
    "dmc/ManipulatorBringPeg": ("manipulator", "bring_peg"),
    "dmc/ManipulatorInsertBall": ("manipulator", "insert_ball"),
    "dmc/ManipulatorInsertPeg": ("manipulator", "insert_peg"),
    "dmc/PendulumSwingup": ("pendulum", "swingup"),
    "dmc/PointMassEasy": ("point_mass", "easy"),
    "dmc/PointMassHard": ("point_mass", "hard"),
    "dmc/QuadrupedWalk": ("quadruped", "walk"),
    "dmc/QuadrupedRun": ("quadruped", "run"),
    "dmc/QuadrupedEscape": ("quadruped", "escape"),
    "dmc/QuadrupedFetch": ("quadruped", "fetch"),
    "dmc/ReacherEasy": ("reacher", "easy"),
    "dmc/ReacherHard": ("reacher", "hard"),
    "dmc/StackerStack2": ("stacker", "stack_2"),
    "dmc/StackerStack4": ("stacker", "stack_4"),
    "dmc/Swimmer6": ("swimmer", "swimmer6"),
    "dmc/Swimmer15": ("swimmer", "swimmer15"),
    "dmc/WalkerStand": ("walker", "stand"),
    "dmc/WalkerWalk": ("walker", "walk"),
    "dmc/WalkerRun": ("walker", "run"),
}
#: Observation entries that dm_control computes with numpy outside MuJoCo: ``log1p``,
#: ``arcsinh``, and ``tanh`` of sensors, sines and cosines of angles, dot products, and
#: norms. numpy calls the platform's C library and BLAS, whose last bits differ between
#: platforms, and the ports call XLA; these entries match within ``NUMPY_ULPS`` (see
#: ``assert_numpy_close``), every other entry and the state bit for bit.
NUMPY_MATH = {
    **{f"dmc/Dog{task}": [157, 158, 159] for task in ("Stand", "Walk", "Trot", "Run")},
    "dmc/DogFetch": [157, 158, 159, *range(223, 232)],
    "dmc/FingerSpin": [7, 8],
    "dmc/FingerTurnEasy": [7, 8, 11],
    "dmc/FingerTurnHard": [7, 8, 11],
    "dmc/FishSwim": [8, 9, 10],
    "dmc/HopperStand": [13, 14],
    "dmc/HopperHop": [13, 14],
    "dmc/HumanoidStand": list(range(22, 34)),
    "dmc/HumanoidWalk": list(range(22, 34)),
    "dmc/HumanoidRun": list(range(22, 34)),
    "dmc/HumanoidCMUStand": list(range(57, 69)),
    "dmc/HumanoidCMUWalk": list(range(57, 69)),
    "dmc/HumanoidCMURun": list(range(57, 69)),
    "dmc/ManipulatorBringBall": [*range(16), *range(24, 29)],
    "dmc/ManipulatorBringPeg": [*range(16), *range(24, 29)],
    "dmc/ManipulatorInsertBall": [*range(16), *range(24, 29)],
    "dmc/ManipulatorInsertPeg": [*range(16), *range(24, 29)],
    "dmc/QuadrupedWalk": list(range(54, 78)),
    "dmc/QuadrupedRun": list(range(54, 78)),
    "dmc/QuadrupedEscape": list(range(54, 101)),
    "dmc/QuadrupedFetch": [*range(54, 78), 87, 88, 89],
    "dmc/StackerStack2": [*range(16), *range(24, 29)],
    "dmc/StackerStack4": [*range(16), *range(24, 29)],
    "dmc/Swimmer6": [5, 6],
    "dmc/Swimmer15": [14, 15],
}
#: Units in the last place that those entries may differ by, at the scale of each entry.
NUMPY_ULPS = 8


def assert_numpy_close(ours: np.ndarray, theirs: np.ndarray) -> None:
    """Within ``NUMPY_ULPS`` units in the last place of each entry's largest magnitude, and
    of one: the scale of the numbers that numpy's sums and functions round."""
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    if theirs.size == 0:
        return
    scale = np.maximum(np.abs(theirs.reshape(-1, theirs.shape[-1])).max(axis=0), 1.0)
    tolerance = NUMPY_ULPS * float(np.finfo(np.float64).eps)
    off = np.abs(ours - theirs) > tolerance * (scale + np.abs(theirs))
    if off.any():
        where = tuple(int(i) for i in np.argwhere(off)[0])
        raise AssertionError(f"entry {where} is {ours[where]!r}, numpy's {theirs[where]!r}")


#: Tasks that write their model each episode in dm_control, where the ports compile the
#: written constants in and carry a moved target in a mocap body.
WRITES_MODEL = {
    "dmc/FingerSpin",
    "dmc/FingerTurnEasy",
    "dmc/FingerTurnHard",
    "dmc/FishUpright",
    "dmc/FishSwim",
    "dmc/ManipulatorBringBall",
    "dmc/ManipulatorBringPeg",
    "dmc/ManipulatorInsertBall",
    "dmc/ManipulatorInsertPeg",
    "dmc/ReacherEasy",
    "dmc/ReacherHard",
    "dmc/StackerStack2",
    "dmc/StackerStack4",
    "dmc/Swimmer6",
    "dmc/Swimmer15",
}
NAMES = [recipe.name for recipe in dmc.RECIPES]
LONG = 10_000
WARP = functools.partial(physics.MjxWarp, naconmax=256, njmax=128)


@pytest.fixture(scope="module")
def reference() -> Iterator[concurrent.futures.ProcessPoolExecutor]:
    """A spawned process that runs dm_control."""
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=context) as pool:
        yield pool


def test_every_task_has_a_reference():
    assert sorted(SUITE) == sorted(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_spec_matches_dm_control(name, reference):
    env = mjnax.env.make(name)
    ref = reference.submit(rollout, *SUITE[name], 0, 1).result()
    act = cast(Box, env.spec.act)
    assert cast(Box, env.spec.obs).shape == ref["obs0"].shape
    np.testing.assert_array_equal(act.low, ref["low"])
    np.testing.assert_array_equal(act.high, ref["high"])
    assert env.spec.dt == pytest.approx(float(ref["dt"]))
    limit = float(ref["limit"])
    assert env.spec.max_eps_len == (None if math.isinf(limit) else math.ceil(limit))


@pytest.mark.parametrize("name", [name for name in NAMES if name not in WRITES_MODEL])
def test_model_matches_dm_control_byte_for_byte(name, reference):
    mj_model = mjnax.env.registry.recipe(name).mj_model
    assert saved(mj_model) == reference.submit(model, *SUITE[name]).result()


def mocap_names(mj_model: Any) -> tuple[str, ...]:
    """Names of the mocap bodies, in the order of their poses in the data."""
    bodies = sorted((int(mj_model.body_mocapid[b]), b) for b in range(mj_model.nbody))
    return tuple(mj_model.body(b).name for mocap, b in bodies if mocap >= 0)


def test_dog_assets_come_out_of_the_wheel_checked(tmp_path):
    import hashlib
    import zipfile

    from mjnax.env.dmc import dog

    wheel = tmp_path / "dm_control.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("dm_control/suite/dog_assets/a.stl", b"bone")
        archive.writestr("dm_control/suite/dog_assets/b.png", b"fur")
    digests = {
        name: hashlib.sha256(body).hexdigest()
        for name, body in [("a.stl", b"bone"), ("b.png", b"fur")]
    }
    dog.unpack(wheel, digests, tmp_path / "assets")
    assert (tmp_path / "assets" / "a.stl").read_bytes() == b"bone"
    assert sorted(p.name for p in (tmp_path / "assets").iterdir()) == ["a.stl", "b.png"]
    with pytest.raises(ValueError, match="SHA-256"):
        dog.unpack(wheel, {"a.stl": "0" * 64}, tmp_path / "other")


def test_dog_assets_leave_no_wheel_in_the_cache(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    from mjnax.env.dmc import _common, dog

    wheel = tmp_path / "dm_control.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("dm_control/suite/dog_assets/a.stl", b"bone")
    (tmp_path / "dog_assets.sha256").write_text(f"{hashlib.sha256(b'bone').hexdigest()}  a.stl\n")
    monkeypatch.setattr(_common, "ASSETS", tmp_path)
    monkeypatch.setattr(dog, "_WHEEL", wheel.as_uri())
    monkeypatch.setattr(dog, "_WHEEL_SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest())
    monkeypatch.setenv("MJNAX_DATA_DIR", str(tmp_path / "cache"))
    assert dog.files.__wrapped__() == {"a.stl": b"bone"}
    cached = [path.name for path in (tmp_path / "cache").rglob("*") if path.is_file()]
    assert cached == ["a.stl"]


def test_terrain_zoom_matches_scipy():
    from scipy import ndimage

    from mjnax.env.dmc.quadruped import zoom

    bumps = np.random.default_rng(0).uniform(0.15, 1, (30, 30))
    with jax.enable_x64(True):
        ours = np.asarray(zoom(jnp.asarray(bumps), 201))
    np.testing.assert_allclose(ours, ndimage.zoom(bumps, 201 / 30), rtol=0, atol=1e-12)


def first_difference(ours: np.ndarray, theirs: np.ndarray) -> int | None:
    """The first step at which two per-step records differ in any bit, or ``None``."""
    ours, theirs = np.asarray(ours), np.asarray(theirs).reshape(np.shape(ours))
    differ = (ours != theirs).reshape(len(ours), -1).any(axis=1)
    return int(np.flatnonzero(differ)[0]) if differ.any() else None


@pytest.mark.parametrize("hold", [1, 20], ids=["uniform", "held"])
@pytest.mark.parametrize("name", NAMES)
def test_long_trajectories_match_dm_control_bitwise_on_mujoco(name, hold, reference):
    """From dm_control's state and warm start after a reset, ten episodes' worth of steps
    without a time limit: the state after every step, which determines every later step,
    and the observation match bit for bit. Actions are drawn every step, or held for 20
    steps for larger motions."""
    with jax.enable_x64(True):
        env = mjnax.env.make(name, time_limit=math.inf)
        mocap = mocap_names(env.physics.mj_model)
        written = tuple(env.init(jax.random.key(0)).data.model_fields)
        args = (*SUITE[name], 0, LONG, hold, math.inf, mocap, written)
        ref = reference.submit(rollout, *args).result()
        data = env.physics.init(
            jnp.asarray(ref["qpos"]),
            jnp.asarray(ref["qvel"]),
            act=jnp.asarray(ref["act0"]),
            mocap_pos=jnp.asarray(ref["mocap_pos"]),
            mocap_quat=jnp.asarray(ref["mocap_quat"]),
            model_fields={field: jnp.asarray(ref[field]) for field in written},
        )
        state = env.State(data=dataclasses.replace(data, native=jnp.asarray(ref["warmstart"])))
        first = np.asarray(env.obs(state))
        exact = np.ones(first.shape[0], bool)
        exact[NUMPY_MATH.get(name, [])] = False
        np.testing.assert_array_equal(first[exact], ref["obs0"][exact])
        assert_numpy_close(first[~exact], ref["obs0"][~exact])
        key = jax.random.key(0)

        def body(s: Any, act: jax.Array) -> tuple[Any, tuple[jax.Array, ...]]:
            out, s = env.step(key, act, s)
            d = s.data
            return s, (out.nobs, out.rew, out.term, d.qpos, d.qvel, d.act, d.time, d.native)

        records = jax.jit(lambda s, a: jax.lax.scan(body, s, a)[1])(state, jnp.asarray(ref["act"]))
    obs, rew, term, *states = (np.asarray(x) for x in records)
    assert not term.any()
    names = ("qpos_t", "qvel_t", "act_t", "time_t", "warmstart_t")
    for label, ours in zip(names, states, strict=True):
        step = first_difference(ours, ref[label])
        assert step is None, f"{label} first differs at step {step} of {LONG}"
    step = first_difference(obs[:, exact], ref["obs"][:, exact])
    assert step is None, f"the observation first differs at step {step} of {LONG}"
    assert_numpy_close(obs[:, ~exact], ref["obs"][:, ~exact])
    np.testing.assert_allclose(rew, ref["rew"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_reset_distribution_matches_dm_control(name, reference):
    """Cheetah settles into a heavy-tailed distribution, whose spread 300 resets of
    dm_control itself estimate only to about 30%."""
    count = 1000
    env = mjnax.env.make(name)
    keys = jax.random.split(jax.random.key(0), count)
    data = jax.jit(jax.vmap(lambda k: env.task.reset(k, env.physics)))(keys)
    state = [np.asarray(data.qpos), np.asarray(data.qvel), np.asarray(data.act)]
    ours = np.concatenate(state, axis=1).astype(float)
    theirs = reference.submit(resets, *SUITE[name], count).result()
    scale = np.maximum(theirs.std(axis=0), 1e-12)
    np.testing.assert_allclose(
        ours.mean(axis=0), theirs.mean(axis=0), atol=float(6 * scale.max() / np.sqrt(count))
    )
    np.testing.assert_allclose(ours.std(axis=0), theirs.std(axis=0), rtol=0.2, atol=1e-7)


#: Tasks that an MJX backend refuses, with the error: a model field it cannot give each
#: world, a solver it lacks, or, from MJX itself, a collision it lacks.
MJX_REFUSED: dict[tuple[str, str], tuple[type[Exception], str]] = {
    ("dmc/PointMassHard", "Mjx"): (ValueError, "cannot give each world its own wrap_prm"),
    ("dmc/PointMassHard", "MjxWarp"): (ValueError, "cannot give each world its own wrap_prm"),
    ("dmc/QuadrupedEscape", "Mjx"): (NotImplementedError, "HFIELD.*CYLINDER.*not implemented"),
    ("dmc/QuadrupedEscape", "MjxWarp"): (ValueError, "cannot give each world its own hfield_data"),
    **{
        (f"dmc/Dog{task}", "Mjx"): (ValueError, "no-slip solver")
        for task in ("Stand", "Walk", "Trot", "Run", "Fetch")
    },
}


@pytest.mark.slow
@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
@pytest.mark.parametrize("name", NAMES)
def test_task_runs_on_mjx_backends(name, backend):
    refused = MJX_REFUSED.get((name, getattr(backend, "func", backend).__name__))
    if refused is not None:
        with pytest.raises(refused[0], match=refused[1]):
            mjnax.env.make(name, backend=backend)
        return
    env = mjnax.env.make(name, backend=backend)
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    act = jnp.zeros((4, *cast(Box, env.spec.act).shape))
    obs = jax.jit(jax.vmap(env.step))(keys, act, state)[0].nobs
    assert obs.shape == (4, *cast(Box, env.spec.obs).shape)
    assert np.isfinite(np.asarray(obs)).all()


@pytest.mark.parametrize("backend", [physics.Mujoco, physics.Mjx, WARP])
def test_tasks_end_steps_with_mj_step1(backend):
    family = getattr(backend, "func", backend).__name__
    for name in NAMES:
        if (name, family) in MJX_REFUSED:
            continue
        phys = mjnax.env.make(name, backend=backend).physics
        assert isinstance(phys, physics.Mujoco | physics.Mjx | physics.MjxWarp) and phys.step1, name


@pytest.mark.parametrize(("backend", "tol"), [(physics.Mujoco, 0.0), (physics.Mjx, 1e-12)])
def test_steps_leave_kinematics_at_the_new_state(backend, tol):
    """MJX compiles the forward pass differently inside and outside the step."""
    with jax.enable_x64(True):
        env = mjnax.env.make("dmc/WalkerWalk", backend=backend)
        state = env.init(jax.random.key(0))
        act = jnp.full(cast(Box, env.spec.act).shape, 0.5)
        data = jax.jit(env.step)(jax.random.key(1), act, state)[1].data
        fresh = env.physics.init(data.qpos, data.qvel)
        for name in physics.STEP1:
            np.testing.assert_allclose(
                getattr(data, name), getattr(fresh, name), rtol=tol, atol=tol, err_msg=name
            )
