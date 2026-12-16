"""Parity of the gym v2 tasks with gym 0.23.1 on MuJoCo 2.1.0, the engine of D4RL.

``data/mujoco210.json`` holds the compiled models and three one-step transitions per
task of gym 0.23.1 on mujoco-py 2.1.2.14 and MuJoCo 2.1.0, started from states of the
D4RL ``<task>-medium-v2`` datasets.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import _enums as enums
from mujoco import _functions as functions

import mjnax.env
from mjnax.env import gym, physics
from mjnax.env.env import Box, Env

GOLDEN = json.loads((Path(__file__).parent / "data" / "mujoco210.json").read_text())
RECIPES = {recipe.name: recipe for recipe in gym.RECIPES}
NAMES = list(RECIPES)
#: Tasks that integrate a free joint with RK4, which MuJoCo 4.0 made fourth order.
NEEDS_ENGINE = {"gym/Ant-v2"}
SHAPES = {
    "gym/Hopper-v2": (11, 3),
    "gym/Walker2d-v2": (17, 6),
    "gym/HalfCheetah-v2": (17, 6),
    "gym/Ant-v2": (111, 8),
}
WARP = functools.partial(physics.MjxWarp, naconmax=256, njmax=128)


def _make(name: str, **overrides: Any) -> Env:
    """Make a task, on the MuJoCo 2.1.0 engine where the installed MuJoCo cannot step it."""
    if name in NEEDS_ENGINE and gym._MUJOCO >= 4_000_000:
        engines = pytest.importorskip("mjnax_engines")
        if "2.1.0" not in engines.versions():
            pytest.skip("MuJoCo 2.1.0 is not shipped for this platform")
        overrides["engine"] = "2.1.0"
    return mjnax.env.make(name, **overrides)


def _tensors(mj_model) -> np.ndarray:
    """Inertia tensors of all bodies in their body frames."""
    out = []
    for moments, quat in zip(mj_model.body_inertia, mj_model.body_iquat, strict=True):
        rot = np.zeros(9)
        functions.mju_quat2Mat(rot, quat)
        rot = rot.reshape(3, 3)
        out.append(rot @ np.diag(moments) @ rot.T)
    return np.array(out)


@pytest.mark.parametrize("name", NAMES)
def test_compiled_model_matches_mujoco_210(name):
    mj_model = RECIPES[name].mj_model
    golden = GOLDEN[name]
    np.testing.assert_allclose(mj_model.body_mass, golden["body_mass"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mj_model.body_ipos, golden["body_ipos"], atol=1e-12)
    np.testing.assert_allclose(_tensors(mj_model), golden["body_inertia_tensor"], atol=1e-12)
    np.testing.assert_allclose(mj_model.actuator_acc0, golden["actuator_acc0"], rtol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_step_matches_mujoco_210(name):
    with jax.enable_x64(True):
        env = _make(name, backend=physics.Mujoco)
        step = jax.jit(
            lambda data, act: env.physics.step(data, env.task.ctrl(act), env.task.frame_skip)
        )
        for transition in GOLDEN[name]["transitions"]:
            data = env.physics.init(
                jnp.asarray(transition["qpos"]), jnp.asarray(transition["qvel"])
            )
            data = step(data, jnp.asarray(transition["act"]))
            np.testing.assert_allclose(data.qpos, transition["next_qpos"], atol=1e-9)
            np.testing.assert_allclose(data.qvel, transition["next_qvel"], atol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_spec_matches_gym(name):
    env = _make(name)
    obs, act = cast(Box, env.spec.obs), cast(Box, env.spec.act)
    assert (obs.shape[0], act.shape[0]) == SHAPES[name]
    np.testing.assert_array_equal(act.low, -1.0)
    np.testing.assert_array_equal(act.high, 1.0)
    assert env.spec.max_eps_len == 1000


def test_contact_margins_combine_by_maximum():
    for name, margin in [("gym/Hopper-v2", 1e-3), ("gym/Ant-v2", 1e-2)]:
        mj_model = RECIPES[name].mj_model
        np.testing.assert_array_equal(mj_model.geom_margin, margin / 2)


def _data(name, qpos_updates):
    """Data of a task at its reference pose with some positions replaced."""
    env = _make(name, backend=physics.Mujoco)
    qpos = jnp.asarray(env.physics.mj_model.qpos0)
    for index, value in qpos_updates.items():
        qpos = qpos.at[index].set(value)
    return env, env.physics.init(qpos, jnp.zeros(env.physics.mj_model.nv))


@pytest.mark.parametrize(
    ("name", "updates", "expected"),
    [
        ("gym/Hopper-v2", {1: 0.71}, False),
        ("gym/Hopper-v2", {1: 0.7}, True),
        ("gym/Hopper-v2", {2: 0.2}, True),
        ("gym/Hopper-v2", {3: 100.0}, True),
        ("gym/Walker2d-v2", {1: 1.99}, False),
        ("gym/Walker2d-v2", {1: 2.0}, True),
        ("gym/Walker2d-v2", {1: 0.8}, True),
        ("gym/Walker2d-v2", {2: -1.0}, True),
        ("gym/Ant-v2", {2: 1.0}, False),
        ("gym/Ant-v2", {2: 0.2}, False),
        ("gym/Ant-v2", {2: 1.01}, True),
        ("gym/Ant-v2", {2: 0.19}, True),
    ],
)
def test_termination_bounds_match_gym(name, updates, expected):
    env, data = _data(name, updates)
    assert bool(env.task.term(data, jnp.zeros(env.physics.mj_model.nu), data)) == expected


def test_half_cheetah_never_terminates():
    env, data = _data("gym/HalfCheetah-v2", {1: -5.0})
    assert not bool(env.task.term(data, jnp.zeros(6), data))


def test_ant_reports_zero_external_forces():
    env, data = _data("gym/Ant-v2", {2: 0.3})
    data = env.physics.step(data, jnp.ones(8), 5)
    np.testing.assert_array_equal(env.task.obs(data)[27:], 0.0)
    assert float(env.task.reward(data, jnp.zeros(8), data)) == 1.0


@pytest.mark.parametrize(
    ("name", "scale", "normal"),
    [
        ("gym/Hopper-v2", 5e-3, False),
        ("gym/Walker2d-v2", 5e-3, False),
        ("gym/HalfCheetah-v2", 0.1, True),
        ("gym/Ant-v2", 0.1, True),
    ],
)
def test_reset_distribution_matches_gym(name, scale, normal):
    """MuJoCo 2.1.0 normalizes free-joint quaternions in ``mj_forward``, so on its engine
    they are unit and the uniform offsets are checked on the other coordinates."""
    count = 4000
    env = _make(name, backend=physics.Mujoco)
    keys = jax.random.split(jax.random.key(0), count)
    data = jax.jit(jax.vmap(lambda key: env.task.reset(key, env.physics)))(keys)
    mj_model = env.physics.mj_model
    offset = np.asarray(data.qpos) - mj_model.qpos0
    if cast(physics.Mujoco, env.physics).engine is not None:
        free = mj_model.jnt_qposadr[mj_model.jnt_type == enums.mjtJoint.mjJNT_FREE]
        quat = (free[:, None] + np.arange(3, 7)).ravel()
        norms = np.linalg.norm(np.asarray(data.qpos)[:, quat].reshape(count, -1, 4), axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-7)
        offset = np.delete(offset, quat, axis=1)
    assert np.abs(offset).max() <= scale
    np.testing.assert_allclose(offset.std(0), scale / np.sqrt(3), rtol=0.1)
    qvel = np.asarray(data.qvel)
    np.testing.assert_allclose(qvel.std(0), scale if normal else scale / np.sqrt(3), rtol=0.1)
    np.testing.assert_allclose(qvel.mean(0), 0.0, atol=5 * scale / np.sqrt(count))


MUJOCO_ONLY = {"gym/Ant-v2"}


@pytest.mark.parametrize("backend", [physics.Mjx, WARP, physics.Mujoco])
@pytest.mark.parametrize("name", [name for name in NAMES if name not in MUJOCO_ONLY])
def test_task_runs_on_backends(name, backend):
    env = mjnax.env.make(name, backend=backend)
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    act = jnp.zeros((4, *cast(Box, env.spec.act).shape))
    transition, _ = jax.jit(jax.vmap(env.step))(keys, act, state)
    assert transition.nobs.shape == (4, *cast(Box, env.spec.obs).shape)
    assert np.isfinite(np.asarray(transition.nobs)).all()


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
@pytest.mark.parametrize("name", sorted(MUJOCO_ONLY))
def test_mujoco_only_tasks_reject_mjx_backends(name, backend):
    with pytest.raises(ValueError, match="does not support"):
        mjnax.env.make(name, backend=backend)


def test_mujoco_only_tasks_run_on_mujoco():
    for name in sorted(MUJOCO_ONLY):
        env = _make(name)
        assert isinstance(env.physics, physics.Mujoco)
        key = jax.random.key(0)
        transition, _ = jax.jit(env.step)(
            key, jnp.zeros(cast(Box, env.spec.act).shape), env.init(key)
        )
        assert np.isfinite(np.asarray(transition.nobs)).all()


def test_rk4_free_joints_need_mujoco_210_from_mujoco_4(monkeypatch):
    monkeypatch.setattr(gym, "_MUJOCO", 4_000_000)
    with pytest.raises(ValueError, match='engine="2.1.0"'):
        mjnax.env.make("gym/Ant-v2")
    for name in sorted(set(NAMES) - NEEDS_ENGINE):
        mjnax.env.make(name)
    monkeypatch.setattr(gym, "_MUJOCO", 3_017_000)
    mjnax.env.make("gym/Ant-v2")


def test_load_rejects_unequal_margins(tmp_path, monkeypatch):
    xml = (gym._ASSETS / "hopper.xml").read_text()
    xml = xml.replace('name="floor"', 'name="floor" margin="0.01"', 1)
    (tmp_path / "hopper.xml").write_text(xml)
    monkeypatch.setattr(gym, "_ASSETS", tmp_path)
    with pytest.raises(ValueError, match="margins"):
        gym.load("hopper.xml")
