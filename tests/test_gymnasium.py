"""Parity of the ported Gymnasium v5 and v4 tasks with Gymnasium 1.4.0.

The v4 tasks step MuJoCo 2.3.7, so their trajectories are checked against a recording of
Gymnasium on MuJoCo 2.3.7 in ``test_engines.py`` rather than the installed Gymnasium.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
from typing import cast
from unittest import mock

import gymnasium
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium.envs.registration import load_env_creator
from mujoco import _functions as functions

import mjnax.env
from mjnax.env import gymnasium as tasks
from mjnax.env import physics
from mjnax.env.env import Box

RECIPES = {recipe.name: recipe for recipe in tasks.RECIPES}
NAMES = list(RECIPES)
V5 = [name for name in NAMES if name.endswith("-v5")]
V4 = [name for name in NAMES if name.endswith("-v4")]
STEPS = 100
NON_GYMNASIUM_FIELDS = {"backend", "engine", "solver"}
#: Tasks whose Gymnasium constructor refuses MuJoCo 3 for the dynamics, which the spaces
#: and resets compared here do not depend on.
BEFORE_MUJOCO_3 = {"gymnasium/Pusher-v4"}


def reference(name: str) -> MujocoEnv:
    """The Gymnasium environment of a task, without wrappers, on the installed MuJoCo."""
    allow = name in BEFORE_MUJOCO_3
    with mock.patch.object(mujoco, "__version__", "2.3.7") if allow else contextlib.nullcontext():
        return cast(MujocoEnv, gymnasium.make(name.removeprefix("gymnasium/")).unwrapped)


@pytest.mark.parametrize("name", NAMES)
def test_recipe_defaults_match_gymnasium_constructor(name):
    recipe = RECIPES[name]
    entry_point = cast(str, gymnasium.spec(name.removeprefix("gymnasium/")).entry_point)
    parameters = inspect.signature(load_env_creator(entry_point).__init__).parameters
    for field in dataclasses.fields(recipe):
        if field.name in NON_GYMNASIUM_FIELDS:
            continue
        assert getattr(recipe, field.name) == parameters[field.name].default, field.name


@pytest.mark.parametrize("name", NAMES)
def test_spec_matches_gymnasium(name):
    env, ref = mjnax.env.make(name), reference(name)
    obs, act = cast(Box, env.spec.obs), cast(Box, env.spec.act)
    ref_act = cast(gymnasium.spaces.Box, ref.action_space)
    assert obs.shape == ref.observation_space.shape
    assert act.shape == ref_act.shape
    np.testing.assert_allclose(act.low, ref_act.low, rtol=1e-6)
    np.testing.assert_allclose(act.high, ref_act.high, rtol=1e-6)
    assert env.spec.dt == pytest.approx(ref.dt)
    assert env.spec.max_eps_len == gymnasium.spec(name.removeprefix("gymnasium/")).max_episode_steps


@pytest.mark.parametrize("name", V5)
def test_trajectory_matches_gymnasium_on_mujoco(name):
    """Compare every step of a random-action rollout, continuing past termination."""
    with jax.enable_x64(True):
        env = mjnax.env.make(name, backend=physics.Mujoco)
        ref = reference(name)
        ref_obs, _ = ref.reset(seed=0)
        state = env.State(data=env.physics.init(ref.data.qpos.copy(), ref.data.qvel.copy()))
        np.testing.assert_allclose(env.obs(state), ref_obs, rtol=1e-12, atol=1e-12)
        step = jax.jit(env.step)
        space = cast(gymnasium.spaces.Box, ref.action_space)
        actions = np.random.default_rng(0).uniform(space.low, space.high, (STEPS, *space.shape))
        key = jax.random.key(0)
        for t, act in enumerate(actions):
            ref_obs, ref_rew, ref_term, _, _ = ref.step(act)
            out, state = step(key, jnp.asarray(act), state)
            np.testing.assert_allclose(out.nobs, ref_obs, rtol=1e-9, atol=1e-9, err_msg=f"step {t}")
            np.testing.assert_allclose(out.rew, float(ref_rew), rtol=1e-9, atol=1e-9)
            assert bool(out.term) == ref_term, f"step {t}"


@pytest.mark.parametrize("name", NAMES)
def test_reset_distribution_matches_gymnasium(name):
    """The v4 references normalize their quaternions, as MuJoCo 2.3.7 does in place when it
    computes positions and the installed MuJoCo does not."""
    count = 400
    env = mjnax.env.make(name, backend=physics.Mujoco)
    ref = reference(name)
    keys = jax.random.split(jax.random.key(0), count)
    data = jax.jit(jax.vmap(lambda k: env.task.reset(k, env.physics)))(keys)
    ours = np.concatenate([np.asarray(data.qpos), np.asarray(data.qvel)], axis=1)
    theirs = []
    for seed in range(count):
        ref.reset(seed=seed)
        qpos = ref.data.qpos.copy()
        if name in V4:
            functions.mj_normalizeQuat(ref.model, qpos)
        theirs.append(np.concatenate([qpos, ref.data.qvel]))
    theirs = np.asarray(theirs)
    scale = np.maximum(theirs.std(axis=0), 1e-12)
    np.testing.assert_allclose(
        ours.mean(axis=0), theirs.mean(axis=0), atol=float(6 * scale.max() / np.sqrt(count))
    )
    np.testing.assert_allclose(ours.std(axis=0), theirs.std(axis=0), rtol=0.2, atol=1e-7)


MJX_UNSUPPORTED = {"gymnasium/Ant-v5"}
WARP = functools.partial(physics.MjxWarp, naconmax=256, njmax=128)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
@pytest.mark.parametrize("name", [name for name in V5 if name not in MJX_UNSUPPORTED])
def test_task_runs_on_mjx_backends(name, backend):
    solver = "newton" if RECIPES[name].solver == "pgs" else RECIPES[name].solver
    env = mjnax.env.make(name, backend=backend, solver=solver)
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    act = jnp.zeros((4, *cast(Box, env.spec.act).shape))
    obs = jax.jit(jax.vmap(env.step))(keys, act, state)[0].nobs
    assert obs.shape == (4, *cast(Box, env.spec.obs).shape)
    assert np.isfinite(np.asarray(obs)).all()


def test_pgs_models_reject_mjx_backends():
    with pytest.raises(ValueError, match="PGS solver"):
        mjnax.env.make("gymnasium/Humanoid-v5", backend=physics.Mjx)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
@pytest.mark.parametrize("name", sorted(MJX_UNSUPPORTED))
def test_unsupported_tasks_reject_mjx_backends(name, backend):
    with pytest.raises(ValueError, match="does not support"):
        mjnax.env.make(name, backend=backend)


@pytest.mark.parametrize("engine", [None, "3.1.6"])
@pytest.mark.parametrize("name", V4)
def test_v4_tasks_run_only_on_mujoco_237(name, engine):
    with pytest.raises(ValueError, match="only on the MuJoCo 2.3.7 engine"):
        mjnax.env.make(name, engine=engine)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
def test_v4_tasks_reject_mjx_backends(backend):
    with pytest.raises(ValueError, match="only on the Mujoco backend"):
        mjnax.env.make("gymnasium/Hopper-v4", backend=backend)
