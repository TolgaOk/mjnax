"""Parity of the ported Gymnasium v5 tasks with Gymnasium 1.4.0."""

from __future__ import annotations

import dataclasses
import functools
import inspect
from typing import cast

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv

import mjnax.env
from mjnax.env import gymnasium as tasks
from mjnax.env import physics
from mjnax.env.env import Box

RECIPES = {recipe.name: recipe for recipe in tasks.RECIPES}
NAMES = list(RECIPES)
STEPS = 100
NON_GYMNASIUM_FIELDS = {"backend", "engine", "solver"}


def reference(name: str) -> MujocoEnv:
    """The Gymnasium environment of a task, without wrappers."""
    return cast(MujocoEnv, gymnasium.make(name.removeprefix("gymnasium/")).unwrapped)


@pytest.mark.parametrize("name", NAMES)
def test_recipe_defaults_match_gymnasium_constructor(name):
    recipe = RECIPES[name]
    parameters = inspect.signature(type(reference(name)).__init__).parameters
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


@pytest.mark.parametrize("name", NAMES)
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
            transition, state = step(key, jnp.asarray(act), state)
            np.testing.assert_allclose(
                transition.nobs, ref_obs, rtol=1e-9, atol=1e-9, err_msg=f"step {t}"
            )
            np.testing.assert_allclose(transition.rew, float(ref_rew), rtol=1e-9, atol=1e-9)
            assert bool(transition.term) == ref_term, f"step {t}"


@pytest.mark.parametrize("name", NAMES)
def test_reset_distribution_matches_gymnasium(name):
    count = 400
    env = mjnax.env.make(name, backend=physics.Mujoco)
    ref = reference(name)
    keys = jax.random.split(jax.random.key(0), count)
    data = jax.jit(jax.vmap(lambda k: env.task.reset(k, env.physics)))(keys)
    ours = np.concatenate([np.asarray(data.qpos), np.asarray(data.qvel)], axis=1)
    theirs = []
    for seed in range(count):
        ref.reset(seed=seed)
        theirs.append(np.concatenate([ref.data.qpos, ref.data.qvel]))
    theirs = np.asarray(theirs)
    scale = np.maximum(theirs.std(axis=0), 1e-12)
    np.testing.assert_allclose(
        ours.mean(axis=0), theirs.mean(axis=0), atol=float(6 * scale.max() / np.sqrt(count))
    )
    np.testing.assert_allclose(ours.std(axis=0), theirs.std(axis=0), rtol=0.2, atol=1e-7)


MJX_UNSUPPORTED = {"gymnasium/Ant-v5"}
WARP = functools.partial(physics.MjxWarp, naconmax=256, njmax=128)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
@pytest.mark.parametrize("name", [name for name in NAMES if name not in MJX_UNSUPPORTED])
def test_task_runs_on_mjx_backends(name, backend):
    solver = "newton" if RECIPES[name].solver == "pgs" else RECIPES[name].solver
    env = mjnax.env.make(name, backend=backend, solver=solver)
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    act = jnp.zeros((4, *cast(Box, env.spec.act).shape))
    transition, state = jax.jit(jax.vmap(env.step))(keys, act, state)
    assert transition.nobs.shape == (4, *cast(Box, env.spec.obs).shape)
    assert np.isfinite(np.asarray(transition.nobs)).all()


def test_pgs_models_reject_mjx_backends():
    with pytest.raises(ValueError, match="PGS solver"):
        mjnax.env.make("gymnasium/Humanoid-v5", backend=physics.Mjx)


@pytest.mark.parametrize("backend", [physics.Mjx, WARP])
@pytest.mark.parametrize("name", sorted(MJX_UNSUPPORTED))
def test_unsupported_tasks_reject_mjx_backends(name, backend):
    with pytest.raises(ValueError, match="does not support"):
        mjnax.env.make(name, backend=backend)
