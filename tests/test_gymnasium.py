"""Parity of the Gymnasium v5 tasks with Gymnasium's CPU implementation."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mjnax import registry
from mjnax.env import Box
from mjnax.tasks import gymnasium as tasks

NAMES = [recipe.name for recipe in tasks.RECIPES]
PGS_TASKS = {"gymnasium/Humanoid-v5", "gymnasium/HumanoidStandup-v5"}


def gym_id(name: str) -> str:
    """Gymnasium id of a qualified name."""
    return name.removeprefix("gymnasium/")


def box(space: object) -> Box:
    """Narrow a space to its single box."""
    assert isinstance(space, Box)
    return space


@pytest.mark.parametrize("recipe", tasks.RECIPES, ids=NAMES)
def test_recipe_defaults_match_native_task(recipe):
    params = inspect.signature(recipe.native.__init__).parameters
    native = {name: p.default for name, p in params.items() if name not in ("self", "physics")}
    fields = {f.name: f.default for f in dataclasses.fields(recipe) if f.name != "impl"}
    assert fields == native


@pytest.mark.parametrize("name", NAMES)
def test_spec_matches_gymnasium(name):
    env = registry.make(name)
    reference: Any = gymnasium.make(gym_id(name))
    assert box(env.spec.obs).shape == reference.observation_space.shape
    np.testing.assert_array_equal(box(env.spec.act).low, reference.action_space.low)
    np.testing.assert_array_equal(box(env.spec.act).high, reference.action_space.high)
    assert np.isclose(env.spec.dt, reference.unwrapped.dt)
    assert env.spec.max_eps_len == reference.spec.max_episode_steps


@pytest.mark.parametrize("name", NAMES)
def test_one_step_matches_gymnasium_in_float64(name):
    rng = np.random.default_rng(0)
    reference: Any = gymnasium.make(gym_id(name)).unwrapped
    reference.reset(seed=0)
    with jax.enable_x64(True):
        env = registry.make(name)
        step = jax.jit(env.step)
        task = env.task
        assert isinstance(task, tasks.GymnasiumTask)
        native = task.native
        for _ in range(3):
            qpos = reference.init_qpos + rng.uniform(-0.01, 0.01, reference.model.nq)
            qvel = reference.init_qvel + rng.uniform(-0.01, 0.01, reference.model.nv)
            act = rng.uniform(reference.action_space.low, reference.action_space.high)
            reference.set_state(qpos, qvel)
            obs, rew, term, _, _ = reference.step(act)
            rew = float(rew)
            state = env.State(data=native.set_state(jnp.asarray(qpos), jnp.asarray(qvel)))
            out, _ = step(jax.random.key(0), jnp.asarray(act), state)
            scale = np.abs(obs).max() if name in PGS_TASKS else 1.0
            tol = 2e-4 if name in PGS_TASKS else 1e-8
            assert np.abs(np.asarray(out.nobs) - obs).max() <= tol * scale
            assert abs(float(out.rew) - rew) <= tol * max(1.0, abs(rew))
            assert bool(out.term) == term


@pytest.mark.parametrize("name", NAMES)
def test_reset_distribution_matches_gymnasium(name):
    reference: Any = gymnasium.make(gym_id(name)).unwrapped
    reference_qpos = []
    for seed in range(400):
        reference.reset(seed=seed)
        reference_qpos.append(reference.data.qpos.copy())
    env = registry.make(name)
    keys = jax.random.split(jax.random.key(0), 400)
    qpos = np.asarray(jax.vmap(env.init)(keys).data.qpos)
    reference_qpos = np.asarray(reference_qpos)
    spread = reference_qpos.std(axis=0)
    np.testing.assert_allclose(
        qpos.mean(axis=0), reference_qpos.mean(axis=0), atol=0.2 * spread.max() + 1e-6
    )
    np.testing.assert_allclose(qpos.std(axis=0), spread, rtol=0.2, atol=1e-6)
