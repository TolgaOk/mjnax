"""Tests of the playground/ tasks against MuJoCo Playground 0.2.0, the reference.

Each task is stepped beside Playground's own environment from the same key, on the
same MJX implementation, and must match it bit for bit.
"""

from __future__ import annotations

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import _specs as specs

import mjnax.env
from mjnax.env import physics, playground

registry = pytest.importorskip("mujoco_playground").registry

NAMES = [recipe.name.removeprefix("playground/") for recipe in playground.RECIPES]
STEPS = 10


@pytest.fixture(autouse=True)
def _playground_reacher_on_new_mujoco(monkeypatch):
    """Let Playground build Reacher: it compares MuJoCo versions as strings and
    takes the branch for releases before 3.3.0, which calls ``MjSpec.find_body``."""
    monkeypatch.setattr(specs.MjSpec, "find_body", specs.MjSpec.body, raising=False)


def _reference(name: str, impl: str) -> Any:
    """Playground's environment on an MJX implementation."""
    config = registry.get_default_config(name)
    config.impl = impl
    return registry.load(name, config=config)


def _assert_same_rollout(name: str, impl: str, backend: Any) -> None:
    """Reset from one key and step the same actions in both; compare bit for bit.

    The reset returns data and observation from one jit, as Playground's does, since XLA
    may round fused arithmetic differently across programs. A ``backend`` of ``None`` keeps
    the task's default.
    """
    reference = _reference(name, impl)
    overrides = {} if backend is None else {"backend": backend}
    env = mjnax.env.make(f"playground/{name}", **overrides)
    key = jax.random.PRNGKey(3)
    theirs = jax.jit(reference.reset)(key)
    ours, obs = jax.jit(lambda k: (data := env.init(k), env.obs(data)))(key)
    np.testing.assert_array_equal(obs, theirs.obs)
    acts = jax.random.uniform(key, (STEPS, reference.action_size), minval=-1, maxval=1)
    their_step, our_step = jax.jit(reference.step), jax.jit(env.step)
    for act in acts:
        theirs = their_step(theirs, act)
        out, ours = our_step(key, act, ours)
        np.testing.assert_array_equal(out.nobs, theirs.obs)
        np.testing.assert_array_equal(out.rew, theirs.reward)
        assert bool(out.term) == bool(theirs.done)


@pytest.mark.parametrize("name", NAMES)
def test_task_matches_playground_on_jax(name):
    _assert_same_rollout(name, "jax", physics.Mjx)


@pytest.mark.parametrize("name", NAMES)
def test_task_matches_playground_on_warp(name):
    _assert_same_rollout(name, "warp", None)


@pytest.mark.parametrize("name", ["CartpoleSwingup", "CheetahRun", "FingerTurnHard", "FishSwim"])
def test_task_matches_playground_in_float64(name):
    with jax.enable_x64(True):
        _assert_same_rollout(name, "jax", physics.Mjx)


@pytest.mark.parametrize("name", NAMES)
def test_defaults_follow_playground_config(name):
    config = registry.get_default_config(name)
    env = mjnax.env.make(f"playground/{name}")
    phys = cast(physics.MjxWarp, env.physics)
    assert isinstance(phys, physics.MjxWarp)
    assert (phys.naconmax, phys.njmax) == (config.naconmax, config.njmax)
    assert env.spec.dt == config.ctrl_dt and env.spec.max_eps_len == config.episode_length
    assert phys.mj_model.opt.timestep == config.sim_dt
    reference = _reference(name, "warp")
    assert cast(mjnax.env.Box, env.spec.obs).shape == (reference.observation_size,)
    assert env.task.frame_skip == reference.n_substeps


def test_timesteps_override_the_model():
    env = mjnax.env.make("playground/WalkerWalk", sim_dt=0.005, backend=physics.Mjx)
    assert env.physics.mj_model.opt.timestep == 0.005 and env.task.frame_skip == 5


def test_tasks_run_on_c_mujoco_and_vectorize():
    env = mjnax.env.make("playground/FingerTurnEasy", backend=physics.Mujoco)
    keys = jax.random.split(jax.random.key(0), 3)
    states = jax.vmap(env.init)(keys)
    out, _ = jax.jit(jax.vmap(env.step))(keys, jnp.zeros((3, 2)), states)
    assert out.nobs.shape == (3, *cast(mjnax.env.Box, env.spec.obs).shape)
    assert np.isfinite(np.asarray(out.nobs)).all()


def test_registry_lists_every_playground_task():
    assert sorted(NAMES) == sorted(registry.dm_control_suite.ALL_ENVS)
    envs = mjnax.env.names()
    assert all(f"playground/{name}" in envs for name in NAMES)


def test_warp_backend_is_a_configured_partial():
    backend = playground.CartpoleBalance().backend
    assert isinstance(backend, functools.partial) and backend.func is physics.MjxWarp
