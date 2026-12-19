"""The C MuJoCo backend steps a batch exactly as it steps one world at a time."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mjnax.env as mx
from mjnax.env import physics
from mjnax.env.env import Box

WORLDS, STEPS = 6, 30


def make(name: str, nthread: int | None = None) -> mx.Env[Any, Any, Any]:
    """Environment on the C backend with a given number of threads."""
    backend = functools.partial(physics.Mujoco, nthread=nthread)
    return mx.make(name, autoreset="fresh", backend=backend)


def act_shape(env: mx.Env[Any, Any, Any]) -> tuple[int, ...]:
    """Shape of the single action box."""
    assert isinstance(env.spec.act, Box)
    return env.spec.act.shape


def rollout(env: mx.Env[Any, Any, Any], step: Any, init: Any) -> list[Any]:
    """Observations, rewards, flags, and full data of a random-action rollout with resets."""
    keys = jax.random.split(jax.random.key(0), (STEPS, WORLDS))
    acts = jax.random.uniform(jax.random.key(1), (STEPS, WORLDS, *act_shape(env)), minval=-1)
    state, out = init(jax.random.split(jax.random.key(2), WORLDS)), []
    for key, act in zip(keys, acts, strict=True):
        obs, state, rew, term, trun = step(key, state, act)
        out.append((obs, rew, term, trun, state.data))
    return out


def one_at_a_time(env: mx.Env[Any, Any, Any]) -> tuple[Any, Any]:
    """Step and init that loop over worlds, so the host sees one world per call."""
    step, init = jax.jit(env.step), jax.jit(env.init)

    def steps(keys, state, acts):
        worlds = [
            step(keys[i], jax.tree.map(lambda x, i=i: x[i], state), acts[i]) for i in range(WORLDS)
        ]
        return jax.tree.map(lambda *xs: jnp.stack(xs), *worlds)

    def inits(keys):
        return jax.tree.map(lambda *xs: jnp.stack(xs), *[init(k) for k in keys])

    return steps, inits


def assert_bits_equal(a: Any, b: Any) -> None:
    """Assert two pytrees are equal leaf by leaf, bit for bit."""
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("name", ["gymnasium/Hopper-v5", "gymnasium/Humanoid-v5"])
def test_a_batch_steps_exactly_as_one_world_at_a_time(name):
    env = make(name)
    batched = rollout(env, jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(env.init)))
    single = rollout(env, *one_at_a_time(env))
    assert sum(int(jnp.sum(term | trun)) for _, _, term, trun, _ in single) > 0
    assert_bits_equal(batched, single)


def test_thread_count_does_not_change_results():
    one, many = make("gymnasium/Hopper-v5", 1), make("gymnasium/Hopper-v5", 4)
    results = [
        rollout(env, jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(env.init)))
        for env in (one, many)
    ]
    assert_bits_equal(*results)


def test_nested_batches_step_as_a_flat_batch():
    env = make("gymnasium/Hopper-v5")
    keys = jax.random.split(jax.random.key(3), (2, 3))
    state = jax.jit(jax.vmap(jax.vmap(env.init)))(keys)
    acts = jnp.full((2, 3, *act_shape(env)), 0.5)
    nested = jax.jit(jax.vmap(jax.vmap(env.step)))(keys, state, acts)
    flat = jax.jit(jax.vmap(env.step))(
        keys.reshape(6),
        jax.tree.map(lambda x: x.reshape(6, *x.shape[2:]), state),
        acts.reshape(6, -1),
    )
    assert_bits_equal(jax.tree.map(lambda x: x.reshape(6, *x.shape[2:]), nested), flat)


def test_thread_count_must_be_positive():
    model = mx.make("gymnasium/Hopper-v5").physics.mj_model
    with pytest.raises(ValueError, match="nthread"):
        physics.Mujoco(model, nthread=0)
