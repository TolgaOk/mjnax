"""Tests of the classic pendulum and cart-pole tasks."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mjnax.env import registry
from mjnax.env.env import Box, Discrete, Env, check_space

CLASSIC = [name for name in registry.names() if name.startswith("mjnax/")]


type ClassicEnv = Env[Any, jax.Array, jax.Array]


def box(space: object) -> Box:
    """Narrow a classic space to its single box."""
    assert isinstance(space, Box)
    return space


def at_pose(env: ClassicEnv, qpos: list[float], qvel: list[float]) -> Env.State:
    """State of ``env`` at a generalized position and velocity."""
    data = env.physics.init(jnp.stack(qpos), jnp.stack(qvel))
    return env.State(data=data)


def zero_action(env: ClassicEnv) -> jax.Array:
    """Action that applies zero control."""
    if isinstance(env.spec.act, Discrete):
        return jnp.int32(env.spec.act.n // 2)
    return jnp.zeros(box(env.spec.act).shape[0])


@pytest.mark.parametrize("name", CLASSIC)
def test_registered_env_matches_spec(name):
    env = registry.make(name)
    key = jax.random.key(0)
    obs, state = env.reset(key, env.init(key))
    nobs = jax.jit(env.step)(key, zero_action(env), state)[0].nobs
    check_space(obs, env.spec.obs)
    check_space(nobs, env.spec.obs)
    assert np.all(np.asarray(obs) >= box(env.spec.obs).low)
    assert np.all(np.asarray(obs) <= box(env.spec.obs).high)
    assert np.isclose(env.spec.dt, 4 * env.physics.mj_model.opt.timestep)


@pytest.mark.parametrize(
    ("name", "upright", "hanging"),
    [
        ("mjnax/Pendulum-v0", [np.pi], [0.0]),
        ("mjnax/DiscretePendulum-v0", [np.pi], [0.0]),
        ("mjnax/CartPole-v0", [0.0, 0.0], [0.0, np.pi]),
        ("mjnax/DiscreteCartPole-v0", [0.0, 0.0], [0.0, np.pi]),
    ],
)
def test_reward_is_vertical_alignment_after_step(name, upright, hanging):
    env = registry.make(name)
    zeros = [0.0] * len(upright)
    for qpos, expected in ((upright, 1.0), (hanging, -1.0)):
        rew = env.step(jax.random.key(0), zero_action(env), at_pose(env, qpos, zeros))[0].rew
        assert np.isclose(float(rew), expected, atol=0.05)


@pytest.mark.parametrize("name", CLASSIC)
def test_reset_noise_follows_key(name):
    still = registry.make(name)
    noisy = registry.make(name, reset_noise_scale=0.1)
    qpos0 = np.asarray(still.physics.mj_model.qpos0)
    np.testing.assert_allclose(still.init(jax.random.key(0)).data.qpos, qpos0, atol=1e-6)
    qpos_a = noisy.init(jax.random.key(0)).data.qpos
    qpos_b = noisy.init(jax.random.key(1)).data.qpos
    assert not np.allclose(qpos_a, qpos_b)
    assert np.all(np.abs(np.asarray(qpos_a) - qpos0) <= 0.1)


@pytest.mark.parametrize(
    ("discrete", "continuous"),
    [
        ("mjnax/DiscretePendulum-v0", "mjnax/Pendulum-v0"),
        ("mjnax/DiscreteCartPole-v0", "mjnax/CartPole-v0"),
    ],
)
def test_integer_action_selects_evenly_spaced_control(discrete, continuous):
    env_d, env_c = registry.make(discrete), registry.make(continuous)
    key = jax.random.key(0)
    step_d_fn, step_c_fn = jax.jit(env_d.step), jax.jit(env_c.step)
    for index, ctrl in enumerate((-1.0, 0.0, 1.0)):
        rew_d = step_d_fn(key, jnp.int32(index), env_d.init(key))[0].rew
        rew_c = step_c_fn(key, jnp.array([ctrl]), env_c.init(key))[0].rew
        np.testing.assert_allclose(rew_d, rew_c, atol=1e-6)


def test_discrete_pendulum_observation_is_one_hot_grid_cell():
    env = registry.make("mjnax/DiscretePendulum-v0")
    assert box(env.spec.obs).shape == (31 * 11,)
    angle, vel = np.meshgrid(
        np.linspace(-np.pi, np.pi, 31, endpoint=False) + 1e-3,
        np.linspace(-np.pi, np.pi, 11, endpoint=False) + 1e-3,
    )
    obs = jax.jit(jax.vmap(lambda q, v: env.obs(at_pose(env, [q], [v]))))(
        angle.ravel(), vel.ravel()
    )
    np.testing.assert_array_equal(obs.sum(axis=1), 1.0)
    assert len(set(np.asarray(obs.argmax(axis=1)).tolist())) == 31 * 11


def test_discrete_pendulum_wraps_angle():
    env = registry.make("mjnax/DiscretePendulum-v0")
    obs_a = env.obs(at_pose(env, [0.3], [0.0]))
    obs_b = env.obs(at_pose(env, [0.3 + 2 * np.pi], [0.0]))
    np.testing.assert_array_equal(obs_a, obs_b)


def test_discrete_cartpole_observes_cart_velocity():
    env = registry.make("mjnax/DiscreteCartPole-v0")
    assert box(env.spec.obs).shape == (7 * 11 * 11 * 11,)
    slow = env.obs(at_pose(env, [0.0, 0.0], [-2.0, 0.0]))
    fast = env.obs(at_pose(env, [0.0, 0.0], [2.0, 0.0]))
    assert int(slow.argmax()) != int(fast.argmax())
    moved = env.obs(at_pose(env, [0.5, 0.0], [-2.0, 0.0]))
    assert int(moved.argmax()) != int(slow.argmax())


@pytest.mark.parametrize("name", ["mjnax/DiscretePendulum-v0", "mjnax/DiscreteCartPole-v0"])
def test_discrete_actions_are_integers(name):
    env = registry.make(name)
    assert isinstance(env.spec.act, Discrete) and env.spec.act.n == 3
    state = env.init(jax.random.key(0))
    with pytest.raises(AssertionError):
        env.step(jax.random.key(1), jnp.float32(1.0), state)
    with pytest.raises(AssertionError):
        env.step(jax.random.key(1), jax.nn.one_hot(1, 3), state)


def test_discrete_space_needs_a_value():
    with pytest.raises(ValueError, match="at least one"):
        Discrete(0)
