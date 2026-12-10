"""Tests of the physics, environment, registry, and rendering components."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import mjx

from mjnax.env import physics, registry
from mjnax.env.env import Box, Env, Spec, check_space
from mjnax.render import render

ASSET = Path(__file__).parents[1] / "mjnax" / "assets" / "pendulum.xml"


@dataclasses.dataclass(frozen=True)
class HoldTask:
    """Minimal task that applies the action as control and rewards the hinge angle."""

    def reset(self, key: jax.Array, phys: physics.Physics, /) -> mjx.Data:
        """Start at the model's reference pose with a random velocity."""
        qvel = jax.random.uniform(key, (phys.mj_model.nv,))
        return phys.init(jnp.asarray(phys.mj_model.qpos0), qvel)

    def advance(
        self, key: jax.Array, act: jax.Array, data: mjx.Data, phys: physics.Physics, /
    ) -> mjx.Data:
        """Apply the action as control."""
        return phys.step(data, act)

    def obs(self, data: mjx.Data, /) -> jax.Array:
        """Observe the generalized position and velocity."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: mjx.Data, act: jax.Array, next_data: mjx.Data, /) -> jax.Array:
        """Reward the change of the hinge angle."""
        return next_data.qpos[0] - data.qpos[0]

    def term(self, data: mjx.Data, act: jax.Array, next_data: mjx.Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def make_env(frame_skip: int = 2) -> Env[mjx.Data, jax.Array, jax.Array]:
    """Build the test environment."""
    phys = physics.load(ASSET, frame_skip=frame_skip)
    spec = Spec(
        name="test/Hold",
        obs=Box(shape=(2,)),
        act=Box(shape=(1,), low=-1.0, high=1.0),
        dt=phys.dt,
        max_eps_len=None,
    )
    return Env(spec=spec, physics=phys, task=HoldTask())


def test_physics_rejects_nonpositive_frame_skip():
    with pytest.raises(ValueError, match="frame_skip"):
        physics.load(ASSET, frame_skip=0)


def test_physics_step_advances_one_control_step():
    phys = physics.load(ASSET, frame_skip=3)
    data = phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))
    data = jax.jit(phys.step)(data, jnp.zeros(phys.mj_model.nu))
    assert np.isclose(float(data.time), phys.dt)
    assert np.isclose(phys.dt, 3 * phys.mj_model.opt.timestep)


def test_physics_init_checks_shapes():
    phys = physics.load(ASSET)
    with pytest.raises(AssertionError):
        phys.init(jnp.zeros(phys.mj_model.nq + 1), jnp.zeros(phys.mj_model.nv))


def test_env_step_returns_transition_matching_spec():
    env = make_env()
    key = jax.random.key(0)
    obs, state = env.reset(key, env.init(key))
    step, state = jax.jit(env.step)(key, jnp.ones(1), state)
    check_space(obs, env.spec.obs)
    check_space(step.nobs, env.spec.obs)
    assert step.rew.shape == () and step.term.dtype == jnp.bool_
    assert not bool(step.trun)
    np.testing.assert_allclose(env.obs(state), step.nobs)


def test_env_step_rejects_wrong_action_shape():
    env = make_env()
    state = env.init(jax.random.key(0))
    with pytest.raises(AssertionError):
        env.step(jax.random.key(1), jnp.ones(2), state)


def test_env_reset_depends_on_key():
    env = make_env()
    obs_a, _ = env.reset(jax.random.key(0), env.init(jax.random.key(0)))
    obs_b, _ = env.reset(jax.random.key(1), env.init(jax.random.key(0)))
    obs_c, _ = env.reset(jax.random.key(0), env.init(jax.random.key(2)))
    assert not np.allclose(obs_a, obs_b)
    np.testing.assert_allclose(obs_a, obs_c)


def test_env_vectorizes_over_worlds():
    env = make_env()
    keys = jax.random.split(jax.random.key(0), 4)
    state = jax.vmap(env.init)(keys)
    step, state = jax.jit(jax.vmap(env.step))(keys, jnp.zeros((4, 1)), state)
    assert step.nobs.shape == (4, 2)
    assert step.rew.shape == (4,)


def test_make_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown environment"):
        registry.make("unknown/Env-v0")


def test_render_returns_one_frame_per_position():
    phys = physics.load(ASSET)
    qpos = np.linspace(0.0, np.pi, 3)[:, None]
    frames = render(phys.mj_model, qpos, height=32, width=48)
    assert frames.shape == (3, 32, 48, 3)
    assert frames.dtype == np.uint8


def test_make_overrides_recipe_fields_without_changing_default():
    env = registry.make("classic/Pendulum-v0", frame_skip=2)
    assert np.isclose(env.spec.dt, 2 * env.physics.mj_model.opt.timestep)
    default = registry.make("classic/Pendulum-v0")
    assert np.isclose(default.spec.dt, 4 * default.physics.mj_model.opt.timestep)


def test_make_rejects_unknown_override():
    with pytest.raises(TypeError):
        registry.make("classic/Pendulum-v0", unknown=1)


type Named = dict[str, jax.Array]


@dataclasses.dataclass(frozen=True)
class NamedTask:
    """Task with dictionary observations and actions."""

    def reset(self, key: jax.Array, phys: physics.Physics, /) -> mjx.Data:
        """Start at the model's reference pose at rest."""
        return phys.init(jnp.asarray(phys.mj_model.qpos0), jnp.zeros(phys.mj_model.nv))

    def advance(
        self, key: jax.Array, act: Named, data: mjx.Data, phys: physics.Physics, /
    ) -> mjx.Data:
        """Apply the named torque as control."""
        return phys.step(data, act["torque"])

    def obs(self, data: mjx.Data, /) -> Named:
        """Observe named position and velocity."""
        return {"qpos": data.qpos, "qvel": data.qvel}

    def reward(self, data: mjx.Data, act: Named, next_data: mjx.Data, /) -> jax.Array:
        """Penalize torque."""
        return -jnp.sum(act["torque"] ** 2)

    def term(self, data: mjx.Data, act: Named, next_data: mjx.Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def test_env_accepts_pytree_spaces():
    phys = physics.load(ASSET)
    spec = Spec(
        name="test/Named",
        obs={"qpos": Box(shape=(1,)), "qvel": Box(shape=(1,))},
        act={"torque": Box(shape=(1,), low=-1.0, high=1.0)},
        dt=phys.dt,
        max_eps_len=None,
    )
    env = Env(spec=spec, physics=phys, task=NamedTask())
    key = jax.random.key(0)
    step, _ = jax.jit(env.step)(key, {"torque": jnp.ones(1)}, env.init(key))
    check_space(step.nobs, spec.obs)
    unnamed: Any = jnp.ones(1)
    with pytest.raises(AssertionError):
        env.step(key, unnamed, env.init(key))


def test_box_rejects_bounds_that_do_not_broadcast():
    with pytest.raises(ValueError):
        Box(shape=(2,), low=np.zeros(3))
