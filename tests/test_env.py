"""Tests of the physics, environment, registry, and rendering components."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import mjx

from mjnax import physics, registry
from mjnax.env import Env, Spec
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

    def term(self, data: mjx.Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def make_env(frame_skip: int = 2) -> Env[mjx.Data]:
    """Build the test environment."""
    phys = physics.load(ASSET, frame_skip=frame_skip)
    spec = Spec(
        name="test/Hold",
        obs_shape=(2,),
        act_shape=(1,),
        act_low=(-1.0,),
        act_high=(1.0,),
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
    assert obs.shape == env.spec.obs_shape
    assert step.nobs.shape == env.spec.obs_shape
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
    assert step.nobs.shape == (4, *env.spec.obs_shape)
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
