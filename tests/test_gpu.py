"""The Mujoco backend in programs compiled for an NVIDIA GPU, against the same programs on the
CPU. The worlds step on the CPU in both, so the physics must match bit for bit; rewards and
observations are computed on the GPU, and match to rounding. Needs a GPU, which CI lacks."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mjnax.env as mx
from mjnax.env import physics

pytestmark = pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs an NVIDIA GPU")

WORLDS, STEPS = 64, 50
NAMES = ("gymnasium/Hopper-v4", "gymnasium/Humanoid-v4", "gym/Hopper-v2", "dmc/CheetahRun")
#: Physics that the library returns: the state, the solver warm start, and derived quantities.
FIELDS = ("qpos", "qvel", "time", "native", "xpos", "xmat", "cvel", "qfrc_actuator", "ncon")


def make(name: str, autoreset: Any = "sync") -> Any:
    """The task on C MuJoCo; the v4 tasks pin its release."""
    env = mx.make(name, autoreset=autoreset, backend=physics.Mujoco)
    assert isinstance(env.physics, physics.Mujoco)
    return env


def rollout(env: Any, key: jax.Array) -> tuple[Any, Any]:
    """Outcomes and last state of worlds under random actions, as one traceable program."""
    keys = jax.random.split(key, WORLDS)
    _, state = jax.vmap(env.reset)(keys, jax.vmap(env.init)(keys))

    def body(state: Any, key: jax.Array) -> tuple[Any, Any]:
        act = jnp.tanh(jax.random.normal(key, (WORLDS, *env.spec.act.shape)))
        out, state = jax.vmap(env.step)(jax.random.split(key, WORLDS), act, state)
        return state, out

    state, outs = jax.lax.scan(body, state, jax.random.split(key, STEPS))
    return outs, state


@pytest.mark.parametrize("name", NAMES)
def test_a_step_on_a_gpu_is_the_cpus_bit_for_bit(name):
    env, cpu = make(name), jax.devices("cpu")[0]
    with jax.default_device(cpu):
        keys = jax.random.split(jax.random.key(0), WORLDS)
        state = jax.vmap(env.init)(keys)
        act = jnp.full((WORLDS, *env.spec.act.shape), 0.3)
        want, want_state = jax.jit(jax.vmap(env.step))(keys, act, state)
    got, got_state = jax.jit(jax.vmap(env.step))(
        *jax.device_put((keys, act, state), jax.devices("gpu")[0])
    )
    assert got.rew.devices() == set(jax.devices("gpu")[:1])
    assert not np.array_equal(got_state.data.qpos, state.data.qpos)
    for field in FIELDS:
        ours, theirs = getattr(got_state.data, field), getattr(want_state.data, field)
        np.testing.assert_array_equal(ours, theirs, err_msg=field)
    np.testing.assert_allclose(got.nobs, want.nobs, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got.rew, want.rew, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("autoreset", ["sync", "nosync"])
@pytest.mark.parametrize("name", NAMES)
def test_a_rollout_with_resets_compiles_as_one_gpu_program(name, autoreset):
    env = make(name, autoreset)
    got, _ = jax.jit(lambda key: rollout(env, key))(jax.random.key(0))
    with jax.default_device(jax.devices("cpu")[0]):
        want, _ = jax.jit(lambda key: rollout(env, key))(jax.random.key(0))
    np.testing.assert_array_equal(got.term, want.term)
    np.testing.assert_allclose(got.rew, want.rew, rtol=1e-3, atol=1e-3)


def test_a_batch_of_rollouts_is_each_rollout():
    env, seeds = make("gymnasium/Hopper-v4"), jax.random.split(jax.random.key(0), 3)
    batch, _ = jax.jit(jax.vmap(lambda key: rollout(env, key)))(seeds)
    for i, seed in enumerate(seeds):
        alone, _ = jax.jit(lambda key: rollout(env, key))(seed)
        np.testing.assert_array_equal(batch.term[i], alone.term)
        np.testing.assert_allclose(batch.rew[i], alone.rew, rtol=1e-5, atol=1e-5)


def test_a_larger_batch_after_a_smaller_one_grows_the_pinned_memory():
    env = make("gymnasium/Hopper-v4")
    for worlds in (2, 512, 8):
        keys = jax.random.split(jax.random.key(0), worlds)
        out, _ = jax.jit(jax.vmap(env.step))(keys, jnp.zeros((worlds, 3)), jax.vmap(env.init)(keys))
        assert np.isfinite(np.asarray(out.nobs)).all()


def test_a_mujoco_warning_fails_the_gpu_program_and_leaves_the_env_usable():
    env, key = make("gymnasium/Hopper-v4"), jax.random.key(0)
    state, step = env.init(key), jax.jit(env.step)
    with pytest.raises(jax.errors.JaxRuntimeError, match="MuJoCo warning in world 0.*BADCTRL"):
        jax.block_until_ready(step(key, jnp.full(3, jnp.nan), state))
    assert np.isfinite(float(step(key, jnp.zeros(3), state)[0].rew))


def test_a_gpu_program_steps_in_float64_under_x64():
    with jax.enable_x64(True):
        env, key = make("dmc/CheetahRun"), jax.random.key(0)
        out, state = jax.jit(env.step)(key, jnp.zeros(6), env.init(key))
        assert out.nobs.dtype == state.data.qpos.dtype == jnp.float64
