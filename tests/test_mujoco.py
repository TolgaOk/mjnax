"""The C MuJoCo backend steps a batch exactly as it steps one world at a time."""

from __future__ import annotations

import dataclasses
import gc
import weakref
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import _structs as structs

import mjnax.env as mx
from mjnax.env import physics
from mjnax.env.env import Box

WORLDS, STEPS = 6, 30


def make(name: str) -> mx.Env[Any, Any, Any]:
    """Environment on the C backend that restarts finished episodes."""
    return mx.make(name, autoreset="sync", backend=physics.Mujoco)


def act_shape(env: mx.Env[Any, Any, Any]) -> tuple[int, ...]:
    """Shape of the single action box."""
    assert isinstance(env.spec.act, Box)
    return env.spec.act.shape


def rollout(env: mx.Env[Any, Any, Any], step: Any, init: Any, steps: int = STEPS) -> list[Any]:
    """Observations, rewards, flags, and full data of a random-action rollout with resets."""
    keys = jax.random.split(jax.random.key(0), (steps, WORLDS))
    acts = jax.random.uniform(jax.random.key(1), (steps, WORLDS, *act_shape(env)), minval=-1)
    state, out = init(jax.random.split(jax.random.key(2), WORLDS)), []
    for key, act in zip(keys, acts, strict=True):
        res, state = step(key, act, state)
        out.append((res.nobs, res.rew, res.term, res.trun, state.data))
    return out


def one_at_a_time(env: mx.Env[Any, Any, Any]) -> tuple[Any, Any]:
    """Step and init that loop over worlds, so the host sees one world per call."""
    step, init = jax.jit(env.step), jax.jit(env.init)

    def steps(keys, acts, state):
        worlds = [
            step(keys[i], acts[i], jax.tree.map(lambda x, i=i: x[i], state)) for i in range(WORLDS)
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


def test_nested_batches_step_as_a_flat_batch():
    env = make("gymnasium/Hopper-v5")
    keys = jax.random.split(jax.random.key(3), (2, 3))
    state = jax.jit(jax.vmap(jax.vmap(env.init)))(keys)
    acts = jnp.full((2, 3, *act_shape(env)), 0.5)
    nested = jax.jit(jax.vmap(jax.vmap(env.step)))(keys, acts, state)
    flat = jax.jit(jax.vmap(env.step))(
        keys.reshape(6),
        acts.reshape(6, -1),
        jax.tree.map(lambda x: x.reshape(6, *x.shape[2:]), state),
    )
    assert_bits_equal(jax.tree.map(lambda x: x.reshape(6, *x.shape[2:]), nested), flat)


def test_step_or_init_runs_the_branch_of_each_world():
    env = make("gymnasium/Hopper-v5")
    phys, nstep, nu = env.physics, env.task.frame_skip, env.physics.mj_model.nu
    assert isinstance(phys, physics.Mujoco)
    keys = jax.random.split(jax.random.key(4), WORLDS)
    data = jax.vmap(env.init)(keys).data
    start = jax.vmap(env.init)(jax.random.split(jax.random.key(5), WORLDS)).data
    ctrl = jnp.full((WORLDS, nu), 0.3)
    done = jnp.arange(WORLDS) % 2 == 0
    fused = jax.jit(jax.vmap(lambda d, c, f, q, v: phys.step_or_init(d, c, nstep, f, q, v)))(
        data, ctrl, done, start.qpos, start.qvel
    )
    stepped = jax.vmap(lambda d, c: phys.step(d, c, nstep))(data, ctrl)
    fresh = jax.vmap(phys.init)(start.qpos, start.qvel)
    assert_bits_equal(fused, jax.vmap(phys.where)(done, fresh, stepped))


class Unfused:
    """The C backend without ``step_or_init``, so that restarts run after the step."""

    def __init__(self, physics: Any) -> None:
        self._physics = physics

    def __getattr__(self, name: str) -> Any:
        if name == "step_or_init":
            raise AttributeError(name)
        return getattr(self._physics, name)


FUSED = {
    "gymnasium/Hopper-v5": True,
    "playground/FingerTurnEasy": True,
    "playground/ReacherEasy": True,
    "playground/FishSwim": True,
    "playground/CheetahRun": False,
}


@pytest.mark.parametrize("autoreset", ["sync", "nosync"])
@pytest.mark.parametrize("name", FUSED)
def test_fused_restarts_equal_restarts_after_the_step(name, autoreset):
    env = mx.make(name, autoreset=autoreset, backend=physics.Mujoco)
    env = dataclasses.replace(env, spec=dataclasses.replace(env.spec, max_eps_len=4))
    plain = dataclasses.replace(env, physics=Unfused(env.physics))
    one = env.init(jax.random.key(0))
    ctrl = env.task.ctrl(jnp.zeros(act_shape(env)))
    fused = env._fused(jax.random.key(1), one.data, ctrl, jnp.bool_(True))
    assert (fused is not None) == FUSED[name]
    results = [
        rollout(e, jax.jit(jax.vmap(e.step)), jax.jit(jax.vmap(e.init)), steps=12)
        for e in (env, plain)
    ]
    assert sum(int(jnp.sum(term | trun)) for _, _, term, trun, _ in results[0]) > 0
    assert_bits_equal(*results)


def test_eager_python_path_calls_free_the_physics():
    xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    sim = physics.Mujoco(structs.MjModel.from_xml_string(xml), native=False)
    qpos, qvel = jnp.zeros(7).at[3].set(1.0), jnp.zeros(6)
    jax.block_until_ready(sim.step(sim.init(qpos, qvel), jnp.zeros(0), 2))
    jax.block_until_ready(jax.vmap(sim.init)(jnp.tile(qpos, (3, 1)), jnp.tile(qvel, (3, 1))))
    ref = weakref.ref(sim)
    del sim
    gc.collect()
    assert ref() is None
