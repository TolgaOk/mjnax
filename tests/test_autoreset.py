"""Next-step autoreset matches a hand-written reset loop; restarts follow ``restart``."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mjnax.env
from mjnax.env import Box, physics

WORLDS, STEPS, LIMIT = 4, 24, 7
CASES = [
    ("gymnasium/Hopper-v5", physics.Mjx),
    ("gymnasium/Hopper-v5", physics.Mujoco),
    ("playground/FingerSpin", None),
]


MODES = {
    "off": ("off", "fresh"),
    "sync": ("sync", "fresh"),
    "nosync": ("nosync", "fresh"),
    "cached": ("sync", "cached"),
}


def make(name: str, backend: Any, mode: str) -> mjnax.env.Env[Any, Any, Any]:
    """Environment with a short episode limit so that rollouts truncate."""
    kwargs = {} if backend is None else {"backend": backend}
    autoreset, restart = MODES[mode]
    env = mjnax.env.make(name, cast(Any, autoreset), cast(Any, restart), **kwargs)
    return dataclasses.replace(env, spec=dataclasses.replace(env.spec, max_eps_len=LIMIT))


def inputs(env: mjnax.env.Env[Any, Any, Any]) -> tuple[jax.Array, jax.Array]:
    """Per-step world keys and random actions."""
    shape = cast(Box, env.spec.act).shape
    keys = jax.random.split(jax.random.key(0), STEPS * WORLDS).reshape(STEPS, WORLDS)
    acts = jax.random.uniform(jax.random.key(1), (STEPS, WORLDS, *shape), minval=-1, maxval=1)
    return keys, acts


def reference(env: mjnax.env.Env[Any, Any, Any], keys: jax.Array, acts: jax.Array) -> list[Any]:
    """Next-step resets written out with ``init`` and ``where`` on the plain environment."""
    step, init = jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(env.init))
    where, obs_of = jax.jit(jax.vmap(env.where)), jax.jit(jax.vmap(env.obs))
    state = init(jax.random.split(jax.random.key(2), WORLDS))
    t, done, out = jnp.zeros(WORLDS, jnp.int32), jnp.zeros(WORLDS, bool), []
    for key, act in zip(keys, acts, strict=True):
        got, stepped = step(key, act, state)
        rew, term = got.rew, got.term
        state = where(done, init(key), stepped)
        trun = t + 1 >= LIMIT
        out.append((obs_of(state), jnp.where(done, 0.0, rew), ~done & term, ~done & trun))
        t, done = jnp.where(done, 0, t + 1), ~done & (term | trun)
    return out


@pytest.mark.parametrize(("name", "backend"), CASES)
def test_sync_autoreset_matches_hand_written_loop(name, backend):
    with jax.enable_x64(True):
        env = make(name, backend, "sync")
        keys, acts = inputs(env)
        expected = reference(make(name, backend, "off"), keys, acts)
        step = jax.jit(jax.vmap(env.step))
        state = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.key(2), WORLDS))
        resets = 0
        for (key, act), (obs, rew, term, trun) in zip(
            zip(keys, acts, strict=True), expected, strict=True
        ):
            restarting = np.asarray(state.done)
            got, state = step(key, act, state)
            resets += int(restarting.sum())
            np.testing.assert_array_equal(got.nobs, obs)
            np.testing.assert_array_equal(got.rew, rew)
            np.testing.assert_array_equal(got.term, term)
            np.testing.assert_array_equal(got.trun, trun)
        assert resets > WORLDS


def test_sync_autoreset_runs_one_world_with_a_branch():
    env = make("gymnasium/Hopper-v5", physics.Mjx, "sync")
    keys, acts = inputs(env)
    expected = reference(make("gymnasium/Hopper-v5", physics.Mjx, "off"), keys, acts)
    step = jax.jit(env.step)
    state = jax.vmap(env.init)(jax.random.split(jax.random.key(2), WORLDS))
    state = jax.tree.map(lambda x: x[0], state)
    for (key, act), (obs, rew, term, trun) in zip(
        zip(keys, acts, strict=True), expected, strict=True
    ):
        got, state = step(key[0], act[0], state)
        np.testing.assert_allclose(got.nobs, obs[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(got.rew, rew[0], rtol=1e-5, atol=1e-6)
        assert bool(got.term) == bool(term[0]) and bool(got.trun) == bool(trun[0])


def test_reset_step_returns_first_observation_with_zero_reward():
    env = make("gymnasium/Hopper-v5", physics.Mjx, "sync")
    key = jax.random.key(3)
    state = dataclasses.replace(env.init(key), done=jnp.bool_(True), t=jnp.int32(5))
    out, state = jax.jit(env.step)(key, jnp.ones(3), state)
    np.testing.assert_array_equal(out.nobs, env.obs(env.init(key)))
    assert float(out.rew) == 0.0 and not bool(out.term) and not bool(out.trun)
    assert int(state.t) == 0 and not bool(state.done)


def test_cached_autoreset_restarts_from_the_first_state():
    env = make("gymnasium/Hopper-v5", physics.Mjx, "cached")
    key = jax.random.key(4)
    first = env.init(key)
    step = jax.jit(env.step)
    state = first
    for i in range(LIMIT):
        out, state = step(jax.random.key(i), jnp.zeros(3), state)
        if bool(out.term | out.trun):
            break
    assert bool(state.done)
    out, state = step(jax.random.key(99), jnp.ones(3), state)
    np.testing.assert_array_equal(out.nobs, env.obs(first))
    np.testing.assert_array_equal(state.data.qpos, first.data.qpos)
    assert float(out.rew) == 0.0


@pytest.mark.parametrize(("name", "backend"), CASES)
def test_nosync_autoreset_matches_sync(name, backend):
    keys, acts = inputs(make(name, backend, "sync"))
    rollouts = []
    for mode in ("sync", "nosync"):
        env = make(name, backend, mode)
        step = jax.jit(jax.vmap(env.step))
        state = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.key(2), WORLDS))
        rollout = []
        for key, act in zip(keys, acts, strict=True):
            out, state = step(key, act, state)
            rollout.append(
                (out.nobs, out.rew, out.term, out.trun, state.t, state.done, state.data.qpos)
            )
        rollouts.append(rollout)
    assert any(bool(done.any()) for *_, done, _ in rollouts[0])
    for ours, reference in zip(*rollouts, strict=True):
        for a, b in zip(ours, reference, strict=True):
            np.testing.assert_array_equal(a, b)


def test_off_never_truncates_or_resets():
    env = make("gymnasium/Hopper-v5", physics.Mjx, "off")
    key = jax.random.key(5)
    state = env.init(key)
    for _ in range(LIMIT + 2):
        out, state = env.step(key, jnp.zeros(3), state)
        assert not bool(out.trun)
    assert int(state.t) == 0


def test_a_cached_state_from_init_or_reset_can_be_donated():
    env = make("gymnasium/Hopper-v5", physics.Mjx, "cached")
    step = jax.jit(env.step, donate_argnums=2)
    state = env.init(jax.random.key(7))
    _, state = step(jax.random.key(8), jnp.zeros(3), state)
    _, state = env.reset(jax.random.key(9), state)
    _, state = step(jax.random.key(10), jnp.zeros(3), state)
    np.testing.assert_array_equal(
        state.first.qpos, env.reset(jax.random.key(9), state)[1].data.qpos
    )


def test_where_rejects_a_cached_state_mixed_with_an_uncached_one():
    cached = make("gymnasium/Hopper-v5", physics.Mjx, "cached")
    key = jax.random.key(6)
    state = cached.init(key)
    uncached = cached.State(data=state.data)
    with pytest.raises(ValueError, match="first"):
        cached.where(jnp.bool_(True), uncached, state)
    with pytest.raises(ValueError, match="first"):
        cached.where(jnp.bool_(False), state, uncached)


def test_integration_state_is_the_view_state_and_the_mjx_buffers():
    rest = {f.name for f in dataclasses.fields(physics.MjxIntegration)}
    assert set(physics.INTEGRATION) == set(physics.STATE) | rest


@pytest.mark.parametrize(("name", "backend"), CASES)
def test_cached_state_keeps_a_snapshot_without_scratch_buffers(name, backend):
    env = make(name, backend, "cached")
    state = jax.jit(env.init)(jax.random.key(3))
    assert isinstance(state.first, physics.Snapshot)
    np.testing.assert_array_equal(state.first.qpos, state.data.qpos)
    if backend is not physics.Mujoco:
        assert len(jax.tree.leaves(state.first)) < len(jax.tree.leaves(state.data.native)) / 2


@pytest.mark.parametrize(("name", "backend"), CASES)
def test_where_selects_cached_snapshots_per_world(name, backend):
    env = make(name, backend, "cached")
    init = jax.jit(jax.vmap(env.init))
    a = init(jax.random.split(jax.random.key(4), WORLDS))
    b = init(jax.random.split(jax.random.key(5), WORLDS))
    done = jnp.arange(WORLDS) % 2 == 0
    out = jax.jit(jax.vmap(env.where))(done, a, b)
    assert a.first is not None and b.first is not None and out.first is not None
    for chosen, x, y in zip(
        jax.tree.leaves(out.first), jax.tree.leaves(a.first), jax.tree.leaves(b.first), strict=True
    ):
        expected = jnp.where(done.reshape(-1, *[1] * (x.ndim - 1)), x, y)
        np.testing.assert_array_equal(chosen, expected)


def test_unknown_autoreset_or_restart_is_rejected():
    env = mjnax.env.make("gymnasium/Hopper-v5")
    with pytest.raises(ValueError, match="autoreset"):
        dataclasses.replace(env, autoreset=cast(Any, "fresh"))
    with pytest.raises(ValueError, match="restart"):
        dataclasses.replace(env, restart=cast(Any, "same_step"))


def test_cached_restart_resets_to_the_start_of_init_without_autoreset():
    env = mjnax.env.make("gymnasium/Hopper-v5", restart="cached")
    first = env.init(jax.random.key(1))
    step = jax.jit(env.step)
    state = first
    for i in range(5):
        _, state = step(jax.random.key(i), jnp.ones(3), state)
    obs, state = jax.jit(env.reset)(jax.random.key(7), state)
    np.testing.assert_array_equal(obs, env.obs(first))
    np.testing.assert_array_equal(state.data.qpos, first.data.qpos)
    np.testing.assert_array_equal(state.data.qvel, first.data.qvel)
    again, _ = jax.jit(env.reset)(jax.random.key(8), state)
    np.testing.assert_array_equal(again, obs)


def test_fresh_restart_draws_a_new_start_per_key():
    env = mjnax.env.make("gymnasium/Hopper-v5")
    state = env.init(jax.random.key(1))
    a, _ = env.reset(jax.random.key(7), state)
    b, _ = env.reset(jax.random.key(8), state)
    assert not np.array_equal(a, b)


def test_cached_restart_needs_a_state_from_init():
    env = mjnax.env.make("gymnasium/Hopper-v5", restart="cached")
    uncached = env.State(data=env.init(jax.random.key(1)).data)
    with pytest.raises(ValueError, match="cached"):
        env.reset(jax.random.key(2), uncached)


@dataclasses.dataclass(frozen=True)
class FullWhere:
    """MJX physics whose ``where`` selects every buffer of the detached data."""

    inner: Any

    @property
    def mj_model(self) -> Any:
        return self.inner.mj_model

    def init(self, qpos: jax.Array, qvel: jax.Array) -> Any:
        return self.inner.init(qpos, qvel)

    def step(self, data: Any, ctrl: jax.Array, nstep: int) -> Any:
        return self.inner.step(data, ctrl, nstep)

    def replace(self, data: Any, **fields: Any) -> Any:
        return self.inner.replace(data, **fields)

    def where(self, done: jax.Array, fresh: Any, data: Any) -> Any:
        return jax.tree.map(lambda x, y: jnp.where(done, x, y), self.detach(fresh), data)

    def snapshot(self, data: Any) -> Any:
        return self.detach(data)

    def detach(self, data: Any) -> Any:
        return self.inner.detach(data)

    def attach(self, data: Any) -> Any:
        return self.inner.attach(data)


@pytest.mark.parametrize("mode", ["sync", "nosync", "cached"])
@pytest.mark.parametrize(
    ("name", "backend"),
    [
        ("gymnasium/Hopper-v5", physics.Mjx),
        ("playground/FingerSpin", None),
        ("playground/HumanoidRun", None),
    ],
)
def test_where_without_scratch_buffers_steps_exactly(name, backend, mode):
    env = make(name, backend, mode)
    full = dataclasses.replace(env, physics=FullWhere(env.physics))
    keys, acts = inputs(env)
    init = jax.random.split(jax.random.key(2), WORLDS)
    outs = []
    for candidate in (env, full):
        step = jax.jit(jax.vmap(candidate.step))
        state = jax.jit(jax.vmap(candidate.init))(init)
        rollout = []
        for key, act in zip(keys, acts, strict=True):
            out, state = step(key, act, state)
            rollout.append((out.nobs, out.rew, state.data.qpos, state.data.qvel))
        outs.append(rollout)
    for ours, reference in zip(*outs, strict=True):
        for a, b in zip(ours, reference, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize(("name", "backend"), CASES)
def test_every_leaf_of_a_batch_of_states_has_the_world_axis(name, backend, mode):
    env = make(name, backend, mode)
    keys, acts = inputs(env)
    state = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.key(3), WORLDS))
    _, stepped = jax.jit(jax.vmap(env.step))(keys[0], acts[0], state)
    for leaf in jax.tree.leaves((state, stepped)):
        assert leaf.shape[:1] == (WORLDS,)


@pytest.mark.parametrize(("name", "backend"), CASES)
def test_a_plain_select_of_states_steps_as_where(name, backend):
    """Select worlds with ``jnp.where`` on every leaf of the batch, outside ``vmap``."""
    env = make(name, backend, "off")
    keys, acts = inputs(env)
    init = jax.jit(jax.vmap(env.init))
    a = init(jax.random.split(jax.random.key(4), WORLDS))
    b = init(jax.random.split(jax.random.key(5), WORLDS))
    done = jnp.arange(WORLDS) % 2 == 0
    plain = jax.tree.map(lambda x, y: jnp.where(done.reshape(-1, *[1] * (x.ndim - 1)), x, y), a, b)
    picked = jax.jit(jax.vmap(env.where))(done, a, b)
    step = jax.jit(jax.vmap(env.step))
    for key, act in zip(keys[:3], acts[:3], strict=True):
        out, plain = step(key, act, plain)
        expected, picked = step(key, act, picked)
        np.testing.assert_array_equal(out.nobs, expected.nobs)
        np.testing.assert_array_equal(out.rew, expected.rew)


@pytest.mark.parametrize(
    ("name", "backend"),
    [
        ("gymnasium/Hopper-v5", physics.Mjx),
        ("gymnasium/Hopper-v5", physics.Mujoco),
        ("playground/FingerSpin", None),
        ("playground/HumanoidRun", None),
    ],
)
def test_detached_state_steps_exactly_as_the_physics_data(name, backend):
    """Stepping from detached data equals stepping the full data it was detached from."""
    env = make(name, backend, "off")
    phys, task = env.physics, env.task
    keys, acts = inputs(env)
    init = jax.random.split(jax.random.key(2), WORLDS)

    @jax.jit
    def direct(acts: jax.Array) -> Any:
        def body(data: Any, act: jax.Array) -> tuple[Any, Any]:
            nxt = jax.vmap(lambda d, a: phys.step(d, task.ctrl(a), task.frame_skip))(data, act)
            rew = jax.vmap(task.reward)(data, act, nxt)
            return nxt, (jax.vmap(task.obs)(nxt), rew, nxt.qpos, nxt.qvel)

        return jax.lax.scan(body, jax.vmap(lambda k: task.reset(k, phys))(init), acts)[1]

    @jax.jit
    def ours(keys: jax.Array, acts: jax.Array) -> Any:
        def body(state: Any, xs: Any) -> tuple[Any, Any]:
            key, act = xs
            out, state = jax.vmap(env.step)(key, act, state)
            return state, (out.nobs, out.rew, state.data.qpos, state.data.qvel)

        return jax.lax.scan(body, jax.vmap(env.init)(init), (keys, acts))[1]

    for a, b in zip(ours(keys, acts), direct(acts), strict=True):
        np.testing.assert_array_equal(a, b)


RESETS: list[int] = []


@dataclasses.dataclass(frozen=True)
class CountedReset:
    """A task whose reset reports how many worlds it ran for."""

    inner: Any

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def reset(self, key: jax.Array, phys: Any) -> Any:
        jax.debug.callback(lambda v: RESETS.append(int(np.size(v))), jax.random.key_data(key)[0])
        return self.inner.reset(key, phys)


def counted(seeds: int, worlds: int, done: np.ndarray) -> int:
    """Worlds whose reset ran in one nested-vmap sync step with ``done`` worlds."""
    env = make("gymnasium/Hopper-v5", physics.Mjx, "sync")
    env = dataclasses.replace(env, task=CountedReset(env.task))
    keys = jax.random.split(jax.random.key(0), (seeds, worlds))
    state = jax.jit(jax.vmap(jax.vmap(env.init)))(keys)
    state = dataclasses.replace(state, done=jnp.asarray(done))
    acts = jnp.zeros((seeds, worlds, *cast(Box, env.spec.act).shape))
    step = jax.jit(jax.vmap(jax.vmap(env.step)))
    jax.block_until_ready(step(keys, acts, state))
    RESETS.clear()
    jax.block_until_ready(step(keys, acts, state))
    return sum(RESETS)


@pytest.mark.parametrize(
    ("done", "fewest", "most"),
    [("none", 0, 0), ("one", 1, 15), ("all", 16, 16)],
)
def test_nested_vmap_resets_only_done_worlds(done, fewest, most):
    mask = {
        "none": np.zeros((2, 8), bool),
        "one": np.zeros((2, 8), bool).reshape(-1).copy(),
        "all": np.ones((2, 8), bool),
    }[done]
    if done == "one":
        mask[5] = True
        mask = mask.reshape(2, 8)
    assert fewest <= counted(2, 8, mask) <= most


NESTED = [
    ("gymnasium/Hopper-v5", physics.Mjx),
    ("gymnasium/Hopper-v5", physics.Mujoco),
    ("playground/CheetahRun", physics.Mujoco),
]


@pytest.mark.parametrize(("name", "backend"), NESTED)
def test_nested_vmap_sync_steps_as_a_flat_vmap(name, backend):
    env = make(name, backend, "sync")
    keys, acts = inputs(env)
    init_keys = jax.random.split(jax.random.key(2), WORLDS)
    flat_step, nested_step = jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(jax.vmap(env.step)))
    flat = jax.jit(jax.vmap(env.init))(init_keys)
    nested = jax.tree.map(lambda x: x.reshape(2, WORLDS // 2, *x.shape[1:]), flat)
    split = lambda x: x.reshape(2, WORLDS // 2, *x.shape[1:])  # noqa: E731
    for key, act in zip(keys, acts, strict=True):
        a, flat = flat_step(key, act, flat)
        b, nested = nested_step(split(key), split(act), nested)
        for x, y in zip(jax.tree.leaves((a, flat)), jax.tree.leaves((b, nested)), strict=True):
            np.testing.assert_allclose(split(np.asarray(x)), y, rtol=1e-5, atol=1e-5)
        if backend is physics.Mujoco:
            for x, y in zip(jax.tree.leaves(flat.data), jax.tree.leaves(nested.data), strict=True):
                np.testing.assert_array_equal(split(np.asarray(x)), y)
