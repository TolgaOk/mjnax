"""Replay of Minari episodes on their recorded environments and MuJoCo engines.

Downloads about 140 MB and needs the ``engines`` extra; run with ``pytest -m download``.
Each episode is reset from its seed as Gymnasium does, with numpy 1.26's rounding of
uniform samples, and stepped with the recorded actions. Observations and terminations
are compared bit for bit over whole episodes on Linux x86_64, the recording platform.
Elsewhere, rounding differences of about 1e-15 per step grow chaotically, so only the
first 50 steps are compared, to 1e-9. Rewards are compared to the precision of the
recorded control cost.
"""

from __future__ import annotations

import platform
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mjnax.data
import mjnax.env

pytestmark = pytest.mark.download
pytest.importorskip("mjnax_engines")
EXACT = sys.platform == "linux" and platform.machine() == "x86_64"
STEPS = 1000 if EXACT else 50


def _reset(env, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities of Gymnasium's uniform reset noise under a seed."""
    rng = np.random.default_rng(seed)
    scale = env.task.reset_noise_scale
    mj_model = env.physics.mj_model
    qpos = mj_model.qpos0 + (-scale + 2 * scale * rng.random(mj_model.nq))
    qvel = -scale + 2 * scale * rng.random(mj_model.nv)
    return qpos, qvel


@pytest.mark.parametrize("name", ["minari/invertedpendulum-expert-v0", "minari/hopper-expert-v0"])
def test_first_episodes_replay_on_their_engines(name):
    dataset = mjnax.data.load(name)
    data = dataset.data
    ends = np.flatnonzero(data.term | data.trun) + 1
    with jax.enable_x64(True):
        env = mjnax.env.make(dataset.env, **dataset.env_kwargs)
        phys, task = env.physics, env.task
        step = jax.jit(lambda state, act: phys.step(state, task.ctrl(act), task.frame_skip))
        outcome = jax.jit(
            lambda state, act, following: (
                task.obs(following),
                task.reward(state, act, following),
                task.term(state, act, following),
            )
        )
        for episode, start in enumerate([0, *ends[:2]]):
            stop = min(start + STEPS, ends[episode])
            state = phys.init(*map(jnp.asarray, _reset(env, 123 + episode)))
            np.testing.assert_allclose(task.obs(state), data.obs[start], rtol=0, atol=1e-15)
            for t in range(start, stop):
                act = jnp.asarray(data.act[t], jnp.float64)
                following = step(state, act)
                obs, reward, term = outcome(state, act, following)
                if EXACT:
                    np.testing.assert_array_equal(obs, data.nobs[t])
                else:
                    np.testing.assert_allclose(obs, data.nobs[t], rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(reward, data.rew[t], rtol=0, atol=1e-6)
                assert bool(term) == data.term[t]
                state = following
