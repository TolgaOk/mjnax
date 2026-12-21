"""Replay of the D4RL medium datasets on the gym v2 tasks, on the datasets' MuJoCo engine.

Downloads about 1 GB; run with ``pytest -m download``. Each check restores a recorded
state whose velocities are not clipped, takes two steps with the recorded actions, and
compares observations, the reward of the second step, and termination with the file.
Two steps are needed because Ant's reward reads body positions, which a step leaves
one physics step behind the generalized positions.
"""

from __future__ import annotations

import h5py
import jax
import jax.numpy as jnp
import mjnax_engines
import numpy as np
import pytest

import mjnax.data
import mjnax.env
from mjnax.env import physics

pytestmark = pytest.mark.download
COUNT = 500


@pytest.mark.parametrize("task", ["halfcheetah", "hopper", "walker2d", "ant"])
def test_medium_dataset_replays_on_mujoco(task):
    dataset = mjnax.data.load(f"d4rl/{task}-medium-v2")
    engine = dataset.env_kwargs.get("engine")
    if engine is not None and engine not in mjnax_engines.versions():
        pytest.skip(f"MuJoCo {engine} is not shipped for this platform")
    with h5py.File(mjnax.data.cache_dir() / "d4rl" / f"{task}_medium-v2.hdf5", "r") as f:
        qpos, qvel = f["infos/qpos"][:], f["infos/qvel"][:]
    data = dataset.data
    done = data.term | data.trun
    restorable = np.abs(qvel).max(1) < 10
    starts = np.flatnonzero(restorable[:-1] & ~done[:-1])
    starts = np.sort(np.random.default_rng(0).choice(starts, COUNT, replace=False))
    with jax.enable_x64(True):
        env = mjnax.env.make(dataset.env, backend=physics.Mujoco, **dataset.env_kwargs)

        def replay(qpos, qvel, act0, act1):
            """Observations, reward, and termination of two steps from a state."""
            start = env.physics.init(qpos, qvel)
            first = env.physics.step(start, env.task.ctrl(act0), env.task.frame_skip)
            second = env.physics.step(first, env.task.ctrl(act1), env.task.frame_skip)
            return (
                env.task.obs(first),
                env.task.obs(second),
                env.task.reward(first, act1, second),
                env.task.term(first, act1, second),
            )

        inputs = (
            qpos[starts],
            qvel[starts],
            data.act[starts],
            data.act[starts + 1],
        )
        obs1, obs2, rew, term = jax.jit(jax.vmap(replay))(*(jnp.asarray(x) for x in inputs))
    for ours, recorded in [(obs1, data.nobs[starts]), (obs2, data.nobs[starts + 1])]:
        scale = np.maximum(1.0, np.abs(recorded).max(1, keepdims=True))
        np.testing.assert_array_less(np.abs(np.asarray(ours) - recorded) / scale, 5e-5)
    recorded_rew = data.rew[starts + 1]
    np.testing.assert_allclose(rew, recorded_rew, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(term, data.term[starts + 1])
