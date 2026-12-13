"""Tests of the D4RL locomotion recipes on a synthetic file and the registry."""

from __future__ import annotations

import hashlib

import h5py
import numpy as np
import pytest

import mjnax.data
import mjnax.env
from mjnax.data import d4rl


def _write(path, n=6, obs_dim=11, act_dim=3, nq=6, nv=6):
    """Write a D4RL-style file of ``n`` transitions."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["observations"] = rng.normal(size=(n, obs_dim)).astype(np.float32)
        f["next_observations"] = rng.normal(size=(n, obs_dim)).astype(np.float32)
        f["actions"] = rng.uniform(-1, 1, (n, act_dim)).astype(np.float32)
        f["rewards"] = rng.normal(size=n).astype(np.float32)
        f["terminals"] = np.arange(n) == 2
        f["timeouts"] = np.arange(n) == n - 1
        f["infos/qpos"] = rng.normal(size=(n, nq))
        f["infos/qvel"] = rng.normal(size=(n, nv))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_locomotion_reads_every_field(tmp_path):
    source = tmp_path / "hopper_medium-v2.hdf5"
    digest = _write(source)
    recipe = d4rl.Recipe(
        name="d4rl/hopper-medium-v2",
        env="gym/Hopper-v2",
        url=source.as_uri(),
        sha256=digest,
        env_kwargs={"engine": "2.1.0"},
    )
    dataset = recipe.load(tmp_path / "cache")
    assert (tmp_path / "cache" / "d4rl" / "hopper_medium-v2.hdf5").exists()
    assert len(dataset) == 6 and dataset.env == "gym/Hopper-v2"
    assert dataset.env_kwargs == {"engine": "2.1.0"}
    with h5py.File(source, "r") as f:
        np.testing.assert_array_equal(dataset.data.obs, f["observations"][:])
        np.testing.assert_array_equal(dataset.data.nobs, f["next_observations"][:])
        np.testing.assert_array_equal(dataset.data.act, f["actions"][:])
        np.testing.assert_array_equal(dataset.data.rew, f["rewards"][:])
        np.testing.assert_array_equal(dataset.qpos, f["infos/qpos"][:])
        np.testing.assert_array_equal(dataset.qvel, f["infos/qvel"][:])
    assert dataset.data.term.dtype == bool and dataset.data.term.tolist() == [0, 0, 1, 0, 0, 0]
    assert dataset.data.trun.tolist() == [0, 0, 0, 0, 0, 1]


def test_registry_lists_every_locomotion_dataset_with_a_registered_env():
    recipes = d4rl.RELEASE.recipes()
    assert [n for n in mjnax.data.names() if n.startswith("d4rl/")] == sorted(
        r.name for r in recipes
    )
    assert len(recipes) == 24
    envs = set(mjnax.env.names())
    for recipe in recipes:
        assert recipe.env in envs and recipe.env_kwargs == {"engine": "2.1.0"}
        assert recipe.url.startswith(d4rl.RELEASE.url) and len(recipe.sha256) == 64


@pytest.mark.parametrize(
    ("name", "returns", "expected"),
    [
        ("d4rl/hopper-medium-v2", -20.272305, 0.0),
        ("d4rl/hopper-expert-v2", 3234.3, 100.0),
        ("gym/HalfCheetah-v2", 12135.0, 100.0),
        ("d4rl/walker2d-random-v2", 1.629008, 0.0),
        ("d4rl/ant-medium-v2", (3879.7 - 325.6) / 2, 50.0),
    ],
)
def test_normalized_score_uses_d4rl_reference_returns(name, returns, expected):
    assert float(d4rl.normalized_score(name, returns)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "name", ["d4rl/pen-human-v1", "gymnasium/HalfCheetah-v5", "minari/hopper-expert-v0", "hopper"]
)
def test_normalized_score_rejects_other_datasets_and_environments(name):
    with pytest.raises(ValueError, match="neither a D4RL dataset"):
        d4rl.normalized_score(name, 1.0)


def test_every_d4rl_dataset_has_its_task_returns():
    for recipe in d4rl.RELEASE.recipes():
        task = d4rl.RELEASE.task(recipe.name)
        assert task.env == recipe.env and d4rl.RELEASE.task(recipe.env) is task
