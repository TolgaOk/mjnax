"""Tests of the Minari recipes on a synthetic file and the registry."""

from __future__ import annotations

import dataclasses
import hashlib

import h5py
import numpy as np

import mjnax.data
import mjnax.env
from mjnax.data import minari

LENGTHS = [3, 1, 4, 2, 2, 5, 1, 3, 2, 4, 1, 2]


def _write(path):
    """Write a Minari-style file whose episode ``i`` has observations ``1000 * i + t``."""
    with h5py.File(path, "w") as f:
        for i, n in reversed(list(enumerate(LENGTHS))):
            episode = f.create_group(f"episode_{i}")
            steps = np.arange(n + 1, dtype=np.float64)
            episode["observations"] = np.stack([1000 * i + steps, -steps], axis=1)
            episode["actions"] = np.full((n, 3), i, np.float32)
            episode["rewards"] = 1000.0 * i + np.arange(n)
            episode["terminations"] = np.arange(n) == n - 1 if i % 2 else np.zeros(n, bool)
            episode["truncations"] = np.arange(n) == n - 1 if not i % 2 else np.zeros(n, bool)
            episode.create_group("infos")
            episode.attrs["seed"] = 123 + i
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mujoco_concatenates_episodes_in_order(tmp_path):
    source = tmp_path / "main_data.hdf5"
    recipe = minari.Recipe(
        name="minari/hopper-expert-v0",
        env="gymnasium/Hopper-v5",
        url=source.as_uri(),
        sha256=_write(source),
        env_kwargs={"engine": "3.1.6"},
    )
    dataset = recipe.load(tmp_path / "cache")
    assert (tmp_path / "cache" / "minari" / "hopper-expert-v0.hdf5").exists()
    assert len(dataset) == sum(LENGTHS) and dataset.env == "gymnasium/Hopper-v5"
    assert dataset.env_kwargs == {"engine": "3.1.6"}
    data = dataset.data
    episode = np.repeat(np.arange(len(LENGTHS)), LENGTHS)
    step = np.concatenate([np.arange(n) for n in LENGTHS])
    np.testing.assert_array_equal(data.obs[:, 0], 1000 * episode + step)
    np.testing.assert_array_equal(data.nobs[:, 0], 1000 * episode + step + 1)
    np.testing.assert_array_equal(data.nobs[:, 1], -(step + 1))
    np.testing.assert_array_equal(data.act[:, 0], episode)
    np.testing.assert_array_equal(data.rew, 1000 * episode + step)
    assert data.obs.dtype == np.float64 and data.act.dtype == np.float32
    ends = np.cumsum(LENGTHS)
    np.testing.assert_array_equal(dataset.traj, np.stack([ends - LENGTHS, ends], axis=1))
    last = ends - 1
    np.testing.assert_array_equal(np.flatnonzero(data.term | data.trun), last)
    np.testing.assert_array_equal(np.flatnonzero(data.term), last[1::2])


def test_registry_lists_every_minari_dataset_with_a_registered_env():
    recipes = minari.RELEASE.recipes()
    assert [n for n in mjnax.data.names() if n.startswith("minari/")] == sorted(
        r.name for r in recipes
    )
    assert len(recipes) == 28
    for recipe in recipes:
        assert recipe.url.startswith(minari.RELEASE.url) and len(recipe.sha256) == 64
        fields = {f.name for f in dataclasses.fields(type(mjnax.env.recipe(recipe.env)))}
        assert set(recipe.env_kwargs) <= fields


def test_minari_engines_follow_the_recordings():
    engines = {r.name: r.env_kwargs["engine"] for r in minari.RELEASE.recipes()}
    assert engines.pop("minari/ant-expert-v0") == "3.2.3"
    assert set(engines.values()) == {"3.1.6"}
    standup = {
        r.name: r.env_kwargs for r in minari.RELEASE.recipes() if "humanoidstandup" in r.name
    }
    for kwargs in standup.values():
        assert kwargs["ctrl_cost_weight"] == 0 and kwargs["impact_cost_weight"] == 0
