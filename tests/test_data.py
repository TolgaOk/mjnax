"""Tests of the dataset container, downloads, and registry."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from typing import cast

import jax
import numpy as np
import pytest

import mjnax.data
from mjnax.data import Dataset, Transitions, fetch
from mjnax.env import gymnasium


def _transitions(n: int) -> Transitions:
    """Transitions of ``n`` steps with distinct entries."""
    obs = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    return Transitions(
        obs=obs,
        act=np.ones((n, 2), np.float32),
        nobs=obs + 1,
        rew=np.arange(n, dtype=np.float32),
        term=np.zeros(n, bool),
        trun=np.zeros(n, bool),
    )


def test_dataset_counts_transitions_and_moves_to_device():
    dataset = Dataset(name="test/set", env="mjnax/Pendulum-v0", data=_transitions(5))
    assert len(dataset) == 5 and dataset.env_kwargs == {}
    device = jax.device_put(dataset.data)
    assert isinstance(device.obs, jax.Array)
    np.testing.assert_array_equal(device.nobs, dataset.data.nobs)


def test_dataset_makes_its_recorded_environment():
    dataset = Dataset(
        name="test/set",
        env="gymnasium/Hopper-v5",
        data=_transitions(5),
        env_kwargs={"ctrl_cost_weight": 0.5, "frame_skip": 2},
    )
    task = cast(gymnasium.Hopper, dataset.make().task)
    assert (task.ctrl_cost_weight, task.frame_skip) == (0.5, 2)
    task = cast(gymnasium.Hopper, dataset.make(frame_skip=3).task)
    assert (task.ctrl_cost_weight, task.frame_skip) == (0.5, 3)
    assert dataset.env_kwargs == {"ctrl_cost_weight": 0.5, "frame_skip": 2}


def test_importing_data_leaves_environments_unloaded():
    code = "import sys, mjnax.data; assert 'mjnax.env' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_transitions_slice_as_a_pytree():
    first = jax.tree.map(lambda x: x[:2], _transitions(5))
    assert first.obs.shape == (2, 3) and first.rew.shape == (2,)


def test_fetch_downloads_once_and_verifies(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"mjnax")
    digest = hashlib.sha256(b"mjnax").hexdigest()
    path = fetch(source.as_uri(), tmp_path / "cache" / "file.bin", digest)
    assert path.read_bytes() == b"mjnax"
    source.unlink()
    assert fetch(source.as_uri(), path, digest) == path


def test_fetch_rejects_a_wrong_digest_without_leaving_files(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"mjnax")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(source.as_uri(), cache / "file.bin", "0" * 64)
    assert list(cache.iterdir()) == []


def test_fetch_rejects_a_corrupted_cached_file(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="delete it"):
        fetch("file:///nonexistent", path, hashlib.sha256(b"mjnax").hexdigest())


def test_cache_dir_follows_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MJNAX_DATA_DIR", str(tmp_path))
    assert mjnax.data.cache_dir() == tmp_path


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="Unknown dataset"):
        mjnax.data.load("missing/set-v0")
