"""Tests of the dataset container, downloads, and registry."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import subprocess
import sys
import urllib.error
from email.message import Message
from typing import cast

import jax
import numpy as np
import pytest

import mjnax.data
from mjnax import download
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


@pytest.mark.parametrize(
    ("term", "trun", "expected"),
    [
        ([0, 1, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0], [[0, 2], [2, 4], [4, 6]]),
        ([0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [[0, 3], [3, 6]]),
        ([0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [[0, 6]]),
        ([], [], np.zeros((0, 2), int)),
    ],
)
def test_traj_ranges_end_after_flags_and_at_the_last_transition(term, trun, expected):
    n = len(term)
    data = dataclasses.replace(
        _transitions(n), term=np.array(term, bool), trun=np.array(trun, bool)
    )
    traj = Dataset(name="test/set", env="mjnax/Pendulum-v0", data=data).traj
    np.testing.assert_array_equal(traj, np.array(expected).reshape(-1, 2))
    assert traj.shape[1] == 2 and not traj.flags.writeable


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


def test_fetch_leaves_no_files_when_the_download_fails(tmp_path):
    cache = tmp_path / "cache"
    with pytest.raises(OSError):
        fetch((tmp_path / "missing.bin").as_uri(), cache / "file.bin", "0" * 64)
    assert list(cache.iterdir()) == []


class _Server:
    """``urlopen`` of a server that answers ``codes`` in turn, then ``body``."""

    def __init__(self, codes: list[int], body: bytes = b"mjnax") -> None:
        self.codes, self.body, self.calls = list(codes), body, 0

    def __call__(self, url: str) -> io.BytesIO:
        self.calls += 1
        if self.codes:
            raise urllib.error.HTTPError(url, self.codes.pop(0), "busy", Message(), None)
        return io.BytesIO(self.body)


def test_fetch_retries_a_busy_server(tmp_path, monkeypatch):
    server = _Server([503, 429])
    monkeypatch.setattr(download.urllib.request, "urlopen", server)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    path = fetch(
        "https://host/file.bin", tmp_path / "file.bin", hashlib.sha256(b"mjnax").hexdigest()
    )
    assert path.read_bytes() == b"mjnax" and server.calls == 3


def test_fetch_fails_loudly_when_retries_run_out(tmp_path, monkeypatch):
    server = _Server([503] * 10)
    monkeypatch.setattr(download.urllib.request, "urlopen", server)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    with pytest.raises(urllib.error.HTTPError, match="busy"):
        fetch("https://host/file.bin", tmp_path / "cache" / "file.bin", "0" * 64)
    assert server.calls == download.ATTEMPTS and list((tmp_path / "cache").iterdir()) == []


def test_fetch_does_not_retry_a_missing_file(tmp_path, monkeypatch):
    server = _Server([404])
    monkeypatch.setattr(download.urllib.request, "urlopen", server)
    with pytest.raises(urllib.error.HTTPError):
        fetch("https://host/file.bin", tmp_path / "file.bin", "0" * 64)
    assert server.calls == 1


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
