"""Offline datasets of transitions, held as host arrays."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from chex import dataclass


@dataclass
class Transitions[O]:
    """Transitions with a leading axis of size N; field names follow ``Env.Step``.

    Attributes:
        obs: Observation before the step.
        act: Action of the step.
        nobs: Observation after the step.
        rew: Reward of the step, ``(N,)``.
        term: Whether the episode terminated, ``(N,)``.
        trun: Whether the episode was truncated, ``(N,)``.
    """

    obs: O
    act: np.ndarray
    nobs: O
    rew: np.ndarray
    term: np.ndarray
    trun: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class Dataset[O]:
    """A named dataset of transitions recorded on a registered environment.

    Arrays stay on the host; ``jax.device_put(dataset.data)`` moves them to a device.
    ``mjnax.env.make(dataset.env, **dataset.env_kwargs)`` builds the environment the
    transitions were recorded on.

    Attributes:
        name: Qualified dataset name, such as ``"d4rl/hopper-medium-v2"``.
        env: Registered environment the transitions were recorded on.
        data: The transitions.
        env_kwargs: Settings of ``env`` used in the recording, such as the MuJoCo engine.
        qpos: Generalized positions before each step, ``(N, nq)``, if recorded.
        qvel: Generalized velocities before each step, ``(N, nv)``, if recorded.
    """

    name: str
    env: str
    data: Transitions[O]
    env_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    qpos: np.ndarray | None = None
    qvel: np.ndarray | None = None

    def __len__(self) -> int:
        """Number of transitions."""
        return len(self.data.rew)


def cache_dir() -> Path:
    """Directory of downloaded files: ``$MJNAX_DATA_DIR``, else ``~/.cache/mjnax``."""
    return Path(os.environ.get("MJNAX_DATA_DIR", Path.home() / ".cache" / "mjnax"))


def _sha256(path: Path) -> str:
    """Hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, path: Path, sha256: str) -> Path:
    """Download ``url`` to ``path`` once and verify its SHA-256 digest.

    The file is written to a temporary name and moved into place after it verifies;
    a failed or interrupted download leaves no file behind.

    Args:
        url: Source URL.
        path: Destination file.
        sha256: Expected hex digest.

    Returns:
        ``path``.

    Raises:
        ValueError: If the downloaded or existing file does not match ``sha256``.
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with partial.open("wb") as out, urllib.request.urlopen(url) as response:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
            if _sha256(partial) != sha256:
                raise ValueError(f"Download of {url} does not match its SHA-256 digest {sha256}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    elif _sha256(path) != sha256:
        raise ValueError(f"{path} does not match its SHA-256 digest {sha256}; delete it to retry")
    return path
