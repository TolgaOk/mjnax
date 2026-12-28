"""Offline datasets of transitions, held as host arrays."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import random
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from chex import dataclass

if TYPE_CHECKING:
    from mjnax.env import Env


@dataclass
class Transitions[O]:
    """Transitions with a leading axis of size N.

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
    ``dataset.make()`` builds the environment the transitions were recorded on, and
    ``dataset.traj`` indexes its trajectories.

    Attributes:
        name: Qualified dataset name, such as ``"d4rl/hopper-medium-v2"``.
        env: Registered environment the transitions were recorded on.
        data: The transitions.
        env_kwargs: Settings of ``env`` used in the recording, such as the MuJoCo engine.
    """

    name: str
    env: str
    data: Transitions[O]
    env_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __len__(self) -> int:
        """Number of transitions."""
        return len(self.data.rew)

    @functools.cached_property
    def traj(self) -> np.ndarray:
        """Index ranges ``[start, end)`` of the trajectories, ``(E, 2)``, read-only.

        A trajectory ends after every terminated or truncated transition; transitions
        after the last such flag form a final trajectory.
        """
        done = np.asarray(self.data.term | self.data.trun)
        ends = np.flatnonzero(done) + 1
        if len(done) and not done[-1]:
            ends = np.append(ends, len(done))
        traj = np.stack([np.concatenate([[0], ends])[:-1], ends], axis=1)
        traj.flags.writeable = False
        return traj

    def make(self, **overrides: Any) -> Env[Any, Any, Any]:
        """Build the environment the transitions were recorded on.

        Args:
            **overrides: Settings that replace or extend ``env_kwargs``, such as
                ``engine=None`` where the recording engine is not shipped.

        Returns:
            ``mjnax.env.make(env, **(env_kwargs | overrides))``.
        """
        import mjnax.env

        return mjnax.env.make(self.env, **(self.env_kwargs | overrides))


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


#: HTTP statuses of a busy or briefly failing server, which a later attempt may not get.
TRANSIENT = frozenset({429, 500, 502, 503, 504})
#: Attempts at a download that fails with a transient status, and the wait in seconds before
#: the first retry, which doubles with each retry and is stretched by up to as much again.
ATTEMPTS, WAIT = 5, 1.0


def fetch(url: str, path: Path, sha256: str) -> Path:
    """Download ``url`` to ``path`` once and verify its SHA-256 digest.

    The file is written to a temporary name and moved into place after it verifies;
    a failed or interrupted download leaves no file behind. A transient HTTP status is
    retried up to ``ATTEMPTS`` times in all; the last failure is raised.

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
            with partial.open("wb") as out:
                _download(url, out)
            if _sha256(partial) != sha256:
                raise ValueError(f"Download of {url} does not match its SHA-256 digest {sha256}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    elif _sha256(path) != sha256:
        raise ValueError(f"{path} does not match its SHA-256 digest {sha256}; delete it to retry")
    return path


def _download(url: str, out: Any) -> None:
    """Write the body of ``url`` into the file ``out``, retrying transient HTTP statuses."""
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url) as response:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
            return
        except urllib.error.HTTPError as error:
            if error.code not in TRANSIENT or attempt == ATTEMPTS - 1:
                raise
        out.seek(0)
        out.truncate()
        time.sleep(WAIT * 2**attempt * (1 + random.random()))
