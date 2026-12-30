"""Offline datasets of transitions, held as host arrays."""

from __future__ import annotations

import dataclasses
import functools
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
