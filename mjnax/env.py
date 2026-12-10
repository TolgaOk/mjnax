"""Environments composed of MJX physics and a task."""

from __future__ import annotations

import dataclasses
from typing import Protocol

import chex
import jax
import jax.numpy as jnp
from chex import dataclass

from mjnax.physics import Physics


class Task[Data](Protocol):
    """MDP semantics consumed by ``Env``."""

    def reset(self, key: jax.Array, physics: Physics, /) -> Data: ...
    def advance(self, key: jax.Array, act: jax.Array, data: Data, physics: Physics, /) -> Data: ...
    def obs(self, data: Data, /) -> jax.Array: ...
    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array: ...
    def term(self, data: Data, /) -> jax.Array: ...


@dataclasses.dataclass(frozen=True)
class Spec:
    """Static description of an environment.

    Attributes:
        name: Qualified registry name.
        obs_shape: Observation shape.
        act_shape: Action shape.
        act_low: Lower action bound per action dimension.
        act_high: Upper action bound per action dimension.
        dt: Control timestep in seconds.
        max_eps_len: Episode limit applied by the caller, or ``None`` for an infinite horizon.
    """

    name: str
    obs_shape: tuple[int, ...]
    act_shape: tuple[int, ...]
    act_low: tuple[float, ...]
    act_high: tuple[float, ...]
    dt: float
    max_eps_len: int | None


@dataclasses.dataclass(frozen=True, eq=False)
class Env[Data]:
    """Advance a task on MJX physics without automatic resets or time limits.

    Type parameters:
        Data: Task data threaded through steps, such as ``mjx.Data``.

    Required protocols::

        task.reset(key, physics) -> data
        task.advance(key, action, data, physics) -> data
        task.obs(data) -> observation
        task.reward(data, action, next_data) -> reward
        task.term(data) -> termination

    Attributes:
        spec: Static shapes, bounds, timestep, and episode limit.
        physics: MJX model and control discretization.
        task: Observation, reward, termination, and reset semantics.

    Public dataclasses:
        State: Task data of one world.
        Step: One transition.

    Public methods:
        init: Create the state of one world.
        reset: Begin an episode.
        step: Advance one control step.
        obs: Read the current observation.
    """

    spec: Spec
    physics: Physics
    task: Task[Data]

    @dataclass
    class State[D]:
        """State of one world.

        Attributes:
            data: Task data.
        """

        data: D

    @dataclass
    class Step:
        """One transition.

        Attributes:
            nobs: Observation after the step.
            rew: Reward of the step.
            term: Whether the episode terminated.
            trun: Whether the environment truncated the episode; always ``False``.
        """

        nobs: jax.Array
        rew: jax.Array
        term: jax.Array
        trun: jax.Array

    def init(self, key: jax.Array) -> Env.State[Data]:
        """Create the state of one world at a reset."""
        return self.State(data=self.task.reset(key, self.physics))

    def reset(self, key: jax.Array, state: Env.State[Data]) -> tuple[jax.Array, Env.State[Data]]:
        """Begin an episode and return its first observation."""
        data = self.task.reset(key, self.physics)
        return self.task.obs(data), dataclasses.replace(state, data=data)

    def step(
        self, key: jax.Array, act: chex.Array, state: Env.State[Data]
    ) -> tuple[Env.Step, Env.State[Data]]:
        """Advance one control step under ``act: (*act_shape)``."""
        act = jnp.asarray(act)
        chex.assert_shape(act, self.spec.act_shape)
        data = self.task.advance(key, act, state.data, self.physics)
        step = self.Step(
            nobs=self.task.obs(data),
            rew=self.task.reward(state.data, act, data),
            term=jnp.asarray(self.task.term(data), dtype=jnp.bool_),
            trun=jnp.bool_(False),
        )
        return step, dataclasses.replace(state, data=data)

    def obs(self, state: Env.State[Data]) -> jax.Array:
        """Read the current observation."""
        return self.task.obs(state.data)
