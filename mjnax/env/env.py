"""Environments composed of MJX physics and a task."""

from __future__ import annotations

import dataclasses
from typing import Protocol

import chex
import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass

from mjnax.env.physics import Physics


class Task[Data, Obs, Act](Protocol):
    """MDP semantics consumed by ``Env``."""

    def reset(self, key: jax.Array, physics: Physics, /) -> Data: ...
    def advance(self, key: jax.Array, act: Act, data: Data, physics: Physics, /) -> Data: ...
    def obs(self, data: Data, /) -> Obs: ...
    def reward(self, data: Data, act: Act, next_data: Data, /) -> jax.Array: ...
    def term(self, data: Data, act: Act, next_data: Data, /) -> jax.Array: ...


@dataclasses.dataclass(frozen=True, eq=False)
class Box:
    """Bounded array space.

    Attributes:
        shape: Array shape.
        low: Lower bound, broadcastable to ``shape``.
        high: Upper bound, broadcastable to ``shape``.
    """

    shape: tuple[int, ...]
    low: chex.Numeric | np.ndarray = -np.inf
    high: chex.Numeric | np.ndarray = np.inf

    def __post_init__(self) -> None:
        """Validate that the bounds broadcast to the shape."""
        np.broadcast_to(self.low, self.shape)
        np.broadcast_to(self.high, self.shape)


type Space = Box | tuple[Space, ...] | list[Space] | dict[str, Space]


@dataclasses.dataclass(frozen=True, eq=False)
class Spec:
    """Static description of an environment.

    Attributes:
        name: Qualified registry name.
        obs: Observation space, a pytree of :class:`Box` leaves.
        act: Action space, a pytree of :class:`Box` leaves.
        dt: Control timestep in seconds.
        max_eps_len: Episode limit applied by the caller, or ``None`` for an infinite horizon.
    """

    name: str
    obs: Space
    act: Space
    dt: float
    max_eps_len: int | None


def check_space(tree: chex.ArrayTree, space: Space) -> None:
    """Assert that ``tree`` has the structure and leaf shapes of ``space``."""
    chex.assert_trees_all_equal_structs(tree, jax.tree.map(lambda box: 0, space))
    jax.tree.map(lambda box, leaf: chex.assert_shape(leaf, box.shape), space, tree)


@dataclasses.dataclass(frozen=True, eq=False)
class Env[Data, Obs, Act]:
    """Advance a task on MJX physics without automatic resets or time limits.

    Type parameters:
        Data: Task data threaded through steps, such as ``mjx.Data``.
        Obs: Observation pytree.
        Act: Action pytree.

    Required protocols::

        task.reset(key, physics) -> data
        task.advance(key, action, data, physics) -> data
        task.obs(data) -> observation
        task.reward(data, action, next_data) -> reward
        task.term(data, action, next_data) -> termination

    Attributes:
        spec: Observation and action spaces, timestep, and episode limit.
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
    task: Task[Data, Obs, Act]

    @dataclass
    class State[D]:
        """State of one world.

        Attributes:
            data: Task data.
        """

        data: D

    @dataclass
    class Step[O]:
        """One transition.

        Attributes:
            nobs: Observation after the step.
            rew: Reward of the step.
            term: Whether the episode terminated.
            trun: Whether the environment truncated the episode; always ``False``.
        """

        nobs: O
        rew: jax.Array
        term: jax.Array
        trun: jax.Array

    def init(self, key: jax.Array) -> Env.State[Data]:
        """Create the state of one world at a reset."""
        return self.State(data=self.task.reset(key, self.physics))

    def reset(self, key: jax.Array, state: Env.State[Data]) -> tuple[Obs, Env.State[Data]]:
        """Begin an episode and return its first observation."""
        data = self.task.reset(key, self.physics)
        return self.task.obs(data), dataclasses.replace(state, data=data)

    def step(
        self, key: jax.Array, act: Act, state: Env.State[Data]
    ) -> tuple[Env.Step[Obs], Env.State[Data]]:
        """Advance one control step under an action matching ``spec.act``."""
        act = jax.tree.map(jnp.asarray, act)
        check_space(act, self.spec.act)
        data = self.task.advance(key, act, state.data, self.physics)
        step = self.Step(
            nobs=self.task.obs(data),
            rew=self.task.reward(state.data, act, data),
            term=jnp.asarray(self.task.term(state.data, act, data), dtype=jnp.bool_),
            trun=jnp.bool_(False),
        )
        return step, dataclasses.replace(state, data=data)

    def obs(self, state: Env.State[Data]) -> Obs:
        """Read the current observation."""
        return self.task.obs(state.data)
