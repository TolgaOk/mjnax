"""Environments composed of a physics backend and a task."""

from __future__ import annotations

import dataclasses
from typing import Protocol

import chex
import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass
from mujoco import _structs as structs


class Physics[Data](Protocol):
    """Physics backend consumed by ``Env`` and tasks."""

    @property
    def mj_model(self) -> structs.MjModel: ...
    def init(self, qpos: chex.Array, qvel: chex.Array, /) -> Data: ...
    def step(self, data: Data, ctrl: chex.Array, nstep: int, /) -> Data: ...
    def replace(
        self,
        data: Data,
        /,
        *,
        time: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
    ) -> Data: ...
    def where(self, done: jax.Array, fresh: Data, data: Data, /) -> Data: ...


class Backend[Data](Protocol):
    """Constructor of a physics backend for a host model."""

    def __call__(
        self, mj_model: structs.MjModel, /, *, contact_forces: bool = False
    ) -> Physics[Data]: ...


class Task[Data, Obs, Act](Protocol):
    """MDP semantics consumed by ``Env``."""

    @property
    def frame_skip(self) -> int: ...
    def reset(self, key: jax.Array, physics: Physics[Data], /) -> Data: ...
    def ctrl(self, act: Act, /) -> jax.Array: ...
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
    """Advance a task on a physics backend without automatic resets or time limits.

    Type parameters:
        Data: Physics data threaded through steps.
        Obs: Observation pytree.
        Act: Action pytree.

    Required protocols::

        physics.init(qpos, qvel) -> data
        physics.step(data, control, nstep) -> data
        physics.replace(data, *, time, mocap_pos, mocap_quat) -> data
        physics.where(done, fresh, data) -> data
        task.frame_skip
        task.reset(key, physics) -> data
        task.ctrl(action) -> control
        task.obs(data) -> observation
        task.reward(data, action, next_data) -> reward
        task.term(data, action, next_data) -> termination

    Attributes:
        spec: Observation and action spaces, timestep, and episode limit.
        physics: Backend that advances the MuJoCo model.
        task: Observation, reward, termination, and reset semantics.

    Public dataclasses:
        State: Physics data of one world.
        Step: One transition.

    Public methods:
        init: Create the state of one world.
        reset: Begin an episode.
        step: Advance one control step.
        obs: Read the current observation.
        where: Select between a reset state and a running state.
    """

    spec: Spec
    physics: Physics[Data]
    task: Task[Data, Obs, Act]

    @dataclass
    class State[D]:
        """State of one world.

        Attributes:
            data: Physics data.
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
        data = self.physics.step(state.data, self.task.ctrl(act), self.task.frame_skip)
        step = self.Step(
            nobs=self.task.obs(data),
            rew=self.task.reward(state.data, act, data),
            term=jnp.asarray(self.task.term(state.data, act, data), dtype=jnp.bool_),
            trun=jnp.bool_(False),
        )
        return step, dataclasses.replace(state, data=data)

    def where(
        self, done: jax.Array, reset_state: Env.State[Data], state: Env.State[Data]
    ) -> Env.State[Data]:
        """Take ``reset_state`` if the scalar ``done`` is true, else ``state``.

        Use this instead of ``jax.tree.map`` to reset some worlds of a ``vmap``
        batch; backends may share buffers across worlds that must not be selected.
        """
        chex.assert_shape(done, ())
        return self.State(data=self.physics.where(done, reset_state.data, state.data))

    def obs(self, state: Env.State[Data]) -> Obs:
        """Read the current observation."""
        return self.task.obs(state.data)
