"""Environments composed of a physics backend and a task."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, cast, runtime_checkable

import chex
import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass
from jax import custom_batching
from mujoco import _structs as structs


class Physics[Data, Snapshot = Any](Protocol):
    """Physics backend consumed by ``Env`` and tasks.

    A snapshot keeps what ``where`` needs to restart a world, as a pytree of arrays of
    that world only. Detached data drops the buffers that the worlds of a batch share,
    which the next step recomputes; ``attach`` restores them before a step.
    """

    @property
    def mj_model(self) -> structs.MjModel: ...
    def init(
        self,
        qpos: chex.Array,
        qvel: chex.Array,
        /,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data: ...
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
    def where(self, done: jax.Array, fresh: Data | Snapshot, data: Data, /) -> Data: ...
    def snapshot(self, data: Data, /) -> Snapshot: ...
    def detach(self, data: Data, /) -> Data: ...
    def attach(self, data: Data, /) -> Data: ...


@runtime_checkable
class StepOrInit[Data](Protocol):
    """Physics that steps a world or inits it at a start, running only the branch taken."""

    def step_or_init(
        self,
        data: Data,
        ctrl: chex.Array,
        nstep: int,
        done: jax.Array,
        qpos: chex.Array,
        qvel: chex.Array,
        /,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data: ...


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


@dataclasses.dataclass(frozen=True, eq=False)
class Discrete:
    """Space of integer scalars from ``0`` to ``n - 1``.

    Attributes:
        n: Number of values.
    """

    n: int

    def __post_init__(self) -> None:
        """Validate that the space has a value."""
        if self.n < 1:
            raise ValueError(f"Discrete needs at least one value, not n={self.n}")

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of a value: a scalar."""
        return ()


type Space = Box | Discrete | tuple[Space, ...] | list[Space] | dict[str, Space]


@dataclasses.dataclass(frozen=True, eq=False)
class Spec:
    """Static description of an environment.

    Attributes:
        name: Qualified registry name.
        obs: Observation space, a pytree of :class:`Box` and :class:`Discrete` leaves.
        act: Action space, a pytree of :class:`Box` and :class:`Discrete` leaves.
        dt: Control timestep in seconds.
        max_eps_len: Episode limit, or ``None`` for an infinite horizon; the environment
            truncates at it with autoreset, otherwise the caller applies it.
    """

    name: str
    obs: Space
    act: Space
    dt: float
    max_eps_len: int | None


def check_space(tree: chex.ArrayTree, space: Space) -> None:
    """Assert that ``tree`` has the structure and leaf shapes of ``space``.

    Leaves of :class:`Discrete` spaces must also be integers.
    """
    chex.assert_trees_all_equal_structs(tree, jax.tree.map(lambda box: 0, space))

    def check(box: Box | Discrete, leaf: chex.Array) -> None:
        chex.assert_shape(leaf, box.shape)
        if isinstance(box, Discrete):
            chex.assert_type(leaf, int)

    jax.tree.map(check, space, tree)


type AutoReset = Literal["off", "sync", "nosync"]
type Restart = Literal["fresh", "cached"]


@dataclasses.dataclass(frozen=True, eq=False)
class Env[Data, Obs, Act]:
    """Advance a task on a physics backend, optionally resetting finished episodes.

    ``restart`` sets what an episode restarts from, in ``reset`` and in autoresets:

    - ``"fresh"`` draws a new start from ``task.reset`` with the given key.
    - ``"cached"`` returns to the start that ``init`` drew for the world, ignoring the
      key; ``init`` draws a new one.

    With ``autoreset="off"``, episodes never end on their own: the caller resets worlds
    and applies ``spec.max_eps_len``. Otherwise the environment truncates at
    ``spec.max_eps_len`` and restarts on the step after an episode ends, as Gymnasium's
    next-step autoreset does: that step ignores its action, starts a new episode, and
    returns its first observation with zero reward and both flags false. A fresh restart
    under ``vmap`` runs:

    - with ``"sync"``, only for the worlds that need one, also under nested ``vmap``; on
      GPU, deciding that waits for the device on every step, which suits
      ``jax.lax.scan``.
    - with ``"nosync"``, on every step for every world, keeping it where needed, without
      waiting for the device, which suits Python loops. Results equal ``"sync"``.

    On a backend with ``step_or_init``, a fresh restart whose ``task.reset`` draws a start
    and inits it once runs inside the step instead: a restarting world is initialized
    rather than stepped, with equal results.

    Type parameters:
        Data: Physics data threaded through steps.
        Obs: Observation pytree.
        Act: Action pytree.

    Required protocols::

        physics.init(qpos, qvel) -> data
        physics.step(data, control, nstep) -> data
        physics.replace(data, *, time, mocap_pos, mocap_quat) -> data
        physics.where(done, fresh_data_or_snapshot, data) -> data
        physics.snapshot(data) -> snapshot
        physics.detach(data) -> data
        physics.attach(data) -> data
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
        autoreset: ``"off"``, ``"sync"``, or ``"nosync"``.
        restart: ``"fresh"`` or ``"cached"``.

    Public dataclasses:
        Step: Outcome of one control step.
        State: Physics data and episode bookkeeping of one world.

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
    autoreset: AutoReset = "off"
    restart: Restart = "fresh"

    def __post_init__(self) -> None:
        """Validate the autoreset and restart modes."""
        if self.autoreset not in ("off", "sync", "nosync"):
            raise ValueError(f"Unknown autoreset {self.autoreset!r}; use off, sync, or nosync")
        if self.restart not in ("fresh", "cached"):
            raise ValueError(f"Unknown restart {self.restart!r}; use fresh or cached")

    @dataclass
    class Step[O]:
        """Outcome of one control step.

        Attributes:
            nobs: Observation after the step.
            rew: Reward.
            term: Whether the episode terminated.
            trun: Whether the environment truncated the episode.
        """

        nobs: O
        rew: jax.Array
        term: jax.Array
        trun: jax.Array

    @dataclass
    class State[D, S = Any]:
        """State of one world.

        Attributes:
            data: Physics data without the buffers that the worlds of a batch share, so
                that every leaf belongs to this world.
            t: Steps taken in the current episode; counted only with autoreset.
            done: Whether the last step ended the episode; tracked only with autoreset.
            first: Snapshot the world restarts from with ``restart="cached"``, else
                ``None``.
        """

        data: D
        t: jax.Array = dataclasses.field(default_factory=lambda: jnp.int32(0))
        done: jax.Array = dataclasses.field(default_factory=lambda: jnp.bool_(False))
        first: S | None = None

    def init(self, key: jax.Array) -> Env.State[Data]:
        """Create the state of one world at a fresh start, kept with ``restart="cached"``."""
        data = self.task.reset(key, self.physics)
        return self.State(data=self.physics.detach(data), first=self._first(data))

    def reset(self, key: jax.Array, state: Env.State[Data]) -> tuple[Obs, Env.State[Data]]:
        """Begin an episode and return its first observation.

        Raises:
            ValueError: If ``restart="cached"`` and the state holds no cached start.
        """
        if self.restart == "fresh":
            data = self.physics.detach(self.task.reset(key, self.physics))
        elif state.first is None:
            raise ValueError("restart='cached' needs a state from init of this env")
        else:
            data = self.physics.where(jnp.bool_(True), state.first, state.data)
        state = self.State(data=data, first=state.first)
        return self.task.obs(data), state

    def step(
        self, key: jax.Array, act: Act, state: Env.State[Data]
    ) -> tuple[Env.Step[Obs], Env.State[Data]]:
        """Advance one control step under an action matching ``spec.act``.

        Step inside ``jax.lax.scan``, or ``jax.jit`` the step with the state donated
        (``donate_argnums=2``) when calling it from a Python loop.

        Returns:
            The outcome of the step and the next state.
        """
        act = jax.tree.map(jnp.asarray, act)
        check_space(act, self.spec.act)
        prev = self.physics.attach(state.data)
        ctrl = self.task.ctrl(act)
        fused = None
        if self.autoreset != "off" and self.restart == "fresh":
            fused = self._fused(key, prev, ctrl, state.done)
        if fused is None:
            data = self.physics.step(prev, ctrl, self.task.frame_skip)
        else:
            data = fused[0]
        rew = self.task.reward(prev, act, data)
        term = jnp.asarray(self.task.term(prev, act, data), dtype=jnp.bool_)
        data = self.physics.detach(data)
        if self.autoreset == "off":
            out = self.Step(nobs=self.task.obs(data), rew=rew, term=term, trun=jnp.bool_(False))
            return out, dataclasses.replace(state, data=data)
        t = state.t + 1
        limit = self.spec.max_eps_len
        trun = jnp.bool_(False) if limit is None else t >= limit
        if self.restart == "cached":
            if state.first is None:
                raise ValueError("restart='cached' needs a state from init of this env")
            data = self.physics.where(state.done, state.first, data)
        elif fused is not None:
            data = self.physics.where(state.done, fused[1], data)
        elif self.autoreset == "sync":
            data = self._reset_done(key, state.done, data)
        else:
            data = self.physics.where(state.done, self.task.reset(key, self.physics), data)
        restart = state.done
        next_state = dataclasses.replace(
            state,
            data=data,
            t=jnp.where(restart, 0, t),
            done=~restart & (term | trun),
        )
        out = self.Step(
            nobs=self.task.obs(data),
            rew=jnp.where(restart, jnp.zeros_like(rew), rew),
            term=~restart & term,
            trun=~restart & trun,
        )
        return out, next_state

    def where(
        self, done: jax.Array, reset_state: Env.State[Data], state: Env.State[Data]
    ) -> Env.State[Data]:
        """Take ``reset_state`` if the scalar ``done`` is true, else ``state``.

        Every leaf of a state belongs to its world, so ``jax.tree.map`` with ``jnp.where``
        selects the same; this selects only the buffers that a step reads.

        Raises:
            ValueError: If only one of the states holds a cached first state.
        """
        chex.assert_shape(done, ())
        if (reset_state.first is None) != (state.first is None):
            raise ValueError("where needs both states with a cached first state, or neither")
        first = None
        if state.first is not None and reset_state.first is not None:
            first = jax.tree.map(lambda a, b: jnp.where(done, a, b), reset_state.first, state.first)
        return self.State(
            data=self.physics.where(done, reset_state.data, state.data),
            t=jnp.where(done, reset_state.t, state.t),
            done=jnp.where(done, reset_state.done, state.done),
            first=first,
        )

    def obs(self, state: Env.State[Data]) -> Obs:
        """Read the current observation."""
        return self.task.obs(state.data)

    def _first(self, data: Data) -> Any:
        """Snapshot of ``data`` to restart from with ``restart="cached"``, else ``None``.

        A copy, so that donating the state never donates one buffer twice.
        """
        if self.restart != "cached":
            return None
        return jax.tree.map(jnp.copy, self.physics.snapshot(data))

    def _fused(
        self, key: jax.Array, prev: Data, ctrl: jax.Array, done: jax.Array
    ) -> tuple[Data, Data] | None:
        """The step of a world fused with its fresh restart, or ``None`` if it cannot fuse.

        Runs ``task.reset`` on physics whose ``init`` steps the world, or inits it at the
        drawn start if ``done``. Returns that data and the reset built on it, which equals
        ``task.reset`` where ``done``. Fuses only if the backend has ``step_or_init`` and
        the reset inits exactly once and never steps.
        """
        if not isinstance(self.physics, StepOrInit):
            return None
        proxy = _FusedPhysics(self.physics, prev, ctrl, self.task.frame_skip, done)
        try:
            fresh = self.task.reset(key, cast(Physics[Data], proxy))
        except _NotFused:
            return None
        if proxy.data is None:
            return None
        return proxy.data, fresh

    def _reset_done(self, key: jax.Array, done: jax.Array, data: Data) -> Data:
        """Replace ``data`` by a fresh reset if ``done``.

        Equal to ``physics.where(done, task.reset(key, physics), data)``. Under ``vmap``,
        at any depth, the reset runs only for the done worlds, by :func:`_lane_select`,
        and the backend's shared buffers stay unbatched.
        """
        physics, task = self.physics, self.task

        def merge(key: jax.Array, done: jax.Array, data: Data) -> Data:
            return physics.where(done, task.reset(key, physics), data)

        @custom_batching.custom_vmap
        def reset_done(key: jax.Array, done: jax.Array, data: Data) -> Data:
            return jax.lax.cond(done, lambda: merge(key, jnp.bool_(True), data), lambda: data)

        @reset_done.def_vmap
        def rule(
            axis_size: int, in_batched: list[Any], key: jax.Array, done: jax.Array, data: Data
        ) -> tuple[Data, Any]:
            key_batched, done_batched, data_batched = in_batched
            if not key_batched:
                key = jnp.broadcast_to(key, (axis_size, *key.shape))
            if not done_batched:
                done = jnp.broadcast_to(done, (axis_size,))
            leaves, treedef = jax.tree.flatten(data)
            flags = jax.tree.leaves(data_batched)
            mapped = [x for x, batched in zip(leaves, flags, strict=True) if batched]
            shared: list[bool] = []

            def merge_mapped(key: jax.Array, done: jax.Array, mapped: list[Any]) -> list[Any]:
                values = iter(mapped)
                world = [next(values) if b else x for x, b in zip(leaves, flags, strict=True)]
                out = jax.tree.leaves(merge(key, done, treedef.unflatten(world)))
                shared[:] = [not b and o is x for o, x, b in zip(out, world, flags, strict=True)]
                return [o for o, s in zip(out, shared, strict=True) if not s]

            jax.eval_shape(jax.vmap(merge_mapped, axis_size=axis_size), key, done, mapped)
            out_flags = [not s for s in shared]

            def reset_world(world: tuple[jax.Array, list[Any]]) -> list[Any]:
                return merge_mapped(world[0], jnp.bool_(True), world[1])

            def keep_world(world: tuple[jax.Array, list[Any]]) -> list[Any]:
                values = iter(world[1])
                full = [next(values) if b else x for x, b in zip(leaves, flags, strict=True)]
                return [x for x, s in zip(full, shared, strict=True) if not s]

            values = iter(_lane_select(done, reset_world, keep_world, (key, mapped)))
            out = [x if s else next(values) for x, s in zip(leaves, shared, strict=True)]
            return treedef.unflatten(out), treedef.unflatten(out_flags)

        return reset_done(key, done, data)


def _lane_select[T, U](
    mask: jax.Array, true_fn: Callable[[T], U], false_fn: Callable[[T], U], operand: T
) -> U:
    """Per lane: ``true_fn`` of its operand where ``mask`` is set, else ``false_fn``.

    ``mask`` and the leaves of ``operand`` hold the lanes on axis 0. ``false_fn`` runs
    on every lane, ``true_fn`` only on set lanes, gathered an eighth of the lanes at a
    time, or on all lanes at once when those chunks would cover them. Under ``vmap``, the
    mapped axis joins the lanes, so this holds at any depth. The functions must not
    close over batched values.
    """

    @custom_batching.custom_vmap
    def select(mask: jax.Array, operand: T) -> U:
        lanes = mask.shape[0]
        size = -(-lanes // 8)
        kept = jax.vmap(false_fn)(operand)

        def chunk(carry: tuple[U, jax.Array]) -> tuple[U, jax.Array]:
            out, left = carry
            index = jnp.nonzero(left, size=size, fill_value=lanes)[0]
            picked = jax.tree.map(lambda x: x[jnp.minimum(index, lanes - 1)], operand)
            new = jax.vmap(true_fn)(picked)
            out = jax.tree.map(lambda o, n: o.at[index].set(n, mode="drop"), out, new)
            return out, left.at[index].set(False, mode="drop")

        def chunks() -> U:
            return jax.lax.while_loop(lambda c: c[1].any(), chunk, (kept, mask))[0]

        def batch() -> U:
            new = jax.vmap(true_fn)(operand)
            return jax.tree.map(
                lambda n, o: jnp.where(mask.reshape(-1, *[1] * (n.ndim - 1)), n, o), new, kept
            )

        rounds = (mask.sum() + size - 1) // size
        return jax.lax.cond(rounds * size >= lanes, batch, chunks)

    @select.def_vmap
    def join(axis_size: int, in_batched: list[Any], mask: jax.Array, operand: T) -> Any:
        def lift(x: jax.Array, batched: bool) -> jax.Array:
            return x if batched else jnp.broadcast_to(x, (axis_size, *x.shape))

        mask_batched, operand_batched = in_batched
        mask = lift(mask, mask_batched)
        operand = jax.tree.map(lift, operand, operand_batched)
        lanes = mask.shape[1]
        flat = select(
            mask.reshape(axis_size * lanes),
            jax.tree.map(lambda x: x.reshape(axis_size * lanes, *x.shape[2:]), operand),
        )
        out = jax.tree.map(lambda x: x.reshape(axis_size, lanes, *x.shape[1:]), flat)
        return out, jax.tree.map(lambda _: True, out)

    return select(mask, operand)


class _NotFused(Exception):
    """Raised while tracing a reset that cannot run inside the step."""


class _FusedPhysics:
    """Physics for ``task.reset`` whose ``init`` steps a world or inits it if ``done``.

    Every other attribute is the backend's. ``init`` may run once; ``step`` and a second
    ``init`` raise ``_NotFused``.
    """

    def __init__(
        self, physics: Any, prev: Any, ctrl: jax.Array, nstep: int, done: jax.Array
    ) -> None:
        """Keep the step that ``init`` fuses with."""
        self.physics, self.prev, self.ctrl, self.nstep, self.done = (
            physics,
            prev,
            ctrl,
            nstep,
            done,
        )
        self.data: Any = None

    def __getattr__(self, name: str) -> Any:
        """The backend's attribute."""
        return getattr(self.physics, name)

    def init(
        self,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Any:
        """Step the world, or init it at its start if ``done``."""
        if self.data is not None:
            raise _NotFused
        self.data = self.physics.step_or_init(
            self.prev,
            self.ctrl,
            self.nstep,
            self.done,
            qpos,
            qvel,
            act=act,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
            model_fields=model_fields,
        )
        return self.data

    def step(self, *args: Any) -> Any:
        """Stepping inside a reset cannot fuse."""
        raise _NotFused
