"""InvertedPendulum: balance a pole on a cart, ported from
``gymnasium/envs/mujoco/inverted_pendulum_v5.py`` and ``inverted_pendulum_v4.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.gymnasium import _common
from mjnax.env.gymnasium._common import V4_ENGINE, Data, GymnasiumEnv, Solver


@dataclasses.dataclass(frozen=True)
class InvertedPendulum:
    """Balance a pole on a cart; ``gymnasium/InvertedPendulum-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset noise.
    """

    name: ClassVar[str] = "gymnasium/InvertedPendulum-v5"
    xml: ClassVar[str] = "inverted_pendulum.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 2
    reset_noise_scale: float = 1e-2

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One while the pole stays up."""
        return 1.0 - self.term(data, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a non-finite observation or a pole angle beyond 0.2."""
        obs = self.obs(next_data)
        return ~jnp.all(jnp.isfinite(obs)) | (jnp.abs(obs[1]) > 0.2)


@dataclasses.dataclass(frozen=True)
class InvertedPendulumV4:
    """Balance a pole on a cart; ``gymnasium/InvertedPendulum-v4``.

    Unlike v5, the reward is one on every step, including the terminating one.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/InvertedPendulum-v4"
    xml: ClassVar[str] = "inverted_pendulum.xml"
    frame_skip: ClassVar[int] = 2
    backend: Backend[Data] | None = None
    engine: str = V4_ENGINE
    solver: Solver = "newton"

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend on the MuJoCo 2.3.7 engine."""
        return _common.build(self.name, self, _common.v4_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions and velocities uniformly by ``1e-2``."""
        return _common.noisy_reset(key, phys, 1e-2, normal_qvel=False)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One on every step."""
        return jnp.asarray(1.0)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a non-finite observation or a pole angle beyond 0.2."""
        obs = self.obs(next_data)
        return ~jnp.all(jnp.isfinite(obs)) | (jnp.abs(obs[1]) > 0.2)
