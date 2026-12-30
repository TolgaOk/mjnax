"""InvertedDoublePendulum: balance two poles on a cart, ported from
``gymnasium/envs/mujoco/inverted_double_pendulum_v5.py`` and ``inverted_double_pendulum_v4.py``."""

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
class InvertedDoublePendulum:
    """Balance a two-link pole on a cart; ``gymnasium/InvertedDoublePendulum-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        healthy_reward: Reward per step before termination.
        reset_noise_scale: Scale of the uniform position and normal velocity noise.
    """

    name: ClassVar[str] = "gymnasium/InvertedDoublePendulum-v5"
    xml: ClassVar[str] = "inverted_double_pendulum.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 5
    healthy_reward: float = 10.0
    reset_noise_scale: float = 0.1

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self), 1000)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb positions uniformly and velocities normally."""
        return _common.noisy_reset(key, phys, self.reset_noise_scale, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Cart position, link angle features, clipped velocities and constraint force."""
        return jnp.concatenate(
            [
                data.qpos[:1],
                jnp.sin(data.qpos[1:]),
                jnp.cos(data.qpos[1:]),
                jnp.clip(data.qvel, -10, 10),
                jnp.clip(data.qfrc_constraint, -10, 10)[:1],
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Alive bonus minus tip distance and link velocity penalties."""
        x, y = next_data.site_xpos[0, 0], next_data.site_xpos[0, 2]
        v1, v2 = next_data.qvel[1], next_data.qvel[2]
        dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
        alive_bonus = self.healthy_reward * (1 - self.term(data, act, next_data))
        return alive_bonus - dist_penalty - vel_penalty

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate once the tip falls to a height of one."""
        return next_data.site_xpos[0, 2] <= 1


@dataclasses.dataclass(frozen=True)
class InvertedDoublePendulumV4:
    """Balance a two-link pole on a cart; ``gymnasium/InvertedDoublePendulum-v4``.

    Unlike v5, the observation carries the constraint forces of all three joints, and
    the alive bonus is paid on every step, including the terminating one.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/InvertedDoublePendulum-v4"
    xml: ClassVar[str] = "inverted_double_pendulum.xml"
    frame_skip: ClassVar[int] = 5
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
        """Perturb positions uniformly and velocities normally by ``0.1``."""
        return _common.noisy_reset(key, phys, 0.1, normal_qvel=True)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Cart position, link angle features, clipped velocities and constraint forces."""
        return jnp.concatenate(
            [
                data.qpos[:1],
                jnp.sin(data.qpos[1:]),
                jnp.cos(data.qpos[1:]),
                jnp.clip(data.qvel, -10, 10),
                jnp.clip(data.qfrc_constraint, -10, 10),
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Alive bonus of ten minus tip distance and link velocity penalties."""
        x, y = next_data.site_xpos[0, 0], next_data.site_xpos[0, 2]
        v1, v2 = next_data.qvel[1], next_data.qvel[2]
        dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
        return 10 - dist_penalty - vel_penalty

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate once the tip falls to a height of one."""
        return next_data.site_xpos[0, 2] <= 1
