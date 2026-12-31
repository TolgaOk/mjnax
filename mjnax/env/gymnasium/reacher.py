"""Reacher: reach a target with a two-link arm, ported from
``gymnasium/envs/mujoco/reacher_v5.py`` and ``reacher_v4.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.gymnasium import _common
from mjnax.env.gymnasium._common import V4_ENGINE, Data, GymnasiumEnv, Solver


def _reset(key: jax.Array, phys: Physics[Data]) -> Data:
    """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
    key_pos, key_goal, key_vel = jrd.split(key, 3)
    nq, nv = phys.mj_model.nq, phys.mj_model.nv
    qpos = jrd.uniform(key_pos, (nq,), minval=-0.1, maxval=0.1) + jnp.asarray(phys.mj_model.qpos0)
    goal = _common.rejection_sample(
        key_goal,
        lambda k: jrd.uniform(k, (2,), minval=-0.2, maxval=0.2),
        lambda g: jnp.linalg.norm(g) < 0.2,
    )
    qvel = jrd.uniform(key_vel, (nv,), minval=-5e-3, maxval=5e-3)
    return phys.init(qpos.at[-2:].set(goal), qvel.at[-2:].set(0.0))


@dataclasses.dataclass(frozen=True)
class Reacher:
    """Reach a random target with a two-link arm; ``gymnasium/Reacher-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reward_dist_weight: Weight of the fingertip distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    name: ClassVar[str] = "gymnasium/Reacher-v5"
    xml: ClassVar[str] = "reacher.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 2
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 1.0

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self), 50)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
        return _reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def offset(self, data: Data) -> jax.Array:
        """Fingertip position relative to the target."""
        fingertip, target = self.mj_model.body("fingertip").id, self.mj_model.body("target").id
        return data.xpos[fingertip] - data.xpos[target]

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angle features, target position, joint velocities, and planar offset."""
        theta = data.qpos[:2]
        return jnp.concatenate(
            [jnp.cos(theta), jnp.sin(theta), data.qpos[2:], data.qvel[:2], self.offset(data)[:2]]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative fingertip distance minus the control cost, after the step."""
        reward_dist = -jnp.linalg.norm(self.offset(next_data)) * self.reward_dist_weight
        reward_ctrl = -_common.square_sum(act) * self.reward_control_weight
        return reward_dist + reward_ctrl

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class ReacherV4:
    """Reach a random target with a two-link arm; ``gymnasium/Reacher-v4``.

    Unlike v5, the reward is computed before the step, and the observation carries the
    vertical fingertip offset as well.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/Reacher-v4"
    xml: ClassVar[str] = "reacher.xml"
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
        return _common.build(self.name, self, _common.v4_physics(self), 50)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Perturb the arm, draw a target in a disc of radius 0.2, and hold it still."""
        return _reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def offset(self, data: Data) -> jax.Array:
        """Fingertip position relative to the target."""
        fingertip, target = self.mj_model.body("fingertip").id, self.mj_model.body("target").id
        return data.xpos[fingertip] - data.xpos[target]

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angle features, target position, joint velocities, and fingertip offset."""
        theta = data.qpos[:2]
        return jnp.concatenate(
            [jnp.cos(theta), jnp.sin(theta), data.qpos[2:], data.qvel[:2], self.offset(data)]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative fingertip distance minus the squared action, before the step."""
        return -jnp.linalg.norm(self.offset(data)) - _common.square_sum(act)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
