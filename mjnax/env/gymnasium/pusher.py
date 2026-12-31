"""Pusher: push a cylinder to a goal, ported from
``gymnasium/envs/mujoco/pusher_v5.py`` and ``pusher_v4.py``."""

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
    """Draw a cylinder position more than 0.17 from the goal at the origin."""
    key_cyl, key_vel = jrd.split(key)
    nv = phys.mj_model.nv
    goal = jnp.zeros(2)
    cylinder = _common.rejection_sample(
        key_cyl,
        lambda k: jrd.uniform(
            k, (2,), minval=jnp.array([-0.3, -0.2]), maxval=jnp.array([0.0, 0.2])
        ),
        lambda c: jnp.linalg.norm(c - goal) > 0.17,
    )
    qpos = jnp.asarray(phys.mj_model.qpos0).at[-4:-2].set(cylinder).at[-2:].set(goal)
    qvel = jrd.uniform(key_vel, (nv,), minval=-5e-3, maxval=5e-3).at[-4:].set(0.0)
    return phys.init(qpos, qvel)


@dataclasses.dataclass(frozen=True)
class Pusher:
    """Push a cylinder to a goal with a seven-joint arm; ``gymnasium/Pusher-v5``.

    Attributes:
        backend: Physics backend constructor; ``None`` selects ``Mjx``, or ``Mujoco``
            with an engine.
        engine: Pinned MuJoCo release to step, such as ``"3.1.6"``; needs the ``engines``
            extra and the ``Mujoco`` backend.
        solver: Constraint solver.
        frame_skip: Physics steps per control step.
        reward_near_weight: Weight of the tip-to-cylinder distance penalty.
        reward_dist_weight: Weight of the cylinder-to-goal distance penalty.
        reward_control_weight: Weight of the squared action cost.
    """

    name: ClassVar[str] = "gymnasium/Pusher-v5"
    xml: ClassVar[str] = "pusher_v5.xml"
    backend: Backend[Data] | None = None
    engine: str | None = None
    solver: Solver = "newton"
    frame_skip: int = 5
    reward_near_weight: float = 0.5
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 0.1

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """The v5 model with ``solver`` set."""
        return _common.load(self.xml, self.solver)

    def build(self) -> GymnasiumEnv:
        """Compose the task with its backend."""
        return _common.build(self.name, self, _common.make_physics(self), 100)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw a cylinder position more than 0.17 from the goal at the origin."""
        return _reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def positions(self, data: Data) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Positions of the arm tip, the cylinder, and the goal."""
        body = self.mj_model.body
        return (
            data.xpos[body("tips_arm").id],
            data.xpos[body("object").id],
            data.xpos[body("goal").id],
        )

    def obs(self, data: Data, /) -> jax.Array:
        """Arm joint positions and velocities, and the tip, cylinder, and goal positions."""
        return jnp.concatenate([data.qpos[:7], data.qvel[:7], *self.positions(data)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative distances and control cost, after the step."""
        tip, obj, goal = self.positions(next_data)
        reward_near = -jnp.linalg.norm(obj - tip) * self.reward_near_weight
        reward_dist = -jnp.linalg.norm(obj - goal) * self.reward_dist_weight
        reward_ctrl = -_common.square_sum(act) * self.reward_control_weight
        return reward_dist + reward_ctrl + reward_near

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class PusherV4:
    """Push a cylinder to a goal with a seven-joint arm; ``gymnasium/Pusher-v4``.

    Unlike v5, the reward is computed before the step, and the model's object is a
    cylinder and a sphere of density ``1e-5``. Gymnasium runs it only before MuJoCo 3.

    Attributes:
        backend: Physics backend constructor; ``None`` or ``Mujoco``.
        engine: MuJoCo release to step; only ``"2.3.7"``.
        solver: Constraint solver.
    """

    name: ClassVar[str] = "gymnasium/Pusher-v4"
    xml: ClassVar[str] = "pusher.xml"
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
        return _common.build(self.name, self, _common.v4_physics(self), 100)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw a cylinder position more than 0.17 from the goal at the origin."""
        return _reset(key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def positions(self, data: Data) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Positions of the arm tip, the cylinder, and the goal."""
        body = self.mj_model.body
        return (
            data.xpos[body("tips_arm").id],
            data.xpos[body("object").id],
            data.xpos[body("goal").id],
        )

    def obs(self, data: Data, /) -> jax.Array:
        """Arm joint positions and velocities, and the tip, cylinder, and goal positions."""
        return jnp.concatenate([data.qpos[:7], data.qvel[:7], *self.positions(data)])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Negative distances and control cost, before the step."""
        tip, obj, goal = self.positions(data)
        reward_near = -jnp.linalg.norm(obj - tip)
        reward_dist = -jnp.linalg.norm(obj - goal)
        reward_ctrl = -_common.square_sum(act)
        return reward_dist + 0.1 * reward_ctrl + 0.5 * reward_near

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)
