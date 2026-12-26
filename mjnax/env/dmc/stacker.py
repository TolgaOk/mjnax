"""Stacker: stack boxes on a target with a planar arm, ported from ``dm_control.suite.stacker``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _arm, _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance

#: Distance below which a thing is close, in meters.
_CLOSE = 0.01


def _boxes(root: ElementTree.Element, n_boxes: int) -> None:
    """Remove the boxes past the first ``n_boxes`` of four."""
    world = root.find("worldbody")
    assert world is not None
    for b in range(n_boxes, 4):
        box = world.find(f"body[@name='box{b}']")
        assert box is not None
        world.remove(box)


class _Stack:
    """The task shared by the stackers, whose number of boxes ``n_boxes`` sets."""

    n_boxes: ClassVar[int]
    control_timestep: ClassVar[float | None] = 0.01
    backend: Backend[Data]
    time_limit: float
    fully_observable: bool

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with ``n_boxes`` boxes, the target a mocap body."""
        return _common.compile_xml(
            "stacker.xml", mocap=("target",), make=functools.partial(_boxes, n_boxes=self.n_boxes)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def _box_qpos(self, mj_model: structs.MjModel, kind: str) -> jax.Array:
        """Addresses of each box's x, y, and z joints, in that order, as dm_control lists them."""
        names = tuple(f"box{b}_{dim}" for b in range(self.n_boxes) for dim in "xyz")
        return _arm.addresses(mj_model, names, kind)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random arm angles and box poses at rest, redrawn until nothing touches, and the
        target at a random height of the stack and a random horizontal position."""
        mj_model = phys.mj_model
        kd, kh, kx = jrd.split(key, 3)

        def draw(k: jax.Array) -> jax.Array:
            ka, kb = jrd.split(k)
            qpos = _arm.angles(ka, mj_model, jnp.asarray(mj_model.qpos0))
            low = jnp.tile(jnp.asarray([0.1, 0.0, 0.0]), self.n_boxes)
            high = jnp.tile(jnp.asarray([0.3, 2 * jnp.pi, 0.7]), self.n_boxes)
            boxes = jrd.uniform(kb, (3 * self.n_boxes,), minval=low, maxval=high)
            return qpos.at[self._box_qpos(mj_model, "qpos")].set(boxes)

        data = _common.collision_free(phys, kd, draw)
        size = float(mj_model.geom_size[mj_model.geom("target").id, 0])
        height = 2 * jrd.randint(kh, (), 0, self.n_boxes) + 1
        x = jrd.uniform(kx, (), minval=-0.37, maxval=0.37)
        mocap_pos = jnp.asarray(mj_model.body("target").pos).at[2].set(size * height).at[0].set(x)
        return phys.replace(data, mocap_pos=mocap_pos[None])

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """The arm and touch sensors, then, when fully observable, the hand's, boxes', and
        target's poses and the boxes' velocities."""
        mj_model = self.mj_model
        arm = _arm.arm(mj_model, data, data.sensordata)
        if not self.fully_observable:
            return arm
        boxes = [_arm.pose(mj_model, data, f"box{b}") for b in range(self.n_boxes)]
        return jnp.concatenate(
            [
                arm,
                _arm.pose(mj_model, data, "hand"),
                *boxes,
                data.qvel[self._box_qpos(mj_model, "qvel")],
                data.mocap_pos[0, jnp.asarray([0, 2])],
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """A box close to the target while the hand is away from it."""
        mj_model = self.mj_model
        size = float(mj_model.geom_size[mj_model.geom("target").id, 0])
        distances = jnp.stack(
            [
                _arm.site_distance(mj_model, next_data, f"box{b}", "target")
                for b in range(self.n_boxes)
            ]
        )
        box_is_close = tolerance(distances.min(), margin=2 * size)
        hand = _arm.site_distance(mj_model, next_data, "grasp", "target")
        hand_is_far = tolerance(hand, bounds=(0.1, float("inf")), margin=_CLOSE)
        return box_is_close * hand_is_far

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class StackerStack2(_Stack):
    """Stack two boxes on a target with a planar arm; ``dmc/StackerStack2``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        fully_observable: Whether the observation holds the boxes and target.
    """

    name: ClassVar[str] = "dmc/StackerStack2"
    n_boxes: ClassVar[int] = 2
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    fully_observable: bool = True


@dataclasses.dataclass(frozen=True)
class StackerStack4(_Stack):
    """Stack four boxes on a target with a planar arm; ``dmc/StackerStack4``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        fully_observable: Whether the observation holds the boxes and target.
    """

    name: ClassVar[str] = "dmc/StackerStack4"
    n_boxes: ClassVar[int] = 4
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    fully_observable: bool = True
