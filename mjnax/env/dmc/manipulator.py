"""Manipulator: bring or insert a ball or peg with a planar arm, ported from
``dm_control.suite.manipulator``."""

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
#: Probabilities that the object starts in the hand and in the target; else anywhere.
_P_IN_HAND = 0.1
_P_IN_TARGET = 0.1
#: Every prop of the model file; each task keeps its own.
_ALL_PROPS = ("ball", "target_ball", "cup", "peg", "target_peg", "slot")
#: Touch sensors, whose readings are observed.
_TOUCH_SENSORS = ("palm_touch", "finger_touch", "thumb_touch", "fingertip_touch", "thumbtip_touch")


def _props(root: ElementTree.Element, keep: tuple[str, ...]) -> None:
    """Remove the props other than ``keep``."""
    world = root.find("worldbody")
    assert world is not None
    for name in _ALL_PROPS:
        if name not in keep:
            prop = world.find(f"body[@name='{name}']")
            assert prop is not None
            world.remove(prop)


class _Bring:
    """The task shared by the manipulators: bring an object, the peg if ``use_peg`` else the
    ball, to its target, inside a receptacle if ``insert``."""

    use_peg: ClassVar[bool]
    insert: ClassVar[bool]
    control_timestep: ClassVar[float | None] = 0.01
    backend: Backend[Data]
    time_limit: float
    fully_observable: bool

    @property
    def _object(self) -> str:
        return "peg" if self.use_peg else "ball"

    @property
    def _target(self) -> str:
        return "target_peg" if self.use_peg else "target_ball"

    @property
    def _receptacle(self) -> str:
        return "slot" if self.use_peg else "cup"

    @property
    def _object_joints(self) -> tuple[str, ...]:
        """The object's joints, in dm_control's order: x, z, then the angle about y."""
        return tuple(f"{self._object}_{dim}" for dim in "xzy")

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with the task's props, the target and receptacle mocap bodies."""
        moved = (self._receptacle, self._target) if self.insert else (self._target,)
        keep = (self._object, *moved)
        make = functools.partial(_props, keep=keep)
        return _common.compile_xml("manipulator.xml", mocap=moved, make=make)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random arm angles, target pose, and object start, redrawn until nothing touches.

        The object starts in the hand, in the target, or anywhere, moving horizontally. As
        in dm_control, a velocity drawn in a rejected attempt stays for the next.
        """
        mj_model = phys.mj_model
        mocap = {
            name: int(mj_model.body_mocapid[mj_model.body(name).id])
            for name in ((self._receptacle, self._target) if self.insert else (self._target,))
        }
        objects = _arm.addresses(mj_model, self._object_joints, "qpos")
        object_x = int(mj_model.jnt_dofadr[mj_model.joint(self._object_joints[0]).id])
        grasp = mj_model.site("grasp").id
        spread = jnp.pi / 3 if self.insert else jnp.pi

        def attempt(k: jax.Array, start: _common.Start) -> _common.Start:
            ka, kx, kz, kt, kc, ko, kv = jrd.split(k, 7)
            qpos = _arm.angles(ka, mj_model, start.qpos)
            x = jrd.uniform(kx, (), minval=-0.4, maxval=0.4)
            z = jrd.uniform(kz, (), minval=0.1, maxval=0.4)
            angle = jrd.uniform(kt, (), minval=-spread, maxval=spread)
            pos, quat = start.mocap_pos, start.mocap_quat
            for i in mocap.values():
                pos = pos.at[i, 0].set(x).at[i, 2].set(z)
                quat = quat.at[i, 0].set(jnp.cos(angle / 2)).at[i, 2].set(jnp.sin(angle / 2))
            choice = jrd.uniform(kc, ())
            in_hand, anywhere = choice < _P_IN_HAND, choice >= _P_IN_HAND + _P_IN_TARGET
            held = _common.init(phys, start._replace(qpos=qpos))
            direction = held.site_xmat[grasp, :, 0]
            hand = jnp.stack(
                [
                    held.site_xpos[grasp, 0],
                    held.site_xpos[grasp, 2],
                    jnp.pi - jnp.arctan2(direction[2], direction[0]),
                ]
            )
            low, high = jnp.asarray([-0.5, 0.0, 0.0]), jnp.asarray([0.5, 0.7, 2 * jnp.pi])
            drawn = jrd.uniform(ko, (3,), minval=low, maxval=high)
            pose = jnp.where(in_hand, hand, jnp.where(anywhere, drawn, jnp.stack([x, z, angle])))
            speed = jrd.uniform(kv, (), minval=-5, maxval=5)
            qvel = start.qvel.at[object_x].set(jnp.where(anywhere, speed, start.qvel[object_x]))
            return start._replace(
                qpos=qpos.at[objects].set(pose), qvel=qvel, mocap_pos=pos, mocap_quat=quat
            )

        return _common.init(phys, _common.collision_free(phys, key, attempt))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """The arm and touch sensors, then, when fully observable, the hand's, object's, and
        target's poses and the object's velocities."""
        mj_model = self.mj_model
        touch = jnp.concatenate([_common.sensor(mj_model, data, n) for n in _TOUCH_SENSORS])
        arm = _arm.arm(mj_model, data, touch)
        if not self.fully_observable:
            return arm
        return jnp.concatenate(
            [
                arm,
                _arm.pose(mj_model, data, "hand"),
                _arm.pose(mj_model, data, self._object),
                data.qvel[_arm.addresses(mj_model, self._object_joints, "qvel")],
                _arm.pose(mj_model, data, self._target),
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """The ball near its target; or the peg near its target, or a third for grasping it."""
        mj_model = self.mj_model

        def close(site1: str, site2: str) -> jax.Array:
            distance = _arm.site_distance(mj_model, next_data, site1, site2)
            return tolerance(distance, (0, _CLOSE), _CLOSE * 2)

        if not self.use_peg:
            return close("ball", "target_ball")
        grasping = (close("peg_grasp", "grasp") + close("peg_pinch", "pinch")) / 2
        bringing = (close("peg", "target_peg") + close("target_peg_tip", "peg_tip")) / 2
        return jnp.maximum(bringing, grasping / 3)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class ManipulatorBringBall(_Bring):
    """Bring a ball to its target with a planar arm; ``dmc/ManipulatorBringBall``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        fully_observable: Whether the observation holds the object and target.
    """

    name: ClassVar[str] = "dmc/ManipulatorBringBall"
    use_peg: ClassVar[bool] = False
    insert: ClassVar[bool] = False
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    fully_observable: bool = True


@dataclasses.dataclass(frozen=True)
class ManipulatorBringPeg(_Bring):
    """Bring a peg to its target with a planar arm; ``dmc/ManipulatorBringPeg``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        fully_observable: Whether the observation holds the object and target.
    """

    name: ClassVar[str] = "dmc/ManipulatorBringPeg"
    use_peg: ClassVar[bool] = True
    insert: ClassVar[bool] = False
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    fully_observable: bool = True


@dataclasses.dataclass(frozen=True)
class ManipulatorInsertBall(_Bring):
    """Put a ball in a cup with a planar arm; ``dmc/ManipulatorInsertBall``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        fully_observable: Whether the observation holds the object and target.
    """

    name: ClassVar[str] = "dmc/ManipulatorInsertBall"
    use_peg: ClassVar[bool] = False
    insert: ClassVar[bool] = True
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    fully_observable: bool = True


@dataclasses.dataclass(frozen=True)
class ManipulatorInsertPeg(_Bring):
    """Put a peg in a slot with a planar arm; ``dmc/ManipulatorInsertPeg``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        fully_observable: Whether the observation holds the object and target.
    """

    name: ClassVar[str] = "dmc/ManipulatorInsertPeg"
    use_peg: ClassVar[bool] = True
    insert: ClassVar[bool] = True
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    fully_observable: bool = True
