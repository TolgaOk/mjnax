"""Dog: stand, walk, trot, run, or fetch a ball, ported from ``dm_control.suite.dog``.

The dog's meshes and textures, 20 MB, are not shipped: the first model that needs them
downloads dm_control's wheel of the release the ports follow from PyPI, in one request,
takes them out of it, checks each against its SHA-256 digest, and keeps them in
``mjnax.data.cache_dir()``.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _structs as structs

from mjnax.data.dataset import cache_dir, fetch
from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance

_DEFAULT_TIME_LIMIT = 15
_MIN_UPRIGHT_COSINE = math.cos(math.radians(30))
_STAND_HEIGHT_FRACTION = 0.9
_WALK_SPEED = 1
_TROT_SPEED = 3
_RUN_SPEED = 9
#: dm_control release whose dog meshes and textures the tasks use, its wheel on PyPI, the
#: wheel's SHA-256 digest, and where in the wheel the dog's files are.
_RELEASE = "1.0.53"
_WHEEL = (
    "https://files.pythonhosted.org/packages/41/f1/"
    "42bc74d10b629961d7d426c170f062fd5dfcdb620938cd8ce94d72842aa1/dm_control-1.0.53-py3-none-any.whl"
)
_WHEEL_SHA256 = "b92f55b40a86f0004c139436fdef5fd635f2e2a9e3a8608f59028516db6e6b3a"
_MEMBER = "dm_control/suite/dog_assets/{}"


@functools.cache
def files() -> dict[str, bytes]:
    """The dog's meshes and textures, keyed by file name, taken out of dm_control's wheel
    once and checked; the model reads them from its mesh and texture directory,
    ``dog_assets/``.

    Raises:
        ValueError: If the wheel or a file does not match its SHA-256 digest.
    """
    manifest = (_common.ASSETS / "dog_assets.sha256").read_text().split()
    digests = dict(zip(manifest[1::2], manifest[::2], strict=True))
    root = cache_dir() / "dmc" / f"dm_control-{_RELEASE}" / "dog_assets"
    if not all((root / name).exists() for name in digests):
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as directory:
            wheel = fetch(_WHEEL, Path(directory) / _WHEEL.rsplit("/", 1)[1], _WHEEL_SHA256)
            unpack(wheel, digests, root)
    return {name: _checked(root / name, digest) for name, digest in digests.items()}


def unpack(wheel: Path, digests: Mapping[str, str], root: Path) -> None:
    """Write the dog's files that ``digests`` names out of dm_control's ``wheel`` into
    ``root``, each checked against its digest and moved into place whole.

    Raises:
        ValueError: If a file does not match its digest.
    """
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as archive:
        for name, digest in digests.items():
            content = archive.read(_MEMBER.format(name))
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(
                    f"{name} in {wheel.name} does not match its SHA-256 digest {digest}"
                )
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as part:
                part.write(content)
            Path(part.name).replace(root / name)


def _checked(path: Path, digest: str) -> bytes:
    """The content of a cached file, if it matches its digest.

    Raises:
        ValueError: If it does not.
    """
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"{path} does not match its SHA-256 digest {digest}; delete it to retry")
    return content


def _make(root: ElementTree.Element, floor_size: float, remove_ball: bool) -> None:
    """Edit the model file as dm_control's ``make_model`` does."""
    parents = {child: parent for parent in root.iter() for child in parent}

    def remove(tag: str, name: str) -> None:
        element = root.find(f".//{tag}[@name='{name}']")
        assert element is not None, name
        parents[element].remove(element)

    floor = root.find(".//geom[@name='floor']")
    assert floor is not None
    floor.set("size", f"{floor_size} {floor_size} .1")
    if remove_ball:
        remove("body", "ball")
        remove("geom", "target")
        remove("camera", "ball")
        remove("camera", "head")
        for wall in ("px", "nx", "py", "ny"):
            remove("geom", f"wall_{wall}")


def _hinges(mj_model: structs.MjModel, kind: str) -> jax.Array:
    """Position or velocity addresses of the hinge joints, in order."""
    table = mj_model.jnt_qposadr if kind == "qpos" else mj_model.jnt_dofadr
    hinge = int(enums.mjtJoint.mjJNT_HINGE)
    joints = [j for j in range(mj_model.njnt) if int(mj_model.jnt_type[j]) == hinge]
    return jnp.asarray([int(table[j]) for j in joints])


def _sensors(mj_model: structs.MjModel, data: Data, *names: str) -> jax.Array:
    """Readings of named sensors, in order."""
    return jnp.concatenate([_common.sensor(mj_model, data, name) for name in names])


def _heights(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Heights of the torso and the pelvis."""
    return data.xpos[jnp.asarray([mj_model.body("torso").id, mj_model.body("pelvis").id]), 2]


def _z_projection(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The world's vertical axis in the frames of the skull, torso, and pelvis, ``(3, 3)``."""
    bodies = [mj_model.body(name).id for name in ("skull", "torso", "pelvis")]
    return data.xmat[jnp.asarray(bodies), 2]


def _forward_velocity(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The torso subtree's centre of mass velocity in the torso's frame."""
    return jnp.dot(
        _common.sensor(mj_model, data, "torso_linvel"), data.xmat[mj_model.body("torso").id]
    )


def _linear_velocity(
    mj_model: structs.MjModel, data: Data, body: int, position: jax.Array
) -> jax.Array:
    """Linear velocity, in world axes, of a point at ``position`` fixed to ``body``, as
    ``mj_objectVelocity`` gives it: the body's velocity, moved from the centre of mass of its
    tree to the point."""
    velocity = data.cvel[body]
    offset = position - data.subtree_com[int(mj_model.body_rootid[body])]
    return velocity[3:] - jnp.cross(offset, velocity[:3])


class _Dog:
    """The dog's task: stand tall and upright on its feet; subclasses add moving and
    fetching."""

    control_timestep: ClassVar[float | None] = 0.015
    floor_size: ClassVar[float]
    remove_ball: ClassVar[bool] = True
    backend: Backend[Data]
    time_limit: float

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with the task's floor, with or without the ball and walls."""
        make = functools.partial(_make, floor_size=self.floor_size, remove_ball=self.remove_ball)
        own = {f"dog_assets/{name}": data for name, data in files().items()}
        return _common.compile_xml("dog.xml", make=make, files=own)

    @functools.cached_property
    def _stand_height(self) -> np.ndarray:
        """Heights of the torso and pelvis above which standing counts fully: a fraction of
        theirs in the reference pose."""
        mj_data = structs.MjData(self.mj_model)
        functions.mj_kinematics(self.mj_model, mj_data)
        bodies = [self.mj_model.body(name).id for name in ("torso", "pelvis")]
        return np.array(mj_data.xpos[bodies, 2]) * _STAND_HEIGHT_FRACTION

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def _start(self, key: jax.Array, mj_model: structs.MjModel) -> _common.Start:
        """The reference pose turned to a random heading, moving at random horizontally and
        turning about the vertical, with activations uniform in the control ranges."""
        ka, kv, kc = jrd.split(key, 3)
        start = _common.rest(mj_model)
        azimuth = jrd.uniform(ka, (), minval=0, maxval=2 * jnp.pi)
        root = int(mj_model.jnt_qposadr[mj_model.joint("root").id])
        quat = jnp.stack([jnp.cos(azimuth / 2), 0 * azimuth, 0 * azimuth, jnp.sin(azimuth / 2)])
        qpos = start.qpos.at[root + 3 : root + 7].set(quat)
        qvel = start.qvel.at[jnp.asarray([0, 1, 5])].set(2 * jrd.normal(kv, (3,)))
        ranges = mj_model.actuator_ctrlrange
        act = jrd.uniform(kc, (mj_model.na,), minval=ranges[:, 0], maxval=ranges[:, 1])
        return start._replace(qpos=qpos, qvel=qvel, act=act)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """The start of :meth:`_start`."""
        return _common.init(phys, self._start(key, phys.mj_model))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Hinge angles and velocities, torso and pelvis heights, their uprightness, the
        torso's velocity, inertial, force, and touch sensors, and activations."""
        mj_model = self.mj_model
        return jnp.concatenate(
            [
                data.qpos[_hinges(mj_model, "qpos")],
                data.qvel[_hinges(mj_model, "qvel")],
                _heights(mj_model, data),
                _z_projection(mj_model, data).reshape(-1),
                _forward_velocity(mj_model, data),
                _sensors(mj_model, data, "accelerometer", "velocimeter", "gyro"),
                _sensors(mj_model, data, "foot_L", "foot_R", "hand_L", "hand_R"),
                _sensors(mj_model, data, "palm_L", "palm_R", "sole_L", "sole_R"),
                data.act,
            ]
        )

    def _factors(self, data: Data) -> list[jax.Array]:
        """Torso and pelvis tall, skull, torso, and pelvis upright, and the feet bearing
        the dog's weight."""
        mj_model = self.mj_model
        heights, stand = _heights(mj_model, data), self._stand_height
        torso = tolerance(heights[0], bounds=(stand[0], float("inf")), margin=stand[0])
        pelvis = tolerance(heights[1], bounds=(stand[1], float("inf")), margin=stand[1])
        upright = tolerance(
            _z_projection(mj_model, data)[:, 2],
            bounds=(_MIN_UPRIGHT_COSINE, float("inf")),
            sigmoid="linear",
            margin=_MIN_UPRIGHT_COSINE + 1,
            value_at_margin=0,
        )
        weight = -float(mj_model.opt.gravity[2]) * float(
            mj_model.body_subtreemass[mj_model.body("torso").id]
        )
        touch = tolerance(
            _sensors(mj_model, data, "palm_L", "palm_R", "sole_L", "sole_R").sum(),
            bounds=(weight, float("inf")),
            margin=weight,
            sigmoid="linear",
            value_at_margin=0.9,
        )
        return [torso[None], pelvis[None], upright, touch[None]]

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """The product of the reward factors."""
        return jnp.prod(jnp.concatenate(self._factors(next_data)))

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class DogStand(_Dog):
    """Stand the dog up; ``dmc/DogStand``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/DogStand"
    floor_size: ClassVar[float] = _WALK_SPEED * _DEFAULT_TIME_LIMIT
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT


class _Move(_Dog):
    """Stand and move forward between ``move_speed`` and twice it."""

    move_speed: ClassVar[float]

    def _factors(self, data: Data) -> list[jax.Array]:
        """Standing's factors and moving forward at the desired speed."""
        speed = _forward_velocity(self.mj_model, data)[0]
        forward = tolerance(
            speed,
            bounds=(self.move_speed, 2 * self.move_speed),
            margin=max(1.0, self.move_speed),
            value_at_margin=0,
            sigmoid="linear",
        )
        return [*super()._factors(data), ((4 * forward + 1) / 5)[None]]


@dataclasses.dataclass(frozen=True)
class DogWalk(_Move):
    """Walk the dog at 1 to 2; ``dmc/DogWalk``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/DogWalk"
    move_speed: ClassVar[float] = _WALK_SPEED
    floor_size: ClassVar[float] = _WALK_SPEED * _DEFAULT_TIME_LIMIT
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT


@dataclasses.dataclass(frozen=True)
class DogTrot(_Move):
    """Trot the dog at 3 to 6; ``dmc/DogTrot``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/DogTrot"
    move_speed: ClassVar[float] = _TROT_SPEED
    floor_size: ClassVar[float] = _TROT_SPEED * _DEFAULT_TIME_LIMIT
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT


@dataclasses.dataclass(frozen=True)
class DogRun(_Move):
    """Run the dog at 9 to 18; ``dmc/DogRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/DogRun"
    move_speed: ClassVar[float] = _RUN_SPEED
    floor_size: ClassVar[float] = _RUN_SPEED * _DEFAULT_TIME_LIMIT
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT


@dataclasses.dataclass(frozen=True)
class DogFetch(_Dog):
    """Fetch a thrown ball and bring it to a target; ``dmc/DogFetch``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/DogFetch"
    floor_size: ClassVar[float] = 10
    remove_ball: ClassVar[bool] = False
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Standing's start, then the ball at a random point on a circle, thrown toward the
        centre at an upward angle."""
        mj_model = phys.mj_model
        kd, ka, kh, ks, kn = jrd.split(key, 5)
        start = self._start(kd, mj_model)
        radius = 0.75 * float(mj_model.geom_size[mj_model.geom("floor").id, 0])
        azimuth = jrd.uniform(ka, (), minval=0, maxval=2 * jnp.pi)
        position = jnp.stack(
            [radius * jnp.sin(azimuth), radius * jnp.cos(azimuth), 0.05 + 0 * azimuth]
        )
        height = jrd.uniform(kh, (), minval=0, maxval=3)
        vertical = jnp.sqrt(2 * -float(mj_model.opt.gravity[2]) * height)
        speed = jrd.uniform(ks, (), minval=0, maxval=5)
        noise = 0.05 * jrd.normal(kn, (2,))
        direction = jnp.stack([-jnp.sin(azimuth) + noise[0], -jnp.cos(azimuth) + noise[1]])
        joint = mj_model.joint("ball_root").id
        ball, dof = int(mj_model.jnt_qposadr[joint]), int(mj_model.jnt_dofadr[joint])
        qpos = start.qpos.at[ball : ball + 3].set(position)
        qvel = start.qvel.at[dof : dof + 3].set(
            jnp.concatenate([speed * direction, vertical[None]])
        )
        return _common.init(phys, start._replace(qpos=qpos, qvel=qvel))

    def obs(self, data: Data, /) -> jax.Array:
        """Standing's observation, then the ball's position and velocity and the target's
        position, relative to the head, in the head's frame."""
        mj_model = self.mj_model
        head = mj_model.site("head").id
        frame, origin = data.site_xmat[head], data.site_xpos[head]
        ball = mj_model.geom("ball").id
        ball_pos = data.geom_xpos[ball]
        head_vel = _linear_velocity(mj_model, data, int(mj_model.site_bodyid[head]), origin)
        ball_vel = _linear_velocity(mj_model, data, int(mj_model.geom_bodyid[ball]), ball_pos)
        target = data.geom_xpos[mj_model.geom("target").id]
        return jnp.concatenate(
            [
                super().obs(data),
                jnp.dot(ball_pos - origin, frame),
                jnp.dot(ball_vel - head_vel, frame),
                jnp.dot(target - origin, frame),
            ]
        )

    def _factors(self, data: Data) -> list[jax.Array]:
        """Standing's factors, the ball near the mouth, and the ball near the target."""
        mj_model = self.mj_model
        ball = data.geom_xpos[mj_model.geom("ball").id]
        target = data.geom_xpos[mj_model.geom("target").id]
        upper = data.site_xpos[mj_model.site("upper_bite").id]
        lower = data.site_xpos[mj_model.site("lower_bite").id]
        to_mouth = 0.5 * (_common.norm(ball - upper) + _common.norm(ball - lower))
        to_target = _common.norm(ball - target)
        bite = float(mj_model.site_size[mj_model.site("upper_bite").id, 0])
        target_radius = float(mj_model.geom_size[mj_model.geom("target").id, 0])
        floor = float(mj_model.geom_size[mj_model.geom("floor").id, 0])
        reach = tolerance(to_mouth, bounds=(0, bite), sigmoid="reciprocal", margin=2)
        reach = (6 * reach + 1) / 7
        near = tolerance(to_target, bounds=(0, target_radius), sigmoid="reciprocal", margin=floor)
        reach = jnp.where(to_target < 2 * target_radius, 1.0, reach)
        return [*super()._factors(data), reach[None], ((near + 1) / 2)[None]]
