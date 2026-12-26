"""Quadruped: walk, run, escape a bowl, or fetch a ball, ported from
``dm_control.suite.quadruped``."""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import ClassVar
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _enums as enums
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance

_DEFAULT_TIME_LIMIT = 20
_RUN_SPEED = 5
_WALK_SPEED = 0.5
#: 0 is maximally bumpy, 1 completely smooth.
_TERRAIN_SMOOTHNESS = 0.15
#: Spatial scale of terrain bumps, in meters.
_TERRAIN_BUMP_SCALE = 2
_WALLS = ("wall_px", "wall_py", "wall_nx", "wall_ny")


def _make(
    root: ElementTree.Element,
    floor_size: float | None = None,
    terrain: bool = False,
    rangefinders: bool = False,
    walls_and_ball: bool = False,
) -> None:
    """Edit the model file as dm_control's ``make_model`` does."""
    parents = {child: parent for parent in root.iter() for child in parent}

    def remove(tag: str, name: str) -> None:
        element = root.find(f".//{tag}[@name='{name}']")
        assert element is not None, name
        parents[element].remove(element)

    if floor_size is not None:
        floor = root.find(".//geom[@name='floor']")
        assert floor is not None
        floor.set("size", f"{floor_size} {floor_size} .5")
    if not walls_and_ball:
        for wall in _WALLS:
            remove("geom", wall)
        remove("body", "ball")
        remove("site", "target")
    if not terrain:
        remove("geom", "terrain")
    if not rangefinders:
        for rangefinder in root.findall(".//rangefinder"):
            parents[rangefinder].remove(rangefinder)


def _sensors(mj_model: structs.MjModel, *kinds: enums.mjtSensor) -> jax.Array:
    """Addresses in ``sensordata`` of the readings of every sensor of the given kinds, in
    the order of the sensors."""
    wanted = {int(kind) for kind in kinds}
    ids = [s for s in range(mj_model.nsensor) if int(mj_model.sensor_type[s]) in wanted]
    adr = [
        range(mj_model.sensor_adr[s], mj_model.sensor_adr[s] + mj_model.sensor_dim[s]) for s in ids
    ]
    return jnp.asarray([a for r in adr for a in r], dtype=jnp.int32)


def _hinges(mj_model: structs.MjModel, kind: str) -> jax.Array:
    """Position or velocity addresses of the hinge joints, in order."""
    table = mj_model.jnt_qposadr if kind == "qpos" else mj_model.jnt_dofadr
    hinge = int(enums.mjtJoint.mjJNT_HINGE)
    joints = [j for j in range(mj_model.njnt) if int(mj_model.jnt_type[j]) == hinge]
    return jnp.asarray([int(table[j]) for j in joints])


def _torso(mj_model: structs.MjModel, data: Data) -> tuple[jax.Array, jax.Array]:
    """The torso's position and frame."""
    torso = mj_model.body("torso").id
    return data.xpos[torso], data.xmat[torso]


def _observation(mj_model: structs.MjModel, data: Data) -> list[jax.Array]:
    """The observations of every task: hinge angles and velocities and activations, the
    torso's velocity and uprightness, the inertial sensors, and the toes' forces and
    torques, squashed by ``arcsinh``."""
    sensor = enums.mjtSensor
    return [
        data.qpos[_hinges(mj_model, "qpos")],
        data.qvel[_hinges(mj_model, "qvel")],
        data.act,
        _common.sensor(mj_model, data, "velocimeter"),
        data.xmat[mj_model.body("torso").id, 2, 2][None],
        data.sensordata[_sensors(mj_model, sensor.mjSENS_GYRO, sensor.mjSENS_ACCELEROMETER)],
        jnp.arcsinh(data.sensordata[_sensors(mj_model, sensor.mjSENS_FORCE, sensor.mjSENS_TORQUE)]),
    ]


def _upright(mj_model: structs.MjModel, data: Data, deviation_angle: float = 0) -> jax.Array:
    """One while the torso's z axis is within ``deviation_angle`` degrees of vertical,
    falling linearly to zero upside down."""
    deviation = math.cos(math.radians(deviation_angle))
    upright = data.xmat[mj_model.body("torso").id, 2, 2]
    return tolerance(
        upright,
        bounds=(deviation, float("inf")),
        sigmoid="linear",
        margin=1 + deviation,
        value_at_margin=0,
    )


def _settled(
    phys: Physics[Data], start: _common.Start, quat: jax.Array, x: jax.Array, y: jax.Array
) -> _common.Start:
    """``start`` with the torso at ``x``, ``y``, oriented ``quat``, at the first height of
    0, 0.01, 0.02, ... at which nothing touches, as dm_control's
    ``_find_non_contacting_height`` searches."""
    root = int(phys.mj_model.jnt_qposadr[phys.mj_model.joint("root").id])

    def at(z: jax.Array) -> _common.Start:
        pose = jnp.concatenate([jnp.stack([x, y, z]), quat])
        return start._replace(qpos=start.qpos.at[root : root + 7].set(pose))

    def touching(z: jax.Array) -> jax.Array:
        return _common.init(phys, at(z)).ncon > 0

    def higher(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        z = carry[0] + 0.01
        return z, touching(z)

    zero = jnp.zeros((), start.qpos.dtype)
    z, _ = jax.lax.while_loop(lambda c: c[1], higher, (zero, touching(zero)))
    return at(z)


def _unit(key: jax.Array, n: int) -> jax.Array:
    """A unit vector, uniform on the sphere: normalized normal draws."""
    v = jrd.normal(key, (n,))
    return v / _common.norm(v)


class _Quadruped:
    """What the quadruped tasks share: the model and its observations."""

    control_timestep: ClassVar[float | None] = 0.02
    backend: Backend[Data]
    time_limit: float

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


class _Move(_Quadruped):
    """Move forward at ``desired_speed``, upright."""

    desired_speed: ClassVar[float]

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, its floor as large as an episode at full speed."""
        floor = _DEFAULT_TIME_LIMIT * self.desired_speed
        return _common.compile_xml("quadruped.xml", make=functools.partial(_make, floor_size=floor))

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """A random orientation at the lowest height at which nothing touches, at rest."""
        zero = jnp.zeros((), jnp.result_type(float))
        start = _settled(phys, _common.rest(phys.mj_model), _unit(key, 4), zero, zero)
        return _common.init(phys, start)

    def obs(self, data: Data, /) -> jax.Array:
        """The common observations."""
        return jnp.concatenate(_observation(self.mj_model, data))

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Upright, times moving forward at the desired speed or faster."""
        speed = _common.sensor(self.mj_model, next_data, "velocimeter")[0]
        move = tolerance(
            speed,
            bounds=(self.desired_speed, float("inf")),
            margin=self.desired_speed,
            value_at_margin=0.5,
            sigmoid="linear",
        )
        return _upright(self.mj_model, next_data) * move


@dataclasses.dataclass(frozen=True)
class QuadrupedWalk(_Move):
    """Walk forward at 0.5 or faster; ``dmc/QuadrupedWalk``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/QuadrupedWalk"
    desired_speed: ClassVar[float] = _WALK_SPEED
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT


@dataclasses.dataclass(frozen=True)
class QuadrupedRun(_Move):
    """Run forward at 5 or faster; ``dmc/QuadrupedRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/QuadrupedRun"
    desired_speed: ClassVar[float] = _RUN_SPEED
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT


def _prefilter(c: jax.Array) -> jax.Array:
    """Cubic B-spline coefficients of samples along axis 0, with mirror boundaries, as
    ``scipy.ndimage.spline_filter1d`` computes them."""
    z = math.sqrt(3.0) - 2.0
    n = c.shape[0]
    c = c * ((1.0 - z) * (1.0 - 1.0 / z))
    powers = z ** np.arange(n)
    zn1 = z ** (n - 1)
    first = c[0] + zn1 * c[n - 1]
    first = first + jnp.tensordot(powers[1 : n - 1], c[1 : n - 1] + zn1 * c[n - 2 : 0 : -1], 1)
    first = first / (1.0 - zn1 * zn1)

    def causal(prev: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = x + z * prev
        return out, out

    _, rest = jax.lax.scan(causal, first, c[1:])
    c = jnp.concatenate([first[None], rest])
    last = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0)

    def anticausal(nxt: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = z * (nxt - x)
        return out, out

    _, front = jax.lax.scan(anticausal, last, c[: n - 1], reverse=True)
    return jnp.concatenate([front, last[None]])


def _interpolate(c: jax.Array, out: int) -> jax.Array:
    """Values along axis 0 of the cubic spline with coefficients ``c`` at ``out`` points
    spread evenly from the first sample to the last, indices mirrored at the ends."""
    n = c.shape[0]
    x = np.arange(out) * ((n - 1) / (out - 1))
    base = np.floor(x).astype(int)
    t = x - base
    weights = np.stack(
        [
            (1 - t) ** 3 / 6,
            (3 * t**3 - 6 * t**2 + 4) / 6,
            (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
            t**3 / 6,
        ]
    )
    index = base[None] + np.arange(-1, 3)[:, None]
    index = np.where(index < 0, -index, index)
    index = np.where(index > n - 1, 2 * (n - 1) - index, index)
    return jnp.einsum("kj,kj...->j...", weights, c[index])


def zoom(samples: jax.Array, size: int) -> jax.Array:
    """``samples (n, n)`` resampled to ``(size, size)`` by a cubic spline, as
    ``scipy.ndimage.zoom(samples, size / n)`` does with its defaults."""
    rows = _interpolate(_prefilter(samples), size)
    return _interpolate(_prefilter(rows.T), size).T


@dataclasses.dataclass(frozen=True)
class QuadrupedEscape(_Quadruped):
    """Escape a bowl of random bumpy terrain; ``dmc/QuadrupedEscape``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/QuadrupedEscape"
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with the terrain and the rangefinders."""
        make = functools.partial(_make, floor_size=40, terrain=True, rangefinders=True)
        return _common.compile_xml("quadruped.xml", make=make)

    @functools.cached_property
    def _bowl(self) -> np.ndarray:
        """The terrain's sinusoidal bowl, before the bumps."""
        res = int(self.mj_model.hfield_nrow[0])
        assert res == int(self.mj_model.hfield_ncol[0])
        row, col = np.ogrid[-1 : 1 : res * 1j, -1 : 1 : res * 1j]
        radius = np.clip(np.sqrt(col**2 + row**2), 0.04, 1)
        return 0.5 - np.cos(2 * np.pi * radius) / 2

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """A new terrain, the bowl times smooth random bumps; then a random orientation at
        the lowest height at which nothing touches, at rest."""
        mj_model = phys.mj_model
        kt, kq = jrd.split(key)
        res = self._bowl.shape[0]
        bump_res = int(2 * float(mj_model.hfield_size[0, 0]) / _TERRAIN_BUMP_SCALE)
        bumps = jrd.uniform(kt, (bump_res, bump_res), minval=_TERRAIN_SMOOTHNESS, maxval=1)
        terrain = (self._bowl * zoom(bumps, res)).reshape(-1)
        heights = jnp.asarray(mj_model.hfield_data).at[: res * res].set(terrain)
        rest = _common.rest(mj_model)._replace(model_fields={"hfield_data": heights})
        zero = jnp.zeros((), jnp.result_type(float))
        return _common.init(phys, _settled(phys, rest, _unit(kq, 4), zero, zero))

    def obs(self, data: Data, /) -> jax.Array:
        """The common observations, the origin in the torso's frame, and the rangefinders,
        squashed by ``tanh``, one where they see nothing."""
        mj_model = self.mj_model
        position, frame = _torso(mj_model, data)
        readings = data.sensordata[_sensors(mj_model, enums.mjtSensor.mjSENS_RANGEFINDER)]
        rangefinder = jnp.where(readings == -1.0, 1.0, jnp.tanh(readings))
        return jnp.concatenate(
            [*_observation(mj_model, data), -jnp.dot(position, frame), rangefinder]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Upright within 20 degrees, times the distance from the origin, linear up to the
        terrain's edge."""
        mj_model = self.mj_model
        size = float(mj_model.hfield_size[0, 0])
        distance = _common.norm(next_data.site_xpos[mj_model.site("workspace").id])
        escape = tolerance(
            distance, bounds=(size, float("inf")), margin=size, value_at_margin=0, sigmoid="linear"
        )
        return _upright(mj_model, next_data, deviation_angle=20) * escape


@dataclasses.dataclass(frozen=True)
class QuadrupedFetch(_Quadruped):
    """Bring a ball to the center of a walled arena; ``dmc/QuadrupedFetch``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/QuadrupedFetch"
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = _DEFAULT_TIME_LIMIT

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with the walls and the ball."""
        return _common.compile_xml(
            "quadruped.xml", make=functools.partial(_make, walls_and_ball=True)
        )

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """A random heading and position at the lowest height at which nothing touches,
        then the ball at a random position 2 high, thrown horizontally."""
        mj_model = phys.mj_model
        ka, kp, kb, kv = jrd.split(key, 4)
        azimuth = jrd.uniform(ka, (), minval=0, maxval=2 * jnp.pi)
        quat = jnp.stack([jnp.cos(azimuth / 2), 0 * azimuth, 0 * azimuth, jnp.sin(azimuth / 2)])
        radius = 0.9 * float(mj_model.geom_size[mj_model.geom("floor").id, 0])
        x, y = jrd.uniform(kp, (2,), minval=-radius, maxval=radius)
        start = _settled(phys, _common.rest(mj_model), quat, x, y)
        joint = mj_model.joint("ball_root").id
        ball, ball_dof = int(mj_model.jnt_qposadr[joint]), int(mj_model.jnt_dofadr[joint])
        qpos = start.qpos.at[ball : ball + 2].set(
            jrd.uniform(kb, (2,), minval=-radius, maxval=radius)
        )
        qpos = qpos.at[ball + 2].set(2.0)
        qvel = start.qvel.at[ball_dof : ball_dof + 2].set(5 * jrd.normal(kv, (2,)))
        return _common.init(phys, start._replace(qpos=qpos, qvel=qvel))

    def obs(self, data: Data, /) -> jax.Array:
        """The common observations, then the ball's position and linear and angular
        velocities relative to the torso, and the target's position, in the torso's frame."""
        mj_model = self.mj_model
        position, frame = _torso(mj_model, data)
        root = int(mj_model.jnt_dofadr[mj_model.joint("root").id])
        ball_dof = int(mj_model.jnt_dofadr[mj_model.joint("ball_root").id])
        ball = jnp.stack(
            [
                data.xpos[mj_model.body("ball").id] - position,
                data.qvel[ball_dof : ball_dof + 3] - data.qvel[root : root + 3],
                data.qvel[ball_dof + 3 : ball_dof + 6],
            ]
        )
        target = data.site_xpos[mj_model.site("target").id] - position
        return jnp.concatenate(
            [
                *_observation(mj_model, data),
                jnp.dot(ball, frame).reshape(-1),
                jnp.dot(target, frame),
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Upright, times near the ball, times half plus half the ball near the target."""
        mj_model = self.mj_model
        arena = float(mj_model.geom_size[mj_model.geom("floor").id, 0]) * math.sqrt(2)
        workspace = float(mj_model.site_size[mj_model.site("workspace").id, 0])
        ball_radius = float(mj_model.geom_size[mj_model.geom("ball").id, 0])
        target_radius = float(mj_model.site_size[mj_model.site("target").id, 0])
        ball = next_data.xpos[mj_model.body("ball").id]
        to_ball = _common.norm((next_data.site_xpos[mj_model.site("workspace").id] - ball)[:2])
        to_target = _common.norm((next_data.site_xpos[mj_model.site("target").id] - ball)[:2])
        reach = tolerance(
            to_ball,
            bounds=(0, workspace + ball_radius),
            sigmoid="linear",
            margin=arena,
            value_at_margin=0,
        )
        fetch = tolerance(
            to_target, bounds=(0, target_radius), sigmoid="linear", margin=arena, value_at_margin=0
        )
        return _upright(mj_model, next_data) * reach * (0.5 + 0.5 * fetch)
