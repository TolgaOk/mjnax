"""DeepMind Control Suite tasks on dm_control's own models, ported from dm_control 1.0.53.

Each task reproduces the model, observation, reward, episode length, and reset
distribution of ``dm_control.suite``, unlike ``playground/``, whose models Playground
tuned for accelerators. Observations are flat arrays in the order of dm_control's
``flat_observation=True``. As in dm_control, episodes never terminate; they end after
``time_limit`` seconds of control steps. Task fields carry the keyword arguments of the
dm_control constructor under the same names, plus the physics backend, by default
``Mujoco``.

dm_control's step ends with ``mj_step1``, which leaves the position- and
velocity-dependent quantities at the new state and the acceleration-dependent ones, such
as touch sensors, at the last physics step; every task builds its backend with
``step1=True``, which does the same. On the ``Mujoco`` backend with ``jax_enable_x64``,
observations, rewards, and states match dm_control on the installed MuJoCo bit for bit
from the same state,
including its solver warm start. Resets match in distribution, except that Cheetah's
first settling step in dm_control reads the position-dependent quantities of the default
pose rather than of the drawn one, which is not reproduced.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from pathlib import Path
from typing import Any, ClassVar, Protocol

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _enums as enums
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Box, Env, Physics, Spec
from mjnax.env.rewards import tolerance

_ASSETS = Path(__file__).parents[1] / "assets" / "dmc"

type Data = physics.Data[Any]
type DmcEnv = Env[Data, jax.Array, jax.Array]


class Backend(Protocol):
    """Constructor of a physics backend whose steps may end with ``mj_step1``."""

    def __call__(
        self, mj_model: structs.MjModel, /, *, contact_forces: bool = False, step1: bool = False
    ) -> Physics[Data]: ...


@functools.cache
def _assets() -> dict[str, bytes]:
    """dm_control's shared include files, keyed as ``dm_control.suite.common`` keys them."""
    return {
        f"./common/{path.name}": path.read_bytes()
        for path in sorted((_ASSETS / "common").glob("*.xml"))
    }


def _compile(xml: str) -> structs.MjModel:
    """Compile one of dm_control's model files with the shared includes.

    Clears the energy flag that Cartpole sets, which MJX rejects; energy fills only
    ``mjData.energy``, which no task reads, and changes no other quantity.
    """
    spec = specs.MjSpec.from_string((_ASSETS / xml).read_text(), _assets())
    spec.option.enableflags &= ~int(enums.mjtEnableBit.mjENBL_ENERGY)
    return physics.compile_model(spec)


def _frame_skip(task: Any) -> int:
    """Physics steps per control step, as dm_control's ``compute_n_steps`` rounds them."""
    if task.control_timestep is None:
        return 1
    return int(round(task.control_timestep / task.mj_model.opt.timestep))


def _build(task: Any) -> DmcEnv:
    """Compose a task with its backend, deriving the observation shape from a reset."""
    phys = task.backend(task.mj_model, step1=True)
    obs = jax.eval_shape(lambda: task.obs(task.reset(jrd.key(0), phys)))
    ctrlrange = task.mj_model.actuator_ctrlrange
    dt = task.mj_model.opt.timestep * task.frame_skip
    spec = Spec(
        name=task.name,
        obs=Box(shape=obs.shape),
        act=Box(shape=(task.mj_model.nu,), low=ctrlrange[:, 0].copy(), high=ctrlrange[:, 1].copy()),
        dt=dt,
        max_eps_len=None if math.isinf(task.time_limit) else math.ceil(task.time_limit / dt),
    )
    return Env(spec=spec, physics=phys, task=task)


def _limited_and_rotational(key: jax.Array, mj_model: structs.MjModel) -> jax.Array:
    """Joint positions drawn as dm_control's ``randomize_limited_and_rotational_joints``.

    Limited hinges and slides are uniform in their ranges and unlimited hinges in
    ``[-pi, pi]``; other joints keep their reference positions.

    Raises:
        ValueError: If the model has ball or free joints, which are not ported.
    """
    qpos = jnp.asarray(mj_model.qpos0)
    keys = jrd.split(key, mj_model.njnt)
    for joint in range(mj_model.njnt):
        kind = enums.mjtJoint(mj_model.jnt_type[joint])
        adr = int(mj_model.jnt_qposadr[joint])
        if kind not in (enums.mjtJoint.mjJNT_HINGE, enums.mjtJoint.mjJNT_SLIDE):
            raise ValueError(f"randomizing {kind.name} joints is not ported")
        if mj_model.jnt_limited[joint]:
            low, high = mj_model.jnt_range[joint]
        elif kind == enums.mjtJoint.mjJNT_HINGE:
            low, high = -jnp.pi, jnp.pi
        else:
            continue
        qpos = qpos.at[adr].set(jrd.uniform(keys[joint], (), minval=low, maxval=high))
    return qpos


def _cartpole_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Pole near down for swing-up or near up for balance, with small velocities."""
    mj_model = phys.mj_model
    nv = mj_model.nv
    key1, key2, key3 = jrd.split(key, 3)
    if task.swing_up:
        qpos = jnp.concatenate(
            [
                0.01 * jrd.normal(key1, (1,)),
                jnp.pi + 0.01 * jrd.normal(key2, (1,)),
                0.1 * jrd.normal(key3, (nv - 2,)),
            ]
        )
    else:
        qpos = jnp.concatenate(
            [
                jrd.uniform(key1, (1,), minval=-0.1, maxval=0.1),
                jrd.uniform(key2, (nv - 1,), minval=-0.034, maxval=0.034),
            ]
        )
    qvel = 0.01 * jrd.normal(jrd.fold_in(key, 1), (nv,))
    return phys.init(qpos, qvel)


def _cartpole_obs(data: Data) -> jax.Array:
    """Cart position, each pole's angle cosine and sine, and velocities."""
    poles = jnp.stack([data.xmat[2:, 2, 2], data.xmat[2:, 0, 2]], axis=-1).reshape(-1)
    return jnp.concatenate([data.qpos[:1], poles, data.qvel])


def _cartpole_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Upright, centered, small control and velocity; or both in bounds when sparse."""
    cart_position = data.qpos[0]
    pole_angle_cosine = data.xmat[2:, 2, 2]
    if task.sparse:
        cart_in_bounds = tolerance(cart_position, (-0.25, 0.25))
        angle_in_bounds = tolerance(pole_angle_cosine, (0.995, 1)).prod()
        return cart_in_bounds * angle_in_bounds
    upright = (pole_angle_cosine + 1) / 2
    centered = (1 + tolerance(cart_position, margin=2)) / 2
    small_control = tolerance(act, margin=1, value_at_margin=0, sigmoid="quadratic")[0]
    small_control = (4 + small_control) / 5
    small_velocity = (1 + tolerance(data.qvel[1:], margin=5).min()) / 2
    return upright.mean() * small_control * small_velocity * centered


@dataclasses.dataclass(frozen=True)
class CartpoleBalance:
    """Balance an upright pole on a cart with a smooth reward; ``dmc/CartpoleBalance``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleBalance"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as dm_control does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _cartpole_obs(data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class CartpoleBalanceSparse:
    """Balance an upright pole on a cart with a sparse reward; ``dmc/CartpoleBalanceSparse``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleBalanceSparse"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = True
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as dm_control does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _cartpole_obs(data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class CartpoleSwingup:
    """Swing a hanging pole up on a cart with a smooth reward; ``dmc/CartpoleSwingup``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleSwingup"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as dm_control does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _cartpole_obs(data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class CartpoleSwingupSparse:
    """Swing a hanging pole up on a cart with a sparse reward; ``dmc/CartpoleSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleSwingupSparse"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = True
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as dm_control does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _cartpole_obs(data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def _sensor(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Readings of a named sensor."""
    sensor = mj_model.sensor(name)
    adr, dim = mj_model.sensor_adr[sensor.id], mj_model.sensor_dim[sensor.id]
    return data.sensordata[adr : adr + dim]


@dataclasses.dataclass(frozen=True)
class CheetahRun:
    """Run a planar cheetah forward; ``dmc/CheetahRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CheetahRun"
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("cheetah.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Limited joints drawn uniformly, then 200 settling steps with the clock reset."""
        mj_model = phys.mj_model
        limited = jnp.asarray(mj_model.jnt_limited, jnp.bool_)
        drawn = jrd.uniform(
            key,
            (mj_model.njnt,),
            minval=mj_model.jnt_range[:, 0],
            maxval=mj_model.jnt_range[:, 1],
        )
        qpos = jnp.where(limited, drawn, jnp.asarray(mj_model.qpos0))
        data = phys.step(phys.init(qpos, jnp.zeros(mj_model.nv)), jnp.zeros(mj_model.nu), 200)
        return phys.replace(data, time=jnp.asarray(0.0))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions without the horizontal one, and velocities."""
        return jnp.concatenate([data.qpos[1:], data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Linear tolerance of the forward speed above 10."""
        speed = _sensor(self.mj_model, next_data, "torso_subtreelinvel")[0]
        return tolerance(
            speed, bounds=(10, float("inf")), margin=10, value_at_margin=0, sigmoid="linear"
        )

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def _walker_obs(task: Any, data: Data) -> jax.Array:
    """Body orientations, torso height, and velocities."""
    torso = task.mj_model.body("torso").id
    orientations = jnp.stack([data.xmat[1:, 0, 0], data.xmat[1:, 0, 2]], axis=-1).reshape(-1)
    return jnp.concatenate([orientations, data.xpos[torso, 2:], data.qvel])


def _walker_reward(task: Any, data: Data) -> jax.Array:
    """Standing tall and upright, times moving at ``move_speed`` unless it is zero."""
    torso = task.mj_model.body("torso").id
    standing = tolerance(data.xpos[torso, 2], bounds=(1.2, float("inf")), margin=1.2 / 2)
    upright = (1 + data.xmat[torso, 2, 2]) / 2
    stand_reward = (3 * standing + upright) / 4
    if task.move_speed == 0:
        return stand_reward
    move_reward = tolerance(
        _sensor(task.mj_model, data, "torso_subtreelinvel")[0],
        bounds=(task.move_speed, float("inf")),
        margin=task.move_speed / 2,
        value_at_margin=0.5,
        sigmoid="linear",
    )
    return stand_reward * (5 * move_reward + 1) / 6


@dataclasses.dataclass(frozen=True)
class WalkerStand:
    """Stand a planar walker up; ``dmc/WalkerStand``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/WalkerStand"
    move_speed: ClassVar[float] = 0
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("walker.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint angles drawn by dm_control's joint randomizer, at rest."""
        qpos = _limited_and_rotational(key, phys.mj_model)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _walker_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _walker_reward(self, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class WalkerWalk:
    """Walk a planar walker forward at 1 m/s; ``dmc/WalkerWalk``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/WalkerWalk"
    move_speed: ClassVar[float] = 1
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("walker.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint angles drawn by dm_control's joint randomizer, at rest."""
        qpos = _limited_and_rotational(key, phys.mj_model)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _walker_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _walker_reward(self, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class WalkerRun:
    """Run a planar walker forward at 8 m/s; ``dmc/WalkerRun``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/WalkerRun"
    move_speed: ClassVar[float] = 8
    control_timestep: ClassVar[float | None] = 0.025
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 25

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model."""
        return _compile("walker.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Joint angles drawn by dm_control's joint randomizer, at rest."""
        qpos = _limited_and_rotational(key, phys.mj_model)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """dm_control's flat observation."""
        return _walker_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """dm_control's reward after the step."""
        return _walker_reward(self, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


RECIPES = (
    CartpoleBalance(),
    CartpoleBalanceSparse(),
    CartpoleSwingup(),
    CartpoleSwingupSparse(),
    CheetahRun(),
    WalkerStand(),
    WalkerWalk(),
    WalkerRun(),
)
