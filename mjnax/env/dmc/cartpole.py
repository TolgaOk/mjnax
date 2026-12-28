"""Cartpole: balance or swing up a pole on a cart, ported from ``dm_control.suite.cartpole``."""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, ClassVar
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics
from mjnax.env.rewards import tolerance


def _poles(root: ElementTree.Element, num_poles: int) -> None:
    """Chain ``num_poles`` poles on the cart, lowering the floor and moving the cameras back."""
    if num_poles == 1:
        return
    parent = root.find("./worldbody/body/body")
    assert parent is not None
    for pole_index in range(2, num_poles + 1):
        child = ElementTree.Element(
            "body", name=f"pole_{pole_index}", pos="0 0 1", childclass="pole"
        )
        ElementTree.SubElement(child, "joint", name=f"hinge_{pole_index}")
        ElementTree.SubElement(child, "geom", name=f"pole_{pole_index}")
        parent.append(child)
        parent = child
    floor = root.find("./worldbody/geom")
    assert floor is not None
    floor.set("pos", f"0 0 {1 - num_poles - 0.05}")
    cameras = root.findall("./worldbody/camera")
    cameras[0].set("pos", f"0 {-1 - 2 * num_poles} 1")
    cameras[1].set("pos", f"0 {-2 * num_poles} 2")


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
        return _common.compile_xml("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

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
        return _common.compile_xml("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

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
        return _common.compile_xml("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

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
        return _common.compile_xml("cartpole.xml")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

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
class CartpoleTwoPoles:
    """Swing two chained poles up on a cart with a smooth reward; ``dmc/CartpoleTwoPoles``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleTwoPoles"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = False
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with two poles."""
        return _common.compile_xml("cartpole.xml", make=functools.partial(_poles, num_poles=2))

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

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
class CartpoleThreePoles:
    """Swing three or more chained poles up on a cart; ``dmc/CartpoleThreePoles``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        num_poles: Number of chained poles.
        sparse: Whether the reward is sparse.
    """

    name: ClassVar[str] = "dmc/CartpoleThreePoles"
    swing_up: ClassVar[bool] = True
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    num_poles: int = 3
    sparse: bool = False

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with ``num_poles`` poles."""
        return _common.compile_xml(
            "cartpole.xml", make=functools.partial(_poles, num_poles=self.num_poles)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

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
