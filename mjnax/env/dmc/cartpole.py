"""Cartpole: balance or swing up a pole on a cart, ported from ``dm_control.suite.cartpole``."""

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


class _Cartpole:
    """Balance ``num_poles`` chained poles, or first ``swing_up``, with a smooth or a
    ``sparse`` reward."""

    swing_up: ClassVar[bool]
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data]
    time_limit: float

    @property
    def sparse(self) -> bool:
        """Whether the reward is sparse."""
        return False

    @property
    def num_poles(self) -> int:
        """Number of chained poles."""
        return 1

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with ``num_poles`` poles."""
        make = functools.partial(_poles, num_poles=self.num_poles)
        return _common.compile_xml("cartpole.xml", make=make)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Poles near down for swing-up or near up for balance, with small velocities."""
        nv = phys.mj_model.nv
        key1, key2, key3 = jrd.split(key, 3)
        if self.swing_up:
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

    def obs(self, data: Data, /) -> jax.Array:
        """Cart position, each pole's angle cosine and sine, and velocities."""
        poles = jnp.stack([data.xmat[2:, 2, 2], data.xmat[2:, 0, 2]], axis=-1).reshape(-1)
        return jnp.concatenate([data.qpos[:1], poles, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Upright, centered, small control and velocity; or both in bounds when sparse."""
        cart_position = next_data.qpos[0]
        pole_angle_cosine = next_data.xmat[2:, 2, 2]
        if self.sparse:
            cart_in_bounds = tolerance(cart_position, (-0.25, 0.25))
            angle_in_bounds = tolerance(pole_angle_cosine, (0.995, 1)).prod()
            return cart_in_bounds * angle_in_bounds
        upright = (pole_angle_cosine + 1) / 2
        centered = (1 + tolerance(cart_position, margin=2)) / 2
        small_control = tolerance(act, margin=1, value_at_margin=0, sigmoid="quadratic")[0]
        small_control = (4 + small_control) / 5
        small_velocity = (1 + tolerance(next_data.qvel[1:], margin=5).min()) / 2
        return upright.mean() * small_control * small_velocity * centered

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class CartpoleBalance(_Cartpole):
    """Balance an upright pole on a cart with a smooth reward; ``dmc/CartpoleBalance``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleBalance"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10


@dataclasses.dataclass(frozen=True)
class CartpoleBalanceSparse(_Cartpole):
    """Balance an upright pole on a cart with a sparse reward; ``dmc/CartpoleBalanceSparse``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleBalanceSparse"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10


@dataclasses.dataclass(frozen=True)
class CartpoleSwingup(_Cartpole):
    """Swing a hanging pole up on a cart with a smooth reward; ``dmc/CartpoleSwingup``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleSwingup"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10


@dataclasses.dataclass(frozen=True)
class CartpoleSwingupSparse(_Cartpole):
    """Swing a hanging pole up on a cart with a sparse reward; ``dmc/CartpoleSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleSwingupSparse"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10


@dataclasses.dataclass(frozen=True)
class CartpoleTwoPoles(_Cartpole):
    """Swing two chained poles up on a cart with a smooth reward; ``dmc/CartpoleTwoPoles``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/CartpoleTwoPoles"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = False
    num_poles: ClassVar[int] = 2
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10


@dataclasses.dataclass(frozen=True)
class CartpoleThreePoles(_Cartpole):
    """Swing three or more chained poles up on a cart; ``dmc/CartpoleThreePoles``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
        num_poles: Number of chained poles.
        sparse: Whether the reward is sparse.
    """

    name: ClassVar[str] = "dmc/CartpoleThreePoles"
    swing_up: ClassVar[bool] = True
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 10
    num_poles: int = 3
    sparse: bool = False
