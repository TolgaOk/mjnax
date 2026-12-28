"""LQR: regulate a chain of springs to rest, ported from ``dm_control.suite.lqr``."""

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
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.dmc import _common
from mjnax.env.dmc._common import Backend, Data, DmcEnv
from mjnax.env.env import Physics

#: Weight of the control cost in the reward.
_CONTROL_COST_COEF = 0.1
#: State norm below which an episode ends.
_TERMINAL_TOL = 1e-6


def _chain(
    root: ElementTree.Element,
    n_bodies: int,
    n_actuators: int,
    random: np.random.RandomState,
    stiffness_range: tuple[float, float] = (15, 25),
    damping_range: tuple[float, float] = (0, 0),
) -> None:
    """Chain ``n_bodies`` sliding bodies joined by tendons, the first ``n_actuators`` actuated,
    with stiffnesses and dampings drawn from ``random`` as dm_control's ``_make_model`` does."""
    if n_bodies < 1 or n_actuators < 1:
        raise ValueError("At least 1 body and 1 actuator required.")
    if n_actuators > n_bodies:
        raise ValueError("At most 1 actuator per body.")
    parent = root.find("./worldbody")
    assert parent is not None
    actuator = ElementTree.SubElement(root, "actuator")
    tendon = ElementTree.SubElement(root, "tendon")
    for body in range(n_bodies):
        child = ElementTree.Element("body", name=f"body_{body}")
        child.set("pos", ".25 0 0")
        joint = ElementTree.SubElement(child, "joint", name=f"joint_{body}")
        child.append(ElementTree.Element("geom", name=f"geom_{body}"))
        joint.set("stiffness", str(random.uniform(stiffness_range[0], stiffness_range[1])))
        joint.set("damping", str(random.uniform(damping_range[0], damping_range[1])))
        site_name = f"site_{body}"
        child.append(ElementTree.Element("site", name=site_name))
        if body == 0:
            child.set("pos", ".25 0 .1")
        if body < n_actuators:
            actuator.append(
                ElementTree.Element("motor", name=f"motor_{body}", joint=f"joint_{body}")
            )
        if body < n_bodies - 1:
            spatial = ElementTree.SubElement(tendon, "spatial", name=f"tendon_{body}")
            spatial.append(ElementTree.Element("site", site=site_name))
            spatial.append(ElementTree.Element("site", site=f"site_{body + 1}"))
        parent.append(child)
        parent = child


class _Lqr:
    """The task shared by the LQR levels, whose bodies ``n_bodies`` and actuated bodies
    ``n_actuators`` set."""

    n_bodies: ClassVar[int]
    n_actuators: ClassVar[int]
    control_timestep: ClassVar[float | None] = None
    backend: Backend[Data]
    time_limit: float
    random: int

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model, its stiffnesses drawn by numpy's generator seeded ``random``."""
        make = functools.partial(
            _chain,
            n_bodies=self.n_bodies,
            n_actuators=self.n_actuators,
            random=np.random.RandomState(self.random),
        )
        return _common.compile_xml("lqr.xml", make=make)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Positions uniform on the sphere of radius ``sqrt(2)``, at rest."""
        unit = jrd.normal(key, (phys.mj_model.nq,))
        qpos = math.sqrt(2) * unit / _common.norm(unit)
        return phys.init(qpos, jnp.zeros(phys.mj_model.nv))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Positions and velocities."""
        return jnp.concatenate([data.qpos, data.qvel])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """One minus the quadratic costs of the positions and the controls."""
        state_cost = 0.5 * jnp.dot(next_data.qpos, next_data.qpos)
        control_cost = 0.5 * jnp.dot(next_data.ctrl, next_data.ctrl)
        return 1 - (state_cost + control_cost * _CONTROL_COST_COEF)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Whether the state, positions and velocities, has come within ``1e-6`` of rest."""
        return _common.norm(jnp.concatenate([next_data.qpos, next_data.qvel])) < _TERMINAL_TOL


@dataclasses.dataclass(frozen=True)
class Lqr21(_Lqr):
    """Regulate two bodies to rest, the first actuated; ``dmc/Lqr21``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds, unlimited as in dm_control.
        random: Seed of numpy's generator that draws the stiffnesses when the model is
            made, as dm_control's ``random`` does; episodes draw from the keys given.
    """

    name: ClassVar[str] = "dmc/Lqr21"
    n_bodies: ClassVar[int] = 2
    n_actuators: ClassVar[int] = 1
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = math.inf
    random: int = 0


@dataclasses.dataclass(frozen=True)
class Lqr62(_Lqr):
    """Regulate six bodies to rest, the first two actuated; ``dmc/Lqr62``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds, unlimited as in dm_control.
        random: Seed of numpy's generator that draws the stiffnesses when the model is
            made, as dm_control's ``random`` does; episodes draw from the keys given.
    """

    name: ClassVar[str] = "dmc/Lqr62"
    n_bodies: ClassVar[int] = 6
    n_actuators: ClassVar[int] = 2
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = math.inf
    random: int = 0
