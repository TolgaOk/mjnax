"""Swimmer: swim a chain of links to a target, ported from ``dm_control.suite.swimmer``."""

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


def _links(root: ElementTree.Element, n_bodies: int) -> None:
    """Chain ``n_bodies - 1`` jointed, actuated, and sensed links to the head, as dm_control's
    ``_make_model`` does, and move the target's light into the target's mocap body."""
    if n_bodies < 3:
        raise ValueError(f"At least 3 bodies required. Received {n_bodies}")
    parent = root.find("./worldbody/body")
    assert parent is not None
    actuator = ElementTree.SubElement(root, "actuator")
    sensor = ElementTree.SubElement(root, "sensor")
    for body_index in range(n_bodies - 1):
        child = ElementTree.Element("body", name=f"segment_{body_index}")
        child.set("pos", "0 .1 0")
        ElementTree.SubElement(child, "geom", {"class": "visual", "name": f"visual_{body_index}"})
        ElementTree.SubElement(
            child, "geom", {"class": "inertial", "name": f"inertial_{body_index}"}
        )
        site_name = f"site_{body_index}"
        child.append(ElementTree.Element("site", name=site_name))
        joint_name = f"joint_{body_index}"
        joint_limit = 360.0 / n_bodies
        child.append(
            ElementTree.Element(
                "joint", {"name": joint_name, "range": f"{-joint_limit} {joint_limit}"}
            )
        )
        actuator.append(ElementTree.Element("motor", name=f"motor_{body_index}", joint=joint_name))
        sensor.append(
            ElementTree.Element("velocimeter", name=f"velocimeter_{body_index}", site=site_name)
        )
        sensor.append(ElementTree.Element("gyro", name=f"gyro_{body_index}", site=site_name))
        parent.append(child)
        parent = child
    scale = n_bodies / 6.0
    for camera in root.findall("./worldbody/body/camera"):
        if camera.get("mode") == "trackcom":
            old = camera.get("pos", "").split(" ")
            camera.set("pos", " ".join(str(float(dim) * scale) for dim in old))
    world = root.find("worldbody")
    target = root.find("./worldbody/body[@name='target']")
    light = root.find("./worldbody/light[@name='target_light']")
    assert world is not None and target is not None and light is not None
    world.remove(light)
    height = float(light.get("pos", "").split()[2]) - float(target.get("pos", "").split()[2])
    light.set("pos", f"0 0 {height}")
    target.append(light)


def _nose_to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """The target relative to the nose, in the head's frame, horizontal components."""
    nose = mj_model.geom("nose").id
    head = mj_model.body("head").id
    return jnp.dot(data.mocap_pos[0] - data.geom_xpos[nose], data.xmat[head])[:2]


class _Swimmer:
    """The task shared by the swimmers, whose number of links ``n_links`` sets."""

    n_links: ClassVar[int]
    control_timestep: ClassVar[float | None] = 0.03
    backend: Backend[Data]
    time_limit: float

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """dm_control's model with ``n_links`` links, the target in a mocap body."""
        return _common.compile_xml(
            "swimmer.xml", mocap=("target",), make=functools.partial(_links, n_bodies=self.n_links)
        )

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> DmcEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random joint angles and heading, at rest, and a target within 2, or 0.3 with
        probability 0.2, along each horizontal axis."""
        kq, kc, kt = jrd.split(key, 3)
        data = phys.init(
            _common.limited_and_rotational(kq, phys.mj_model), jnp.zeros(phys.mj_model.nv)
        )
        box = jnp.where(jrd.uniform(kc, ()) < 0.2, 0.3, 2.0)
        xy = jrd.uniform(kt, (2,), minval=-box, maxval=box)
        mocap_pos = jnp.asarray(phys.mj_model.body("target").pos).at[:2].set(xy)
        return phys.replace(data, mocap_pos=mocap_pos[None])

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angles, the target from the nose, and each body's planar velocities."""
        velocities = data.sensordata[12:].reshape(-1, 6)[:, jnp.asarray([0, 1, 5])].reshape(-1)
        return jnp.concatenate([data.qpos[3:], _nose_to_target(self.mj_model, data), velocities])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Long-tailed tolerance of the nose's distance to the target."""
        size = float(self.mj_model.geom_size[self.mj_model.geom("target").id, 0])
        distance = _common.norm(_nose_to_target(self.mj_model, next_data))
        return tolerance(distance, bounds=(0, size), margin=5 * size, sigmoid="long_tail")

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class Swimmer6(_Swimmer):
    """Swim a six-link swimmer to a target; ``dmc/Swimmer6``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/Swimmer6"
    n_links: ClassVar[int] = 6
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 30


@dataclasses.dataclass(frozen=True)
class Swimmer15(_Swimmer):
    """Swim a fifteen-link swimmer to a target; ``dmc/Swimmer15``.

    Attributes:
        backend: Physics backend constructor.
        time_limit: Episode duration in seconds.
    """

    name: ClassVar[str] = "dmc/Swimmer15"
    n_links: ClassVar[int] = 15
    backend: Backend[Data] = physics.Mujoco
    time_limit: float = 30
