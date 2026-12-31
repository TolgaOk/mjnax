"""Swimmer: swim a six-link swimmer to a target, ported from
``mujoco_playground/_src/dm_control_suite/swimmer.py``."""

from __future__ import annotations

import dataclasses
import functools
import xml.etree.ElementTree as ElementTree
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.playground import _common
from mjnax.env.playground._common import Data, PlaygroundEnv
from mjnax.env.rewards import tolerance


@dataclasses.dataclass(frozen=True)
class SwimmerSwimmer6:
    """Swim a six-link swimmer's nose to a target; ``playground/SwimmerSwimmer6``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/SwimmerSwimmer6"
    n_links: ClassVar[int] = 6
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=40)
    ctrl_dt: float = 0.03
    sim_dt: float = 0.003
    episode_length: int = _common.EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(self._model_text(), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random root angle and joints, and a target near or far from the origin."""
        mj_model = phys.mj_model
        _, key1, key2, key3, key4 = jrd.split(key, 5)
        nq = mj_model.nq
        low, high = mj_model.jnt_range[3:, 0], mj_model.jnt_range[3:, 1]
        qpos = jnp.zeros(nq)
        qpos = qpos.at[2].set(jrd.uniform(key1, (), minval=-jnp.pi, maxval=jnp.pi))
        qpos = qpos.at[3:].set(jrd.uniform(key2, (nq - 3,), minval=low, maxval=high))
        data = _common.init(phys, qpos)
        target_box = jnp.where(jrd.bernoulli(key3, 0.2), 0.3, 2.0)
        xy = jrd.uniform(key4, (2,), minval=-target_box, maxval=target_box)
        mocap = mj_model.body("target").mocapid[0]
        return phys.replace(data, mocap_pos=data.mocap_pos.at[mocap, :2].set(xy))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)

    def obs(self, data: Data, /) -> jax.Array:
        """Joint angles, nose-to-target vector, and local body velocities."""
        velocities = data.sensordata[12:].reshape((-1, 6))[:, [0, 1, 5]].ravel()
        return jnp.concatenate([data.qpos[3:], self._to_target(data), velocities])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Long-tailed tolerance of the nose's distance to the target."""
        target_size = self.mj_model.geom_size[self.mj_model.geom("target").id, 0]
        return tolerance(
            jnp.linalg.norm(self._to_target(next_data)),
            bounds=(0, target_size),
            margin=5 * target_size,
            sigmoid="long_tail",
        )

    def _to_target(self, data: Data) -> jax.Array:
        """Planar vector from the nose to the target, in the head frame."""
        mj_model = self.mj_model
        target, nose = mj_model.geom("target").id, mj_model.geom("nose").id
        to_target = data.geom_xpos[target] - data.geom_xpos[nose]
        return (to_target @ data.xmat[mj_model.body("head").id])[:2]

    def _model_text(self) -> str:
        """Model text with ``n_links`` bodies, generated as Playground does."""
        mjcf = ElementTree.fromstring(_common.text("swimmer.xml"))
        head = mjcf.find("./worldbody/body")
        assert head is not None
        actuator = ElementTree.SubElement(mjcf, "actuator")
        sensor = ElementTree.SubElement(mjcf, "sensor")
        parent = head
        for index in range(self.n_links - 1):
            site, joint = f"site_{index}", f"joint_{index}"
            child = ElementTree.Element("body", name=f"segment_{index}")
            child.set("pos", "0 .1 0")
            ElementTree.SubElement(child, "geom", {"class": "visual", "name": f"visual_{index}"})
            ElementTree.SubElement(
                child, "geom", {"class": "inertial", "name": f"inertial_{index}"}
            )
            child.append(ElementTree.Element("site", name=site))
            limit = 360.0 / self.n_links
            child.append(
                ElementTree.Element("joint", {"name": joint, "range": f"{-limit} {limit}"})
            )
            actuator.append(ElementTree.Element("motor", name=f"motor_{index}", joint=joint))
            sensor.append(
                ElementTree.Element("velocimeter", name=f"velocimeter_{index}", site=site)
            )
            sensor.append(ElementTree.Element("gyro", name=f"gyro_{index}", site=site))
            parent.append(child)
            parent = child
        for camera in mjcf.findall("./worldbody/body/camera"):
            if camera.get("mode") == "trackcom":
                position = camera.get("pos", "").split(" ")
                camera.set("pos", " ".join(str(float(x) * self.n_links / 6.0) for x in position))
        return ElementTree.tostring(mjcf, encoding="unicode")
