"""Fish: swim to a target, ported from
``mujoco_playground/_src/dm_control_suite/fish.py``."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _structs as structs

from mjnax.env.env import Backend, Physics
from mjnax.env.playground import _common
from mjnax.env.playground._common import Data, PlaygroundEnv
from mjnax.env.rewards import tolerance


@dataclasses.dataclass(frozen=True)
class FishSwim:
    """Swim a fish's mouth to a target; ``playground/FishSwim``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FishSwim"
    joints: ClassVar[tuple[str, ...]] = (
        "tail1",
        "tail_twist",
        "tail2",
        "finright_roll",
        "finright_pitch",
        "finleft_roll",
        "finleft_pitch",
    )
    backend: Backend[Data] = _common.warp(naconmax=0, njmax=25)
    ctrl_dt: float = 0.04
    sim_dt: float = 0.002
    episode_length: int = _common.EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _common.compile_text(_common.text("fish.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _common.frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _common.build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Random orientation and joint angles, and a target in a box above the floor."""
        mj_model = phys.mj_model
        _, key1, key2, key3 = jrd.split(key, 4)
        joints = self._joint_addresses()
        qpos = jnp.zeros(mj_model.nq)
        quat = jrd.normal(key1, (4,))
        qpos = qpos.at[3:7].set(quat / jnp.linalg.norm(quat))
        qpos = qpos.at[joints].set(jrd.uniform(key2, (len(joints),), minval=-0.2, maxval=0.2))
        data = _common.init(phys, qpos)
        low, high = jnp.array([-0.4, -0.4, 0.1]), jnp.array([0.4, 0.4, 0.3])
        xyz = jrd.uniform(key3, (3,), minval=low, maxval=high)
        mocap = mj_model.body("target").mocapid[0]
        return phys.replace(data, mocap_pos=data.mocap_pos.at[mocap].set(xyz))

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _common.unstable(next_data)

    def obs(self, data: Data, /) -> jax.Array:
        """Uprightness, joint angles, target in the mouth frame, and velocities."""
        upright = data.xmat[self.mj_model.body("torso").id, 2, 2]
        return jnp.concatenate(
            [
                upright.reshape(1),
                data.qpos[self._joint_addresses()],
                self._mouth_to_target(data),
                data.qvel,
            ]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Mostly the mouth reaching the target, partly staying upright."""
        mj_model = self.mj_model
        geoms = [mj_model.geom("mouth").id, mj_model.geom("target").id]
        radii = mj_model.geom_size[geoms, 0].sum()
        in_target = tolerance(
            jnp.linalg.norm(self._mouth_to_target(next_data)),
            bounds=(0, radii),
            margin=2 * radii,
        )
        is_upright = 0.5 * (next_data.xmat[mj_model.body("torso").id, 2, 2] + 1)
        return (7 * in_target + is_upright) / 8

    def _joint_addresses(self) -> np.ndarray:
        """Position addresses of the fin and tail joints."""
        mj_model = self.mj_model
        return np.array([mj_model.jnt_qposadr[mj_model.joint(j).id] for j in self.joints])

    def _mouth_to_target(self, data: Data) -> jax.Array:
        """Target position relative to the mouth, in the mouth frame."""
        mouth, target = self.mj_model.geom("mouth").id, self.mj_model.geom("target").id
        return (data.geom_xpos[target] - data.geom_xpos[mouth]) @ data.geom_xmat[mouth]
