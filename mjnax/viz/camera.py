"""View cameras: the camera through which a scene is watched, part of the scene."""

from __future__ import annotations

import dataclasses

import numpy as np
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _structs as structs

from mjnax.env.physics import compile_model, spec_of


@dataclasses.dataclass(frozen=True)
class Orbit:
    """A camera that looks at a world point or follows a body's centre of mass from a
    distance, azimuth, and elevation, like MuJoCo's free and tracking cameras.

    A camera that follows a body sits in it, so the cameras of later bodies move one
    index up; the model's cameras keep their names.

    Attributes:
        target: The world point ``(x, y, z)`` to look at, or the name of the body to
            follow, such as one from the trajectory's mean position.
        distance: Distance from the target.
        azimuth: Direction of view about the vertical, in degrees; 90 looks along +y.
        elevation: Angle of view above the horizontal, in degrees; negative looks down.
        fovy: Vertical field of view, in degrees.
        name: Name of the camera.
    """

    target: str | tuple[float, float, float] = (0.0, 0.0, 0.0)
    distance: float = 3.0
    azimuth: float = 90.0
    elevation: float = -20.0
    fovy: float = 45.0
    name: str = "view"

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        """A copy of a model compiled by mjnax with the camera, placed at the reference
        pose; ``mj_model`` is not modified."""
        az, el = np.radians([self.azimuth, self.elevation])
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0.0])
        rotation = np.stack([right, np.cross(right, forward), -forward], 1)
        mj_data = structs.MjData(mj_model)
        functions.mj_forward(mj_model, mj_data)
        spec = spec_of(mj_model)
        if isinstance(self.target, str):
            body = mj_model.body(self.target).id
            frame, origin = mj_data.xmat[body].reshape(3, 3), mj_data.xpos[body]
            parent, center = spec.body(self.target), mj_data.subtree_com[body]
            mode = enums.mjtCamLight.mjCAMLIGHT_TRACKCOM
        else:
            frame, origin, parent = np.eye(3), np.zeros(3), spec.worldbody
            center, mode = np.asarray(self.target), enums.mjtCamLight.mjCAMLIGHT_FIXED
        quat = np.zeros(4)
        functions.mju_mat2Quat(quat, (frame.T @ rotation).ravel())
        pos = frame.T @ (center - self.distance * forward - origin)
        parent.add_camera(name=self.name, pos=pos, quat=quat, mode=mode, fovy=self.fovy)
        return compile_model(spec)
