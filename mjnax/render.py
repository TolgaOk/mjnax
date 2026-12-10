"""Offscreen rendering of generalized-position trajectories."""

from __future__ import annotations

import chex
import numpy as np
from mujoco import _functions as functions
from mujoco import _structs as structs
from mujoco.renderer import Renderer


def render(
    mj_model: structs.MjModel,
    qpos: chex.Array,
    height: int = 480,
    width: int = 640,
    camera: int | str = -1,
) -> np.ndarray:
    """Render one frame per generalized position.

    Args:
        mj_model: Host MuJoCo model, such as ``env.physics.mj_model``.
        qpos: Generalized positions, shape ``(T, nq)``.
        height: Frame height in pixels.
        width: Frame width in pixels.
        camera: Camera index or name; ``-1`` selects the free camera.

    Returns:
        RGB frames, shape ``(T, height, width, 3)``.
    """
    qpos = np.asarray(qpos)
    chex.assert_shape(qpos, (None, mj_model.nq))
    mj_data = structs.MjData(mj_model)
    with Renderer(mj_model, height=height, width=width) as renderer:
        frames = []
        for q in qpos:
            mj_data.qpos[:] = q
            functions.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera=camera)
            frames.append(renderer.render())
    return np.stack(frames)
