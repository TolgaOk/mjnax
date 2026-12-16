"""The motion of a bundle at the frame times of a video."""

from __future__ import annotations

import dataclasses

import numpy as np
from mujoco import _functions as functions
from mujoco import _structs as structs

from mjnax_render.bundle import Bundle


def _nlerp(start: np.ndarray, stop: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Normalized linear interpolation of unit quaternions along their last axis."""
    sign = np.where(np.sum(start * stop, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    quat = (1.0 - alpha) * start + alpha * sign * stop
    return quat / np.linalg.norm(quat, axis=-1, keepdims=True)


@dataclasses.dataclass(frozen=True, eq=False)
class Frames:
    """States at evenly spaced frame times.

    Attributes:
        time: Time of each frame, shape ``(F,)``.
        qpos: Generalized positions, shape ``(F, nq)``.
        mocap_pos: Positions of the mocap bodies, shape ``(F, nmocap, 3)``, if any.
        mocap_quat: Orientations of the mocap bodies, shape ``(F, nmocap, 4)``, if any.
    """

    time: np.ndarray
    qpos: np.ndarray
    mocap_pos: np.ndarray | None = None
    mocap_quat: np.ndarray | None = None

    @classmethod
    def sample(cls, mj_model: structs.MjModel, bundle: Bundle, fps: float) -> Frames:
        """The bundle's motion every ``1 / fps`` from its first state to its last.

        Positions move between recorded states at constant generalized velocity, so that
        free and ball joints turn along the shortest rotation; mocap bodies move along
        straight lines and turn by normalized linear interpolation.
        """
        if len(bundle.time) == 1:
            return cls(bundle.time, bundle.qpos, bundle.mocap_pos, bundle.mocap_quat)
        start, stop = bundle.time[0], bundle.time[-1]
        time = start + np.arange(int(np.floor((stop - start) * fps + 1e-6)) + 1) / fps
        index = np.clip(
            np.searchsorted(bundle.time, time, side="right") - 1, 0, len(bundle.time) - 2
        )
        alpha = np.clip((time - bundle.time[index]) / np.diff(bundle.time)[index], 0.0, 1.0)
        qpos = bundle.qpos[index].copy()
        velocity = np.zeros(mj_model.nv)
        for frame, (k, a) in enumerate(zip(index, alpha, strict=True)):
            functions.mj_differentiatePos(
                mj_model, velocity, 1.0, bundle.qpos[k], bundle.qpos[k + 1]
            )
            functions.mj_integratePos(mj_model, qpos[frame], velocity, a)
        if bundle.mocap_pos is None or bundle.mocap_quat is None:
            return cls(time, qpos)
        weight = alpha[:, None, None]
        mocap_pos = (1.0 - weight) * bundle.mocap_pos[index] + weight * bundle.mocap_pos[index + 1]
        mocap_quat = _nlerp(bundle.mocap_quat[index], bundle.mocap_quat[index + 1], weight)
        return cls(time, qpos, mocap_pos, mocap_quat)

    def __len__(self) -> int:
        return len(self.time)

    def pose(self, mj_model: structs.MjModel, mj_data: structs.MjData, frame: int) -> None:
        """Put the model in the state of a frame, with its positions computed."""
        mj_data.qpos[:] = self.qpos[frame]
        if self.mocap_pos is not None and self.mocap_quat is not None:
            mj_data.mocap_pos[:] = self.mocap_pos[frame]
            mj_data.mocap_quat[:] = self.mocap_quat[frame]
        functions.mj_forward(mj_model, mj_data)
