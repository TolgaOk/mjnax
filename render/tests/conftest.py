"""A small bundle: a free body with a hinged arm, a mocap target, and an infinite floor."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCENE = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0 0 0.1" rgba="0.8 0.8 0.8 1"/>
    <camera name="view" pos="0 -3 1.5" xyaxes="1 0 0 0 0.45 0.9"/>
    <body name="torso" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.2 0.1 0.1" rgba="0.8 0.3 0.2 1"/>
      <body name="arm">
        <joint name="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" rgba="0.2 0.4 0.6 1"/>
      </body>
    </body>
    <body name="target" mocap="true" pos="1 0 0.2">
      <geom type="sphere" size="0.08" contype="0" conaffinity="0" rgba="0.3 0.7 0.5 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _column(rows: np.ndarray) -> pa.FixedSizeListArray:
    """Rows as a fixed-size list column of float32."""
    flat = np.asarray(rows, np.float32).reshape(len(rows), -1)
    return pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), flat.shape[1])


def _quat(angle: np.ndarray) -> np.ndarray:
    """Quaternions of turns by angles about the z axis."""
    return np.stack([np.cos(angle / 2), 0 * angle, 0 * angle, np.sin(angle / 2)], axis=-1)


def write_bundle(path: Path, steps: int = 6, dt: float = 0.1, label: str | None = "Test/clip"):
    """Write a bundle whose body slides and turns, whose arm swings, and whose target moves."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "scene.xml").write_text(SCENE)
    time = np.arange(steps) * dt
    qpos = np.zeros((steps, 8))
    qpos[:, 0], qpos[:, 2] = time, 0.5
    qpos[:, 3:7] = _quat(time)
    qpos[:, 7] = np.sin(3 * time)
    mocap_pos = np.stack([1 + time, 0 * time, 0.2 + 0 * time], axis=-1)[:, None]
    mocap_quat = _quat(2 * time)[:, None]
    columns = {"time": pa.array(time), "qpos": _column(qpos)}
    columns |= {"mocap_pos": _column(mocap_pos), "mocap_quat": _column(mocap_quat)}
    pq.write_table(pa.table(columns), path / "motion.parquet")
    meta = {"version": 1, "camera": "view"} | ({"label": label} if label else {})
    (path / "meta.json").write_text(json.dumps(meta))
    return path


@pytest.fixture
def bundle_path(tmp_path: Path) -> Path:
    return write_bundle(tmp_path / "clip")
