"""Small bundles. The first: a free body with a hinged arm, a mocap target, and an infinite floor.

The floor has a checker texture and the arm a textured mesh; a site and a collision geom are
hidden, the target overrides its material's colour, and a tendon ties the hidden site to the
arm's tip. The second: a height field and a skin on two bones.
"""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCENE = """
<mujoco>
  <visual>
    <rgba haze="0.6 0.7 0.8 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.9 0.9 0.9" rgb2="0.7 0.7 0.7"
             width="32" height="192"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.2 0.2" rgb2="0.6 0.6 0.6"
             width="64" height="64"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="4 4"/>
    <material name="paint" texture="grid" rgba="1 0.9 0.8 1"/>
    <mesh name="wedge" vertex="0 0 0  0.2 0 0  0 0.2 0  0 0 0.2"
          texcoord="0 0  1 0  0 1  1 1" face="0 2 1  0 1 3  0 3 2  1 2 3"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0 0 0.1" material="grid"/>
    <camera name="view" pos="0 -3 1.5" xyaxes="1 0 0 0 0.45 0.9"/>
    <body name="torso" pos="0 0 0.5">
      <freejoint/>
      <geom name="chest" type="box" size="0.2 0.1 0.1" rgba="0.8 0.3 0.2 1"/>
      <geom name="collider" type="sphere" size="0.3" group="3"/>
      <site name="hidden" size="0.02" group="4"/>
      <body name="arm">
        <joint name="hinge" axis="0 1 0"/>
        <geom name="bone" type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" rgba="0.2 0.4 0.6 1"/>
        <geom name="hand" type="mesh" mesh="wedge" pos="0.4 0 0" material="paint"
              contype="0" conaffinity="0"/>
        <site name="tip" pos="0.4 0 0.1" size="0.02" rgba="1 1 0 1"/>
      </body>
    </body>
    <body name="target" mocap="true" pos="1 0 0.2">
      <geom name="goal" type="sphere" size="0.08" contype="0" conaffinity="0" material="paint"
            rgba="0.3 0.7 0.5 1"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="leash" width="0.01" rgba="0.9 0.9 0.2 1">
      <site site="hidden"/>
      <site site="tip"/>
    </spatial>
  </tendon>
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


SHAPES = """
<mujoco>
  <asset>
    <hfield name="hill" nrow="3" ncol="4" size="1.5 1 0.4 0.1"
            elevation="0 0 0 0  0 1 0.5 0  0 0 0 0"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.2 0.2" rgb2="0.6 0.6 0.6"
             width="8" height="8"/>
    <material name="grid" texture="grid" texrepeat="2 2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera name="view" pos="0 -4 2" xyaxes="1 0 0 0 0.45 0.9"/>
    <geom name="ground" type="hfield" hfield="hill" material="grid"/>
    <body name="upper" pos="0 0 1">
      <freejoint/>
      <geom name="shoulder" size="0.05" group="3"/>
      <body name="lower" pos="0.5 0 0">
        <joint name="elbow" axis="0 1 0"/>
        <geom name="wrist" size="0.05" group="3"/>
      </body>
    </body>
  </worldbody>
  <deformable>
    <skin name="sleeve" material="grid" rgba="0.8 0.4 0.3 1"
          vertex="0 -0.1 1  0 0.1 1  0.5 -0.1 1  0.5 0.1 1  1 -0.1 1  1 0.1 1"
          texcoord="0 0  0 1  0.5 0  0.5 1  1 0  1 1" face="0 2 1  1 2 3  2 4 3  3 4 5">
      <bone body="upper" bindpos="0 0 1" bindquat="1 0 0 0" vertid="0 1 2 3"
            vertweight="1 1 0.5 0.5"/>
      <bone body="lower" bindpos="0.5 0 1" bindquat="1 0 0 0" vertid="2 3 4 5"
            vertweight="0.5 0.5 1 1"/>
    </skin>
  </deformable>
</mujoco>
"""


def write_shapes_bundle(path: Path, steps: int = 6, dt: float = 0.1) -> Path:
    """Write a bundle of a height field and a skin on two bones: the upper bone rises and
    turns, and the lower one bends at the elbow."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "scene.xml").write_text(SHAPES)
    time = np.arange(steps) * dt
    qpos = np.zeros((steps, 8))
    qpos[:, 2] = 1 + time
    qpos[:, 3:7] = _quat(time)
    qpos[:, 7] = np.sin(5 * time)
    pq.write_table(
        pa.table({"time": pa.array(time), "qpos": _column(qpos)}), path / "motion.parquet"
    )
    (path / "meta.json").write_text(json.dumps({"version": 1, "camera": "view"}))
    return path


@pytest.fixture
def shapes_path(tmp_path: Path) -> Path:
    return write_shapes_bundle(tmp_path / "shapes")
