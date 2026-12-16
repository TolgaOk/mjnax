"""Tests of reading bundles and sampling their motion at frame times."""

import json

import numpy as np
import pytest
from mjnax_render import Bundle, Frames
from mujoco import _structs as structs


def _model(bundle: Bundle) -> structs.MjModel:
    return bundle.spec().compile()


def test_bundle_reads_what_was_written(bundle_path):
    bundle = Bundle.read(bundle_path)
    assert bundle.camera == "view"
    assert bundle.label == "Test/clip"
    np.testing.assert_allclose(bundle.time, np.arange(6) * 0.1)
    assert bundle.qpos.shape == (6, 8)
    assert bundle.mocap_pos is not None and bundle.mocap_pos.shape == (6, 1, 3)
    assert bundle.mocap_quat is not None and bundle.mocap_quat.shape == (6, 1, 4)
    np.testing.assert_allclose(bundle.qpos[:, 0], bundle.time, atol=1e-7)


def test_bundle_needs_its_format_version(bundle_path):
    meta = json.loads((bundle_path / "meta.json").read_text())
    (bundle_path / "meta.json").write_text(json.dumps(meta | {"version": 2}))
    with pytest.raises(ValueError, match="bundle version 2"):
        Bundle.read(bundle_path)


def test_frames_span_the_motion_at_the_frame_rate(bundle_path):
    bundle = Bundle.read(bundle_path)
    frames = Frames.sample(_model(bundle), bundle, fps=50)
    assert len(frames) == 26
    np.testing.assert_allclose(frames.time, np.arange(26) / 50)


def test_frames_match_the_recorded_states_at_their_times(bundle_path):
    bundle = Bundle.read(bundle_path)
    frames = Frames.sample(_model(bundle), bundle, fps=10)
    assert frames.mocap_pos is not None and frames.mocap_quat is not None
    assert bundle.mocap_pos is not None and bundle.mocap_quat is not None
    np.testing.assert_allclose(frames.qpos, bundle.qpos, atol=1e-6)
    np.testing.assert_allclose(frames.mocap_pos, bundle.mocap_pos, atol=1e-6)
    np.testing.assert_allclose(frames.mocap_quat, bundle.mocap_quat, atol=1e-6)


def test_frames_move_halfway_between_recorded_states(bundle_path):
    bundle = Bundle.read(bundle_path)
    frames = Frames.sample(_model(bundle), bundle, fps=20)
    middle = frames.qpos[1::2]
    np.testing.assert_allclose(
        middle[:, 7], (bundle.qpos[:-1, 7] + bundle.qpos[1:, 7]) / 2, atol=1e-6
    )
    np.testing.assert_allclose(middle[:, 0], bundle.time[:-1] + 0.05, atol=1e-6)
    turn = 2 * np.arctan2(middle[:, 6], middle[:, 3])
    np.testing.assert_allclose(turn, bundle.time[:-1] + 0.05, atol=1e-5)


def test_frames_keep_rotations_unit(bundle_path):
    bundle = Bundle.read(bundle_path)
    frames = Frames.sample(_model(bundle), bundle, fps=37)
    assert frames.mocap_quat is not None
    np.testing.assert_allclose(np.linalg.norm(frames.qpos[:, 3:7], axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(frames.mocap_quat, axis=-1), 1.0, atol=1e-9)


def test_frames_pose_the_model(bundle_path):
    bundle = Bundle.read(bundle_path)
    mj_model = _model(bundle)
    frames = Frames.sample(mj_model, bundle, fps=20)
    assert frames.mocap_pos is not None
    mj_data = structs.MjData(mj_model)
    frames.pose(mj_model, mj_data, 3)
    np.testing.assert_allclose(mj_data.xpos[mj_model.body("torso").id, 0], 0.15, atol=1e-6)
    np.testing.assert_allclose(mj_data.mocap_pos[0], frames.mocap_pos[3, 0])
    np.testing.assert_allclose(mj_data.xpos[mj_model.body("target").id], frames.mocap_pos[3, 0])
