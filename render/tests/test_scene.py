"""Tests of describing a bundle's scene for a viewer."""

import base64
import io

import numpy as np
import pytest
from mjnax_render import Bundle, Frames, Scene
from mujoco import _functions as functions
from mujoco import _structs as structs
from PIL import Image


@pytest.fixture
def bundle(bundle_path) -> Bundle:
    return Bundle.read(bundle_path)


@pytest.fixture
def scene(bundle) -> Scene:
    return Scene.of(bundle, fps=20)


def _item(scene: Scene, name: str):
    return next(item for item in scene.items if item.name == name)


def _world(pose: np.ndarray, pos, quat) -> tuple[np.ndarray, np.ndarray]:
    """Position and rotation matrix of a frame given in a body's frame."""
    where, turn, mat = np.zeros(3), np.zeros(4), np.zeros(9)
    functions.mju_rotVecQuat(where, np.array(pos), pose[3:])
    functions.mju_mulQuat(turn, pose[3:], np.array(quat))
    functions.mju_quat2Mat(mat, turn)
    return pose[:3] + where, mat


def test_scene_keeps_what_mujoco_draws(scene):
    assert sorted(item.name for item in scene.items) == [
        "bone",
        "chest",
        "floor",
        "goal",
        "hand",
        "tip",
    ]
    assert {item.name: item.shape for item in scene.items}["hand"] == "mesh"


def test_scene_knows_which_bodies_move(scene):
    assert scene.bodies == ("world", "torso", "arm", "target")
    np.testing.assert_array_equal(scene.moving, [False, True, True, True])
    assert len(scene.time) == len(scene.pose) == len(scene.camera) == len(scene.focus) == 11


def test_items_sit_where_mujoco_draws_them(bundle, scene):
    mj_model = bundle.spec().compile()
    mj_data = structs.MjData(mj_model)
    frames = Frames.sample(mj_model, bundle, fps=20)
    for frame in (0, 7):
        frames.pose(mj_model, mj_data, frame)
        for name, kind in [("chest", "geom"), ("hand", "geom"), ("goal", "geom"), ("tip", "site")]:
            item = _item(scene, name)
            pos, mat = _world(scene.pose[frame, item.body], item.pos, item.quat)
            drawn = getattr(mj_data, kind)(name)
            np.testing.assert_allclose(pos, drawn.xpos, atol=1e-9)
            np.testing.assert_allclose(mat, drawn.xmat, atol=1e-9)


def test_camera_is_the_bundle_camera(bundle, scene):
    mj_model = bundle.spec().compile()
    mj_data = structs.MjData(mj_model)
    Frames.sample(mj_model, bundle, fps=20).pose(mj_model, mj_data, 4)
    mat = np.zeros(9)
    functions.mju_quat2Mat(mat, scene.camera[4, 3:])
    np.testing.assert_allclose(scene.camera[4, :3], mj_data.camera("view").xpos)
    np.testing.assert_allclose(mat, mj_data.camera("view").xmat, atol=1e-9)
    assert scene.fovy == 45.0


def test_reach_holds_the_moving_items(scene):
    for frame in range(len(scene.time)):
        for item in scene.items:
            if scene.moving[item.body]:
                pos, _ = _world(scene.pose[frame, item.body], item.pos, item.quat)
                assert np.linalg.norm(pos - scene.focus[frame]) < scene.reach


def test_meshes_keep_their_triangles(bundle, scene):
    mj_model = bundle.spec().compile()
    mesh = scene.meshes[_item(scene, "hand").mesh]
    corners = mj_model.mesh_vert[mj_model.mesh_face[: mj_model.mesh_facenum[0]]]
    drawn = mesh.position[mesh.index]
    np.testing.assert_allclose(
        sorted(map(tuple, corners.reshape(-1, 9).round(6))),
        sorted(map(tuple, drawn.reshape(-1, 9).round(6))),
    )
    assert mesh.uv is not None and mesh.uv.shape == (len(mesh.position), 2)
    assert mesh.normal.shape == mesh.position.shape


def test_colours_and_textures_follow_mujoco(scene):
    floor, hand, goal = _item(scene, "floor"), _item(scene, "hand"), _item(scene, "goal")
    assert hand.rgba == pytest.approx((1, 0.9, 0.8, 1))
    assert goal.rgba == pytest.approx((0.3, 0.7, 0.5, 1))
    assert floor.texture is not None and floor.texture == hand.texture
    assert goal.texture is None
    assert floor.repeat == (2.0, 2.0)
    assert scene.textures[floor.texture].shape == (64, 64, 3)


def test_scene_has_the_sky_haze_and_ground(scene):
    np.testing.assert_allclose(scene.sky, [(0.9, 0.9, 0.9), (0.7, 0.7, 0.7)], rtol=1e-6)
    assert scene.haze == pytest.approx((0.6, 0.7, 0.8))
    assert scene.ground == pytest.approx((0.4, 0.4, 0.4), abs=0.02)


def test_packing_keeps_the_arrays(scene):
    description, data = scene.pack()

    def read(ref):
        count = int(np.prod(ref["shape"]))
        return np.frombuffer(data, ref["dtype"], count, ref["offset"]).reshape(ref["shape"])

    assert all(ref["offset"] % 4 == 0 for ref in [description["motion"], description["camera"]])
    np.testing.assert_allclose(read(description["motion"]), scene.pose[:, 1:], atol=1e-6)
    np.testing.assert_allclose(read(description["camera"]), scene.camera, atol=1e-6)
    assert description["bodies"][0]["pose"] == scene.pose[0, 0].tolist()
    assert description["bodies"][1]["pose"] is None
    packed, mesh = description["meshes"][0], scene.meshes[0]
    low, high = np.array(packed["low"]), np.array(packed["high"])
    position = low + read(packed["position"]) / 65535 * (high - low)
    np.testing.assert_allclose(position, mesh.position, atol=(high - low).max() / 65535)
    np.testing.assert_array_equal(read(packed["index"]), mesh.index)
    header, encoded = description["textures"][0].split(",")
    assert header == "data:image/webp;base64"
    assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (64, 64)
    assert description["fps"] == pytest.approx(20)


def test_tendons_run_between_their_sites(bundle, scene):
    mj_model = bundle.spec().compile()
    mj_data = structs.MjData(mj_model)
    frames = Frames.sample(mj_model, bundle, fps=20)
    (leash,) = scene.tendons
    assert (leash.name, leash.width, leash.count) == ("leash", 0.01, 1)
    assert leash.rgba == pytest.approx((0.9, 0.9, 0.2, 1))
    for frame in (0, 6):
        frames.pose(mj_model, mj_data, frame)
        np.testing.assert_allclose(scene.paths[frame, leash.start, 0], mj_data.site("hidden").xpos)
        np.testing.assert_allclose(scene.paths[frame, leash.start, 1], mj_data.site("tip").xpos)
