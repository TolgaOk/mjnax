"""Tests of the visual components for human-facing renders."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _specs as specs
from mujoco import _structs as structs
from mujoco.renderer import Renderer

from mjnax.env import registry
from mjnax.env.physics import compile_model, spec_of
from mjnax.viz import Component, Floor, Horizon, Lanes, Orbit, Theme, roles, skin_roles

pytestmark = pytest.mark.skipif(
    sys.platform == "linux" and not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"),
    reason="no display: set MUJOCO_GL to egl or osmesa",
)

THEME = Theme.bundled()

SIZES = (
    "nq",
    "nv",
    "nu",
    "na",
    "nbody",
    "njnt",
    "ngeom",
    "nsite",
    "ncam",
    "nlight",
    "nmocap",
    "nsensordata",
    "ntendon",
    "nwrap",
    "neq",
)


def _model_bytes(mj_model: structs.MjModel) -> bytes:
    """Binary serialization of a model."""
    buffer = np.zeros(functions.mj_sizeModel(mj_model), np.uint8)
    functions.mj_saveModel(mj_model, None, buffer)
    return buffer.tobytes()


def _roles(name: str) -> dict[str, str]:
    """Role of every named geom of a registered environment."""
    mj_model = registry.recipe(name).mj_model
    return {mj_model.geom(i).name: role for i, role in enumerate(roles(mj_model))}


def _photo(
    mj_model: structs.MjModel,
    qpos: np.ndarray,
    camera: int | str | structs.MjvCamera = -1,
    height: int = 64,
    width: int = 64,
) -> np.ndarray:
    """One frame of a pose through a camera."""
    mj_data = structs.MjData(mj_model)
    mj_data.qpos[:] = qpos
    functions.mj_forward(mj_model, mj_data)
    with Renderer(mj_model, height=height, width=width) as renderer:
        renderer.update_scene(mj_data, camera=camera)
        return renderer.render().astype(int)


@pytest.mark.parametrize("name", registry.names())
def test_theme_model_keeps_structure_and_simulation(name):
    recipe = registry.recipe(name)
    original, look = recipe.mj_model, Theme.load().apply(recipe.mj_model)
    assert {s: getattr(look, s) for s in SIZES} == {s: getattr(original, s) for s in SIZES}
    data, look_data = structs.MjData(original), structs.MjData(look)
    rng = np.random.default_rng(0)
    for _ in range(20):
        data.ctrl[:] = look_data.ctrl[:] = rng.uniform(-1, 1, original.nu)
        functions.mj_step(original, data)
        functions.mj_step(look, look_data)
    for field in ("qpos", "qvel", "xpos", "sensordata"):
        np.testing.assert_array_equal(getattr(look_data, field), getattr(data, field))


def test_theme_does_not_modify_the_model():
    mj_model = registry.recipe("gymnasium/Hopper-v5").mj_model
    before = _model_bytes(mj_model)
    Theme.load().apply(mj_model)
    assert _model_bytes(mj_model) == before


def test_theme_needs_a_model_compiled_by_mjnax():
    with pytest.raises(ValueError, match="not compiled by mjnax"):
        Theme.load().apply(structs.MjModel.from_xml_string("<mujoco/>"))


def test_theme_replaces_the_skybox_and_assigns_role_materials():
    look = Theme.load().apply(registry.recipe("playground/FingerTurnEasy").mj_model)
    skyboxes = [
        look.texture(i).name
        for i in range(look.ntex)
        if look.tex_type[i] == enums.mjtTexture.mjTEXTURE_SKYBOX
    ]
    assert skyboxes == ["theme/skybox"]
    materials = {look.material(matid).name for matid in look.geom_matid}
    assert materials <= {f"theme/{role}" for role in ("ground", "agent", "effector", "object")}
    assert look.material(look.site_matid[look.site("target").id]).name == "theme/target"


def test_theme_copies_the_constraint_colour():
    look = Theme.load().apply(registry.recipe("playground/BallInCup").mj_model)
    np.testing.assert_allclose(look.vis.rgba.constraint, [0.38, 0.39, 0.41, 1], atol=1e-6)


def test_theme_rejects_a_theme_with_two_lights(tmp_path):
    text = THEME.read_text().replace("</worldbody>", '<light name="fill"/></worldbody>')
    theme = tmp_path / "theme.xml"
    theme.write_text(text)
    with pytest.raises(ValueError, match="2 lights"):
        Theme.load(theme)


#: An actuated arm and a free ball, each wearing a one-triangle skin.
SKINNED = """
<mujoco>
  <worldbody>
    <body name="arm"><joint name="hinge"/><geom size="0.1"/></body>
    <body name="ball" pos="1 0 0"><freejoint/><geom size="0.1"/></body>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
  <deformable>
    <skin name="sleeve" vertex="0 0 0  0.1 0 0  0 0.1 0" face="0 1 2">
      <bone body="arm" bindpos="0 0 0" bindquat="1 0 0 0" vertid="0 1 2" vertweight="1 1 1"/>
    </skin>
    <skin name="cover" vertex="1 0 0  1.1 0 0  1 0.1 0" face="0 1 2">
      <bone body="ball" bindpos="1 0 0" bindquat="1 0 0 0" vertid="0 1 2" vertweight="1 1 1"/>
    </skin>
  </deformable>
</mujoco>
"""


def test_theme_restyles_skins_by_the_trees_of_their_bones():
    mj_model = compile_model(specs.MjSpec.from_string(SKINNED))
    assert skin_roles(mj_model) == ["agent", "object"]
    themed = Theme.load().apply(mj_model)
    names = [themed.material(themed.skin_matid[k]).name for k in range(themed.nskin)]
    assert names == ["theme/agent", "theme/object"]


def test_height_fields_welded_to_the_world_are_ground():
    assert _roles("dmc/QuadrupedEscape")["terrain"] == "ground"


def test_roles_follow_structure_and_names():
    assert set(_roles("gymnasium/Hopper-v5").values()) == {"ground", "agent"}
    pusher = _roles("gymnasium/Pusher-v5")
    pusher_model = registry.recipe("gymnasium/Pusher-v5").mj_model
    bodies = {
        pusher_model.body(pusher_model.geom_bodyid[i]).name: role
        for i, role in enumerate(roles(pusher_model))
    }
    assert bodies["object"] == "object"
    assert bodies["goal"] == "target"
    assert pusher["table"] == "ground"
    assert _roles("gymnasium/Reacher-v5")["target"] == "target"
    assert _roles("playground/BallInCup")["ball"] == "object"
    finger = _roles("playground/FingerSpin")
    assert finger["cap1"] == "object"
    assert finger["fingertip"] == "effector"
    assert finger["proximal"] == "agent"
    cartpole = _roles("mjnax/CartPole-v0")
    assert cartpole["rail"] == "fixture"
    assert cartpole["cpole"] == "agent"


def test_theme_changes_how_a_model_looks():
    recipe = registry.recipe("mjnax/Pendulum-v0")
    qpos = np.zeros(recipe.mj_model.nq)
    plain = _photo(recipe.mj_model, qpos)
    look = _photo(Theme.load().apply(recipe.mj_model), qpos)
    assert not np.array_equal(look, plain)


@pytest.mark.parametrize("name", ["playground/BallInCup", "playground/WalkerWalk"])
def test_theme_lights_face_the_model_centre(name):
    look = Theme.load().apply(registry.recipe(name).mj_model)
    data = structs.MjData(look)
    functions.mj_forward(look, data)
    for light in range(look.nlight):
        offset = look.stat.center - data.light_xpos[light]
        np.testing.assert_allclose(offset, look.stat.extent * data.light_xdir[light], atol=1e-9)


def _compose(mj_model: structs.MjModel, *components: Component | None) -> structs.MjModel:
    """Apply components to a model in order."""
    for component in components:
        if component is not None:
            mj_model = component.apply(mj_model)
    return mj_model


def _scene(mj_model: structs.MjModel, *extra: Component) -> structs.MjModel:
    """The bundled theme with the horizon, the key light, and extra components."""
    theme = Theme.load()
    return _compose(mj_model, theme, Horizon(), theme.light, *extra)


@pytest.mark.parametrize("name", ["gymnasium/Ant-v5", "gymnasium/InvertedPendulum-v5"])
def test_components_leave_their_input_as_it_is(name):
    theme = Theme.load()
    assert theme.light is not None
    mj_model = registry.recipe(name).mj_model
    restyled = theme.apply(mj_model)
    floored = Floor().apply(restyled)
    components = (Horizon(), Floor(), theme.light, Lanes(start=-1.0, stop=1.0))
    givens = (restyled, restyled, restyled, floored)
    for component, given in zip(components, givens, strict=True):
        before = spec_of(given).to_xml()
        result = component.apply(given)
        assert result is not given
        assert spec_of(result) is not None
        assert spec_of(given).to_xml() == before
    assert spec_of(mj_model).to_xml() != spec_of(restyled).to_xml()


def test_floor_adds_a_plane_to_any_model():
    bare = registry.recipe("gymnasium/InvertedPendulum-v5").mj_model
    qpos = np.zeros(bare.nq)
    floored, plain = _compose(bare, Theme.load(), Floor()), _compose(bare, Theme.load())
    assert floored.ngeom == plain.ngeom + 1
    assert not np.array_equal(_photo(floored, qpos), _photo(plain, qpos))
    cheetah = registry.recipe("gymnasium/HalfCheetah-v5").mj_model
    assert _compose(cheetah, Theme.load(), Floor()).ngeom == cheetah.ngeom + 1


def test_floor_takes_a_given_height():
    bare = registry.recipe("gymnasium/InvertedPendulum-v5").mj_model
    low = _compose(bare, Theme.load(), Floor(height=-0.5))
    floor = np.flatnonzero(low.geom_type == enums.mjtGeom.mjGEOM_PLANE)
    assert len(floor) == 1
    assert low.geom_pos[floor[0], 2] == -0.5


def test_horizon_draws_the_ground_to_the_horizon():
    mj_model = registry.recipe("gymnasium/HalfCheetah-v5").mj_model
    qpos = np.zeros(mj_model.nq)
    qpos[0] = 90.0
    wide, bare = _compose(mj_model, Theme.load(), Horizon()), _compose(mj_model, Theme.load())
    near = _photo(wide, np.zeros(mj_model.nq), 0, 32, 48)
    far = _photo(wide, qpos, 0, 32, 48)
    np.testing.assert_allclose(far[-4:], near[-4:], atol=2)
    edge = _photo(bare, qpos, 0, 32, 48)
    assert np.abs(edge[-4:] - near[-4:]).max() > 2


def test_key_light_adds_a_light_to_any_model():
    theme = Theme.load()
    assert theme.light is not None
    bare = registry.recipe("gymnasium/InvertedPendulum-v5").mj_model
    look = _compose(bare, theme, theme.light)
    assert bare.nlight == 0 and look.nlight == 1
    assert look.light_castshadow[0]
    theme_headlight = specs.MjSpec.from_file(str(THEME)).visual.headlight.diffuse
    np.testing.assert_allclose(look.vis.headlight.diffuse, theme_headlight, atol=1e-6)
    walker = registry.recipe("playground/WalkerWalk").mj_model
    assert _compose(walker, theme, theme.light).nlight == walker.nlight + 1


def test_key_light_of_a_custom_theme(tmp_path):
    text = THEME.read_text().replace('diffuse="0.6 0.6 0.6"', 'diffuse="0.3 0.2 0.1"')
    assert text != THEME.read_text()
    path = tmp_path / "theme.xml"
    path.write_text(text)
    theme = Theme.load(path)
    look = _compose(registry.recipe("gymnasium/InvertedPendulum-v5").mj_model, theme, theme.light)
    np.testing.assert_allclose(look.light_diffuse[0], (0.3, 0.2, 0.1))


@pytest.mark.parametrize("name", registry.names())
def test_scene_is_posed_by_the_original_states(name):
    mj_model = registry.recipe(name).mj_model
    look = _scene(mj_model, Floor(), Lanes(start=-2.0, stop=2.0))
    for size in ("nq", "nv", "nbody", "njnt", "nmocap", "ncam"):
        assert getattr(look, size) == getattr(mj_model, size)
    rng = np.random.default_rng(0)
    data, look_data = structs.MjData(mj_model), structs.MjData(look)
    data.qpos[:] = look_data.qpos[:] = mj_model.qpos0 + rng.normal(0, 0.1, mj_model.nq)
    functions.mj_forward(mj_model, data)
    functions.mj_forward(look, look_data)
    np.testing.assert_allclose(look_data.xpos, data.xpos, atol=1e-12)
    np.testing.assert_allclose(look.stat.extent, mj_model.stat.extent)


def test_lanes_draw_dashes_on_the_ground():
    mj_model = registry.recipe("gymnasium/Ant-v5").mj_model
    qpos = mj_model.qpos0
    lanes = Lanes(start=-3.0, stop=3.0)
    marked, plain = _scene(mj_model, lanes), _scene(mj_model)
    assert marked.ngeom == plain.ngeom + len(lanes.dashes())
    assert not np.array_equal(_photo(marked, qpos, -1, 48, 64), _photo(plain, qpos, -1, 48, 64))
    raised = _scene(mj_model, Lanes(start=-3.0, stop=3.0, height=0.5))
    first = int(np.flatnonzero(marked.geom_matid == marked.material("theme/lane").id)[0])
    assert raised.geom_pos[first, 2] - marked.geom_pos[first, 2] == pytest.approx(0.5)


def test_lanes_fit_follows_a_straight_path():
    t = np.linspace(0.0, 10.0, 50)
    xy = np.stack([3.0 + t * np.cos(0.4), -2.0 + t * np.sin(0.4)], 1)
    lanes = Lanes.fit(xy, width=1.5, margin=2.0)
    assert lanes.width == 1.5
    np.testing.assert_allclose(lanes.heading, 0.4, atol=1e-9)
    offset = np.asarray(lanes.origin) - np.array([3.0, -2.0])
    np.testing.assert_allclose(np.cos(0.4) * offset[1] - np.sin(0.4) * offset[0], 0.0, atol=1e-9)
    np.testing.assert_allclose((lanes.start, lanes.stop), (-7.0, 7.0), atol=1e-9)


def test_lanes_fit_keeps_a_given_heading():
    xy = np.array([[0.0, 1.0], [1.0, 1.4], [2.0, 0.6]])
    lanes = Lanes.fit(xy, heading=0.0)
    assert lanes.heading == 0.0
    np.testing.assert_allclose(lanes.origin, (1.0, 1.0))


def test_lanes_place_dashes_either_side_of_the_path():
    lanes = Lanes(width=2.0, heading=np.pi / 2, start=-3.0, stop=3.0, dash=1.0, gap=0.5)
    dashes = lanes.dashes()
    np.testing.assert_allclose(dashes[0::2, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(dashes[1::2, 0], -1.0, atol=1e-12)
    np.testing.assert_allclose(np.diff(dashes[0::2, 1]), 1.5)
    assert dashes[:, 1].min() >= -3.0 - 1.5 and dashes[:, 1].max() <= 3.0 + 1.5


def test_themes_take_their_prefix():
    look = Theme.load(prefix="look/").apply(registry.recipe("gymnasium/Hopper-v5").mj_model)
    names = {look.material(matid).name for matid in look.geom_matid}
    assert names == {"look/ground", "look/agent"}


@pytest.mark.parametrize("target", [(0.1, -0.2, 0.3), "torso"])
def test_orbit_sees_what_mujocos_camera_sees(target):
    mj_model = registry.recipe("gymnasium/Ant-v5").mj_model
    orbit = Orbit(
        target, distance=3.0, azimuth=60.0, elevation=-30.0, fovy=mj_model.vis.global_.fovy
    )
    look = orbit.apply(mj_model)
    camera = structs.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.0, 60.0, -30.0
    if isinstance(target, str):
        camera.type = enums.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = look.body(target).id
    else:
        camera.type = enums.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = target
    qpos = mj_model.qpos0.copy()
    qpos[:2] = (1.5, -0.5)
    assert np.abs(_photo(look, qpos, "view") - _photo(look, qpos, camera)).mean() < 0.5


def test_orbit_keeps_the_names_of_cameras():
    mj_model = registry.recipe("gymnasium/Humanoid-v5").mj_model
    look = Orbit("torso", name="side").apply(mj_model)
    assert look.ncam == mj_model.ncam + 1
    names = [mj_model.camera(i).name for i in range(mj_model.ncam)]
    assert [
        name for name in (look.camera(i).name for i in range(look.ncam)) if name != "side"
    ] == names
    assert look.cam_fovy[look.camera("side").id] == 45.0
