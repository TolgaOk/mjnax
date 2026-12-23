"""Tests of the installed mjnax-engines wheel.

The layout tests compare every numeric field read through ``ctypes`` with the official
``mujoco`` bindings of the same release, and run only when that release is installed.
"""

import ctypes
import importlib
import importlib.util
import os
import pathlib
import platform
import re
import sys

import mjnax_engines
import numpy as np
import pytest

LEGACY = {("linux", "x86_64"), ("win32", "AMD64")}
SHIPPED = (
    ("2.1.0", "2.3.7", "3.1.6", "3.2.3")
    if (sys.platform, platform.machine()) in LEGACY
    else ("2.3.7", "3.1.6", "3.2.3")
)
XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="torso" pos="0 0 1">
      <freejoint/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/>
      <site name="tip" pos="0.3 0 0"/>
      <body name="arm" pos="0.3 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0" limited="true" range="-1 1"/>
        <geom type="cylinder" fromto="0 0 0 0 0 -0.4" size="0.04"/>
        <body name="hand" pos="0 0 -0.4">
          <joint name="slide" type="slide" axis="1 0 0" limited="true" range="-0.1 0.1"/>
          <geom type="box" size="0.05 0.05 0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="couple"><joint joint="hinge" coef="1"/><joint joint="slide" coef="-1"/></fixed>
  </tendon>
  <actuator>
    <motor joint="hinge" gear="10" ctrllimited="true" ctrlrange="-1 1"/>
    <position joint="slide" kp="50"/>
  </actuator>
  <sensor>
    <framepos objtype="site" objname="tip"/>
    <tendonpos tendon="couple"/>
  </sensor>
</mujoco>
"""
SPARSE = {
    "efc_J_rownnz",
    "efc_J_rowadr",
    "efc_J_rowsuper",
    "efc_J_colind",
    "efc_JT_rownnz",
    "efc_JT_rowadr",
    "efc_JT_rowsuper",
    "efc_JT_colind",
    "efc_JT",
}
DTYPES = {
    "mjtNum": np.float64,
    "int": np.int32,
    "float": np.float32,
    "mjtByte": np.uint8,
    "char": np.uint8,
}


class Engine:
    """A model and data of a shipped release, read through ctypes and the layout."""

    def __init__(self, version: str, path: str):
        mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_DEEPBIND", 0)
        self.lib = lib = ctypes.CDLL(str(mjnax_engines.library(version)), mode=mode)
        self.layout = mjnax_engines.layout(version)["structs"]
        pointer = ctypes.c_void_p
        lib.mj_loadXML.restype, lib.mj_loadXML.argtypes = (
            pointer,
            [ctypes.c_char_p, pointer, ctypes.c_char_p, ctypes.c_int],
        )
        lib.mj_makeData.restype, lib.mj_makeData.argtypes = pointer, [pointer]
        for name in ("mj_step", "mj_forward"):
            getattr(lib, name).restype, getattr(lib, name).argtypes = None, [pointer, pointer]
        error = ctypes.create_string_buffer(1000)
        self.model = lib.mj_loadXML(path.encode(), None, error, 1000)
        assert self.model, error.value.decode()
        self.data = lib.mj_makeData(self.model)

    def scalar(self, struct: str, base: int, name: str) -> np.ndarray:
        """A fixed-size field as a numpy view."""
        field = self.layout[struct]["fields"][name]
        dtype = np.dtype(DTYPES[field["type"]])
        array = (ctypes.c_char * (field["itemsize"] * field["count"])).from_address(
            base + field["offset"]
        )
        return np.frombuffer(array, dtype)

    def size(self, expression: str | int) -> int:
        """Value of a shape expression over the model and data size fields."""
        if isinstance(expression, int):
            return expression
        words = {
            word: int(
                self.scalar(
                    "mjData" if word in self.layout["mjData"]["fields"] else "mjModel",
                    self.data if word in self.layout["mjData"]["fields"] else self.model,
                    word,
                )[0]
            )
            for word in re.findall(r"[A-Za-z_]\w*", expression)
        }
        return int(eval(expression, {"__builtins__": {}}, words))

    def array(self, struct: str, base: int, name: str) -> np.ndarray | None:
        """A pointer field as a numpy view, or None if it is not numeric, has no shape, or is unallocated."""
        field = self.layout[struct]["fields"][name]
        if field["type"] not in DTYPES or field["shape"] is None:
            return None
        shape = [self.size(part) for part in field["shape"]]
        shape = shape[:1] if shape[1] == 1 else shape
        count = int(np.prod(shape))
        if count == 0:
            return np.zeros(shape, DTYPES[field["type"]])
        address = ctypes.c_void_p.from_address(base + field["offset"]).value
        if address is None:
            return None
        array = (ctypes.c_char * (count * field["itemsize"])).from_address(address)
        return np.frombuffer(array, DTYPES[field["type"]]).reshape(shape)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory) -> str:
    """Path of the test model."""
    path = tmp_path_factory.mktemp("model") / "model.xml"
    path.write_text(XML)
    return str(path)


def test_versions_are_shipped():
    """The releases pinned for this platform ship with a library and a layout of their version."""
    assert mjnax_engines.versions() == SHIPPED
    for version in mjnax_engines.versions():
        assert mjnax_engines.library(version).is_file()
        assert mjnax_engines.layout(version)["version"] == version


def test_a_source_install_without_libraries_says_how_to_get_them(tmp_path):
    package = tmp_path / "mjnax_engines"
    package.mkdir()
    (package / "__init__.py").write_text(pathlib.Path(mjnax_engines.__file__).read_text())
    spec = importlib.util.spec_from_file_location("bare_engines", package / "__init__.py")
    assert spec is not None and spec.loader is not None
    bare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bare)
    assert bare.versions() == ()
    with pytest.raises(ValueError, match="PyPI"):
        bare.library("3.1.6")
    with pytest.raises(FileNotFoundError, match="PyPI"):
        bare.ffi_library()


def test_ffi_libraries_are_shipped():
    """mjnax's ffi library ships for the installed bindings and beside every release."""
    assert mjnax_engines.ffi_library().is_file()
    for version in mjnax_engines.versions():
        assert mjnax_engines.ffi_library(version).parent == mjnax_engines.library(version).parent


def test_unknown_version_raises():
    """A release that is not shipped is rejected with the available ones."""
    with pytest.raises(ValueError, match=f"available: {', '.join(SHIPPED)}"):
        mjnax_engines.library("2.0.0")


@pytest.mark.parametrize("version", SHIPPED)
def test_release_steps(version, model_path):
    """A release loads, reports its version, and advances time by its timestep."""
    engine = Engine(version, model_path)
    engine.lib.mj_version.restype = ctypes.c_int
    assert engine.lib.mj_version() == mjnax_engines.layout(version)["mj_version"]
    option = engine.model + engine.layout["mjModel"]["fields"]["opt"]["offset"]
    assert engine.scalar("mjOption", option, "timestep")[0] == 0.005
    for _ in range(10):
        engine.lib.mj_step(engine.model, engine.data)
    assert engine.scalar("mjData", engine.data, "time")[0] == pytest.approx(0.05)


def test_releases_load_side_by_side(model_path):
    """All releases load into one process with separate state, and installed bindings still load."""
    first, *others = [Engine(version, model_path) for version in SHIPPED]
    if importlib.util.find_spec("mujoco") is not None:
        structs = importlib.import_module("mujoco._structs")
        functions = importlib.import_module("mujoco._functions")
        model = structs.MjModel.from_xml_path(model_path)
        functions.mj_step(model, structs.MjData(model))
    first.lib.mj_step(first.model, first.data)
    assert first.scalar("mjData", first.data, "time")[0] == 0.005
    for other in others:
        assert other.scalar("mjData", other.data, "time")[0] == 0.0


def _bindings(version: str):
    """The official bindings, if the installed release is ``version``."""
    mujoco = pytest.importorskip("mujoco")
    if mujoco.__version__ != version:
        pytest.skip(f"needs mujoco=={version} installed, found {mujoco.__version__}")
    return mujoco


@pytest.mark.skipif(
    sys.version_info >= (3, 13), reason="the pinned releases have no bindings for 3.13+"
)
@pytest.mark.parametrize("version", ["2.3.7", "3.1.6", "3.2.3"])
def test_layout_matches_bindings(version, model_path):
    """Every numeric field read through the layout equals the official bindings, bit for bit.

    The index arrays of the sparse constraint Jacobian are skipped: this model's Jacobian is
    dense, so MuJoCo leaves them unwritten.
    """
    mujoco = _bindings(version)
    engine = Engine(version, model_path)
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    nu = int(engine.scalar("mjModel", engine.model, "nu")[0])
    controls = engine.array("mjData", engine.data, "ctrl")
    assert controls is not None
    for _ in range(50):
        ctrl = rng.uniform(-1, 1, nu)
        controls[:] = ctrl
        data.ctrl[:] = ctrl
        engine.lib.mj_step(engine.model, engine.data)
        mujoco.mj_step(model, data)
    option = engine.model + engine.layout["mjModel"]["fields"]["opt"]["offset"]
    checked, mismatched = 0, []
    for struct, base, reference in (
        ("mjModel", engine.model, model),
        ("mjData", engine.data, data),
        ("mjOption", option, model.opt),
    ):
        for name, field in engine.layout[struct]["fields"].items():
            if not hasattr(reference, name) or field["type"] not in DTYPES or name in SPARSE:
                continue
            pointer = field["pointer"]
            ours = (
                engine.array(struct, base, name) if pointer else engine.scalar(struct, base, name)
            )
            if ours is None:
                continue
            theirs = np.asarray(getattr(reference, name))
            if theirs.dtype.kind not in "iuf":
                continue
            same = ours.size == theirs.size and np.array_equal(
                ours.ravel(), theirs.ravel().astype(ours.dtype)
            )
            mismatched += [] if same else [f"{struct}.{name}"]
            checked += 1
    assert not mismatched
    assert checked > 300
