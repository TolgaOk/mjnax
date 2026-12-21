"""Pinned MuJoCo C libraries with their struct layouts, and mjnax's ffi library on each.

Each shipped release lives in ``mujoco-<version>/`` with the unmodified C library from an
official distribution, MuJoCo's license files, ``layout.json``, and mjnax's ffi library
compiled against the release's headers; the ffi library for the pinned ``mujoco`` bindings
sits at the top. The layout gives, for
``mjModel``, ``mjData``, and ``mjOption``, every field's byte offset, C type, and item size;
pointer fields carry their array shape as written in the release's headers, where strings
name size fields such as ``"nbody"`` and integers are resolved constants.
"""

import functools
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).parent
SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
UNBUILT = (
    "mjnax-engines is installed from source without its libraries: install its wheel from "
    "PyPI (uv applies a git checkout's workspace sources; pass --no-sources), or run "
    "engines/build.py --inplace"
)


def versions() -> tuple[str, ...]:
    """MuJoCo releases shipped in this wheel, oldest first."""
    found = [path.name.removeprefix("mujoco-") for path in ROOT.glob("mujoco-*") if path.is_dir()]
    return tuple(sorted(found, key=lambda version: tuple(map(int, version.split(".")))))


def _directory(version: str) -> pathlib.Path:
    """Directory of a shipped release.

    Raises:
        ValueError: If the release is not shipped.
    """
    path = ROOT / f"mujoco-{version}"
    if not path.is_dir():
        if not versions():
            raise ValueError(UNBUILT)
        raise ValueError(f"MuJoCo {version} is not shipped; available: {', '.join(versions())}")
    return path


@functools.cache
def layout(version: str) -> dict:
    """Struct layout of a shipped release.

    Raises:
        ValueError: If the release is not shipped.
    """
    return json.loads((_directory(version) / "layout.json").read_text())


def library(version: str) -> pathlib.Path:
    """Path of a shipped release's C library.

    Raises:
        ValueError: If the release is not shipped.
    """
    return _directory(version) / layout(version)["library"]


def ffi_library(version: str | None = None) -> pathlib.Path:
    """Path of mjnax's ffi library for a shipped release, or the bindings' MuJoCo if ``None``.

    Raises:
        ValueError: If the release is not shipped.
        FileNotFoundError: If the library is not built.
    """
    root = ROOT if version is None else _directory(version)
    path = root / f"libmjnax_ffi{SUFFIX}"
    if not path.exists():
        raise FileNotFoundError(f"{path} is not built; {UNBUILT}")
    return path
