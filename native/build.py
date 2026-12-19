"""Compile the mjnax-native library for this platform.

The library is compiled against the headers of the installed ``mujoco`` package and the
XLA FFI headers of the installed ``jaxlib``, and placed next to ``mjnax_native``.

Usage:
    python build.py [--cxx COMPILER]
"""

import argparse
import pathlib
import subprocess
import sys

import jax.ffi
import mujoco

HERE = pathlib.Path(__file__).parent
SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")


def main() -> None:
    """Compile ``src/mjnax_native.cc`` into ``mjnax_native/libmjnax_native``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    out = HERE / "mjnax_native" / f"libmjnax_native{SUFFIX}"
    include = pathlib.Path(mujoco.__file__).parent / "include"
    command = [
        args.cxx,
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        "-pthread",
        f"-I{include}",
        f"-I{jax.ffi.include_dir()}",
        str(HERE / "src" / "mjnax_native.cc"),
        "-o",
        str(out),
    ]
    if sys.platform == "darwin":
        command[1:1] = ["-mmacosx-version-min=11.0"]
    subprocess.run(command, check=True)
    print(out)


if __name__ == "__main__":
    main()
