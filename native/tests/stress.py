"""Build ``pool_stress`` with ThreadSanitizer and run it.

Usage:
    python native/tests/stress.py [--source FILE] [--pool N] [--callers N] [--iterations N]
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile

import jax.ffi
import mujoco

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent


def main() -> None:
    """Compile the harness against ``--source`` and run it on the Humanoid model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=int, default=10)
    parser.add_argument("--callers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--model", default=str(ROOT / "mjnax/assets/gymnasium/humanoid.xml"))
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    package = pathlib.Path(mujoco.__file__).parent
    library = next(package.glob("libmujoco*"))
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "pool_stress"
        rpath = package
        if sys.platform == "darwin":
            framework = pathlib.Path(tmp) / "mujoco.framework/Versions/A"
            framework.mkdir(parents=True)
            (framework / library.name).symlink_to(library)
            rpath = pathlib.Path(tmp)
        command = [
            args.cxx,
            "-std=c++17",
            "-O1",
            "-g",
            "-fsanitize=thread",
            "-pthread",
            f"-I{package / 'include'}",
            f"-I{jax.ffi.include_dir()}",
            str(HERE / "pool_stress.cc"),
            str(library),
            f"-Wl,-rpath,{rpath}",
            "-o",
            str(exe),
        ]
        subprocess.run(command, check=True)
        run = [str(exe), args.model, str(args.pool), str(args.callers), str(args.iterations)]
        done = subprocess.run(
            run, capture_output=True, text=True, env={"TSAN_OPTIONS": "halt_on_error=0"}
        )
    races = done.stderr.count("WARNING: ThreadSanitizer")
    print(done.stdout.strip(), f"| exit {done.returncode} | sanitizer reports {races}")
    if done.returncode and not races:
        print(done.stderr[-3000:])
    if races:
        print(done.stderr[:6000])
    sys.exit(1 if races or done.returncode else 0)


if __name__ == "__main__":
    main()
