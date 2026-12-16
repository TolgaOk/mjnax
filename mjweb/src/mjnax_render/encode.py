"""Encoders that write frames to video files with ffmpeg."""

from __future__ import annotations

import contextlib
import dataclasses
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np

type Write = Callable[[np.ndarray], None]


class Encoder(Protocol):
    """A video format."""

    @property
    def suffix(self) -> str:
        """Suffix of the format's files, such as ``.mp4``."""
        ...

    def open(
        self, path: Path, width: int, height: int, fps: float
    ) -> contextlib.AbstractContextManager[Write]:
        """Write RGB frames of ``height`` by ``width`` to a file, finished when the context ends."""
        ...


@contextlib.contextmanager
def _ffmpeg(
    ffmpeg: str, path: Path, width: int, height: int, fps: float, args: list[str]
) -> Iterator[Write]:
    """Pipe raw RGB frames to ffmpeg, which encodes them with ``args`` into ``path``.

    Raises:
        subprocess.CalledProcessError: If ffmpeg fails.
    """
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-", *args, str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    pipe = process.stdin
    assert pipe is not None

    def write(frame: np.ndarray) -> None:
        pipe.write(np.ascontiguousarray(frame, np.uint8).tobytes())

    try:
        yield write
    finally:
        pipe.close()
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


@dataclasses.dataclass(frozen=True)
class Mp4:
    """H.264 in MP4, which browsers and players show; sizes must be even.

    Attributes:
        crf: Constant rate factor of x264: lower is better and larger.
        preset: Preset of x264: slower is smaller at the same quality.
        ffmpeg: The ffmpeg program.
    """

    suffix: ClassVar[str] = ".mp4"

    crf: int = 18
    preset: str = "slow"
    ffmpeg: str = "ffmpeg"

    def open(
        self, path: Path, width: int, height: int, fps: float
    ) -> contextlib.AbstractContextManager[Write]:
        """Write frames as H.264 with 4:2:0 colour, ready to stream."""
        args = ["-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf)]
        args += ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        return _ffmpeg(self.ffmpeg, path, width, height, fps, args)


@dataclasses.dataclass(frozen=True)
class Gif:
    """A looping GIF with one palette for the whole clip, shrunk by gifsicle.

    GIFs store what changes from frame to frame, so a pixel that changes by no more than
    ``hold`` keeps its colour: faint noise would otherwise change most pixels of every frame
    and make the GIF several times larger. Browsers play at most 50 frames per second.

    Attributes:
        hold: Largest change of a channel that keeps a pixel's colour; 0 keeps every change.
        lossy: Lossiness of gifsicle's compression, or ``None`` to keep ffmpeg's GIF.
        ffmpeg: The ffmpeg program.
        gifsicle: The gifsicle program.
    """

    suffix: ClassVar[str] = ".gif"

    hold: int = 3
    lossy: int | None = 80
    ffmpeg: str = "ffmpeg"
    gifsicle: str = "gifsicle"

    @contextlib.contextmanager
    def open(self, path: Path, width: int, height: int, fps: float) -> Iterator[Write]:
        """Write frames with one palette for all their colours, without dithering."""
        palette = "split[a][b];[a]palettegen[p];"
        palette += "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        shown = np.zeros((height, width, 3), np.int16)
        with _ffmpeg(self.ffmpeg, path, width, height, fps, ["-vf", palette, "-loop", "0"]) as w:

            def write(frame: np.ndarray) -> None:
                change = np.abs(frame - shown).max(axis=2, keepdims=True) > self.hold
                np.copyto(shown, frame, where=change)
                w(shown)

            yield write
        if self.lossy is not None:
            command = [self.gifsicle, "--batch", "-O3", f"--lossy={self.lossy}", str(path)]
            subprocess.run(command, check=True)
