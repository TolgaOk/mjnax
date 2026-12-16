"""Tests of encoders and of videos drawn by pages in headless Chrome."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import write_bundle
from mjnax_render import Browser, Bundle, Gif, Look, Mp4, Scene, Video, frames, page

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
needs_gifsicle = pytest.mark.skipif(shutil.which("gifsicle") is None, reason="needs gifsicle")


def _decode(path: Path, width: int, height: int) -> np.ndarray:
    """The RGB frames of a video."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pixels = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(pixels, np.uint8).reshape(-1, height, width, 3)


@pytest.fixture(scope="module")
def chrome():
    try:
        with Browser().open() as browser:
            yield browser
    except Exception as error:
        pytest.skip(f"needs Chrome for Playwright: {error}")


@needs_ffmpeg
def test_mp4_keeps_every_frame(tmp_path):
    shots = np.random.default_rng(0).integers(0, 255, (5, 32, 48, 3), dtype=np.uint8)
    with Mp4(crf=0).open(tmp_path / "clip.mp4", 48, 32, fps=60) as write:
        for frame in shots:
            write(frame)
    assert _decode(tmp_path / "clip.mp4", 48, 32).shape == (5, 32, 48, 3)


@needs_ffmpeg
def test_gif_holds_colours_through_small_changes(tmp_path):
    rng = np.random.default_rng(0)
    base = np.full((32, 48, 3), (60, 90, 120), np.uint8)
    base[:, 24:] = (180, 150, 100)
    noisy = (base + rng.integers(-2, 3, base.shape)).astype(np.uint8)
    moved = noisy.copy()
    moved[8:16, 8:16] += 40
    with Gif(lossy=None).open(tmp_path / "clip.gif", 48, 32, fps=50) as write:
        for frame in (base, noisy, moved):
            write(frame)
    first, second, third = _decode(tmp_path / "clip.gif", 48, 32).astype(int)
    assert np.array_equal(first, second)
    changed = np.abs(third - second).max(axis=2) > 0
    assert changed[8:16, 8:16].all() and changed.sum() == 64


@needs_ffmpeg
def test_gif_keeps_the_colours_of_its_last_frame(tmp_path):
    grey = np.full((32, 32, 3), 128, np.uint8)
    red = grey.copy()
    red[8:24, 8:24] = (220, 30, 30)
    with Gif(hold=0, lossy=None).open(tmp_path / "clip.gif", 32, 32, fps=50) as write:
        for frame in (grey, grey, red):
            write(frame)
    last = _decode(tmp_path / "clip.gif", 32, 32)[-1].astype(int)
    assert np.abs(last[16, 16] - (220, 30, 30)).max() < 12


def test_frames_come_from_the_page_without_controls(chrome, bundle_path):
    scene = Scene.of(Bundle.read(bundle_path), fps=20)
    shots = list(frames(chrome, page(scene, controls=False), 64, 48))
    assert len(shots) == 11 and shots[0].shape == (48, 64, 3)
    assert np.abs(shots[0].astype(int) - shots[-1]).max() > 50
    again = next(frames(chrome, page(scene, controls=False), 64, 48))
    np.testing.assert_array_equal(again, shots[0])


@needs_ffmpeg
def test_video_draws_the_label_unless_the_look_hides_it(chrome, bundle_path, tmp_path):
    hidden = tmp_path / "look.json"
    hidden.write_text(json.dumps({"label": False}))
    scene = Scene.of(Bundle.read(bundle_path), fps=20)
    labelled = next(frames(chrome, page(scene, controls=False), 160, 120))
    plain = next(frames(chrome, page(scene, Look.read(hidden), controls=False), 160, 120))
    corner = (slice(100, 117), slice(3, 50))
    assert np.abs(labelled[corner].astype(int) - plain[corner]).mean() > 10
    assert np.array_equal(labelled[:60], plain[:60])


@needs_ffmpeg
@needs_gifsicle
def test_video_writes_a_file_per_bundle(chrome, bundle_path, tmp_path, monkeypatch):
    other = write_bundle(tmp_path / "other", label=None)
    gifs = Video((bundle_path, other), out=tmp_path / "gifs", width=64, height=48, fps=20)
    paths = gifs.render(chrome)
    assert [path.name for path in paths] == ["clip.gif", "other.gif"]
    assert _decode(paths[0], 64, 48).shape[1:] == (48, 64, 3)
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    mp4s = Video((bundle_path,), tmp_path, Mp4(), width=64, height=48, fps=20, open=True)
    (mp4,) = mp4s.render(chrome)
    assert opened == [mp4.resolve().as_uri()]
    assert _decode(mp4, 64, 48).shape == (11, 48, 64, 3)
