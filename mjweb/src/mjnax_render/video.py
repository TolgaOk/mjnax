"""Videos of bundles, drawn frame by frame by their web pages in headless Chrome."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import tempfile
import time
import webbrowser
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import tyro
from playwright.sync_api import Browser as Chrome
from playwright.sync_api import Page, sync_playwright

from mjnax_render.bundle import Bundle
from mjnax_render.encode import Gif, Mp4
from mjnax_render.html import Look, page
from mjnax_render.scene import Scene


@dataclasses.dataclass(frozen=True)
class Browser:
    """Headless Chrome, driven by Playwright, to draw pages in.

    Attributes:
        channel: ``chrome`` for the installed Google Chrome, or ``None`` for Playwright's
            Chromium, installed with ``playwright install chromium``.
        args: Extra command-line switches of the browser.
    """

    channel: str | None = "chrome"
    args: tuple[str, ...] = ()

    @contextlib.contextmanager
    def open(self) -> Iterator[Chrome]:
        """The running browser, closed when the context ends."""
        with sync_playwright() as playwright:
            chrome = playwright.chromium.launch(channel=self.channel, args=list(self.args))
            try:
                yield chrome
            finally:
                chrome.close()


@contextlib.contextmanager
def _loaded(chrome: Chrome, text: str, width: int, height: int, scale: int) -> Iterator[Page]:
    """A page of ``text``, ready to capture frames of ``height`` by ``width``.

    Raises:
        RuntimeError: If the page reports errors.
    """
    errors: list[str] = []
    tab = chrome.new_page(viewport={"width": width, "height": height})
    tab.on("pageerror", lambda error: errors.append(str(error)))
    tab.on("console", lambda line: errors.append(line.text) if line.type == "error" else None)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "page.html"
        path.write_text(text)
        try:
            tab.goto(path.as_uri())
            tab.wait_for_function("window.viewer?.ready === true")
            tab.evaluate("([w, h, s]) => viewer.capture(w, h, s)", [width, height, scale])
            if errors:
                raise RuntimeError("the page failed: " + "; ".join(errors))
            yield tab
        finally:
            tab.close()


def frames(
    chrome: Chrome, text: str, width: int, height: int, scale: int = 2
) -> Iterator[np.ndarray]:
    """The frames of a page without controls, as RGB arrays of ``height`` by ``width``.

    Args:
        chrome: The browser to draw in.
        text: The page, from ``page(..., controls=False)``.
        width: Width of the frames, in pixels.
        height: Height of the frames, in pixels.
        scale: Frames are drawn this many times larger, then shrunk, to smooth edges.
    """
    with _loaded(chrome, text, width, height, scale) as tab:
        for frame in range(tab.evaluate("viewer.frames")):
            data = base64.b64decode(tab.evaluate("i => viewer.frame(i)", frame))
            yield np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3]


@dataclasses.dataclass(frozen=True)
class Video:
    """Render each bundle's motion to a video, drawn by its web page without the controls.

    Videos look like the pages: ``--look`` takes a look saved from a page's panel.

    Attributes:
        bundles: Bundle directories.
        out: Directory for the videos, named after the bundles.
        encoder: Format of the videos.
        width: Width of the videos, in pixels; even for MP4.
        height: Height of the videos, in pixels; even for MP4.
        fps: Frames per second; GIFs play at most 50 in browsers.
        look: JSON file of the look to draw with, as saved from a page.
        scale: Frames are drawn this many times larger, then shrunk, to smooth edges.
        browser: The browser that draws the frames.
        texture_size: Largest side of a texture, in pixels.
        open: Whether to open each video in the default browser once it is written.
    """

    bundles: tyro.conf.Positional[tuple[Path, ...]]
    out: Path = Path("videos")
    encoder: tyro.conf.AvoidSubcommands[Gif | Mp4] = Gif()
    width: int = 320
    height: int = 320
    fps: float = 50.0
    look: Path | None = None
    scale: int = 2
    browser: Browser = Browser()
    texture_size: int = 1024
    open: bool = False

    def run(self) -> list[Path]:
        """Write the videos with a browser of their own and return their paths."""
        with self.browser.open() as chrome:
            return self.render(chrome)

    def render(self, chrome: Chrome) -> list[Path]:
        """Write the videos with a running browser and return their paths."""
        look = Look() if self.look is None else Look.read(self.look)
        self.out.mkdir(parents=True, exist_ok=True)
        paths = []
        for path in self.bundles:
            start = time.perf_counter()
            scene = Scene.of(Bundle.read(path), fps=self.fps)
            text = page(scene, look, texture_size=self.texture_size, controls=False)
            target = self.out / f"{scene.name}{self.encoder.suffix}"
            with self.encoder.open(target, self.width, self.height, self.fps) as write:
                for frame in frames(chrome, text, self.width, self.height, self.scale):
                    write(frame)
            seconds = time.perf_counter() - start
            print(f"{target} ({target.stat().st_size / 1e6:.2f} MB, {seconds:.1f} s)")
            if self.open:
                webbrowser.open(target.resolve().as_uri())
            paths.append(target)
        return paths
