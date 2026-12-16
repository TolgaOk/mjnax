"""Bundles as self-contained web pages that play their motion."""

from __future__ import annotations

import base64
import dataclasses
import gzip
import html
import json
import re
import webbrowser
from importlib import resources
from pathlib import Path
from typing import Literal

import tyro

from mjnax_render.bundle import Bundle
from mjnax_render.scene import Scene


@dataclasses.dataclass(frozen=True)
class Look:
    """How a page draws its scene at first; its panel changes all of these live.

    Attributes:
        sun: Intensity of the sun.
        sun_azimuth: Where the sun is, in degrees right of straight behind the camera.
        sun_elevation: Height of the sun above the horizon, in degrees.
        sky: Intensity of the light from the sky and the ground.
        exposure: Brightness before tone mapping.
        tone_mapping: How light maps to screen colours.
        shadows: Whether the sun casts shadows.
        softness: Blur of shadow edges, in shadow map texels.
        ao: Whether creases and contacts darken (ambient occlusion).
        ao_radius: Reach of ambient occlusion, as a fraction of the scene's reach.
        ao_intensity: Strength of ambient occlusion.
        roughness: Roughness of surfaces other than the ground.
        metalness: Metalness of surfaces other than the ground.
        ground: Whether planes show.
        label: Whether the clip's label shows.
        haze_near: Distance at which haze starts, in metres.
        haze_far: Distance at which haze hides everything, in metres.
        camera: Watch through the clip's camera, or orbit freely around the focus.
        zoom: Magnification of the camera's view.
        speed: Playback speed.
    """

    sun: float = 2.6
    sun_azimuth: float = 40.0
    sun_elevation: float = 60.0
    sky: float = 1.8
    exposure: float = 1.0
    tone_mapping: Literal["neutral", "aces", "agx", "none"] = "neutral"
    shadows: bool = True
    softness: float = 6.0
    ao: bool = True
    ao_radius: float = 0.25
    ao_intensity: float = 1.0
    roughness: float = 0.55
    metalness: float = 0.0
    ground: bool = True
    label: bool = True
    haze_near: float = 15.0
    haze_far: float = 90.0
    camera: Literal["bundle", "orbit"] = "bundle"
    zoom: float = 1.0
    speed: float = 1.0

    @classmethod
    def read(cls, path: str | Path) -> Look:
        """A look from a JSON file, such as one saved from a page; missing keys keep defaults.

        Raises:
            ValueError: If the file has keys that aren't properties of a look.
        """
        values = json.loads(Path(path).read_text())
        unknown = set(values) - {field.name for field in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{path} has unknown look properties: {', '.join(sorted(unknown))}")
        return cls(**values)


def page(
    scene: Scene,
    look: Look = Look(),
    texture_size: int = 2048,
    quality: int = 90,
    controls: bool = True,
) -> str:
    """A self-contained web page that plays a scene.

    Args:
        scene: The scene to play.
        look: How the page draws it at first.
        texture_size: Largest side of a texture, in pixels.
        quality: WebP quality of lossy textures.
        controls: Whether the page has playback and a panel; without them it shows the look
            as it is, still, for capture.
    """
    description, data = scene.pack(texture_size=texture_size, quality=quality)
    web = resources.files("mjnax_render") / "web"
    parts = {
        "TITLE": html.escape(scene.label or scene.name),
        "STYLE": web.joinpath("viewer.css").read_text(),
        "SCENE": _inline(json.dumps(description, separators=(",", ":"))),
        "LOOK": _inline(json.dumps(dataclasses.asdict(look))),
        "DATA": base64.b64encode(gzip.compress(data, compresslevel=6, mtime=0)).decode(),
        "SCRIPT": _inline(web.joinpath("viewer.js").read_text()),
        "PLAYBACK": '<div id="playback"></div>' if controls else "",
        "PANEL": '<aside id="panel"></aside>' if controls else "",
    }
    template = web.joinpath("viewer.html").read_text()
    return re.sub(r"@@([A-Z]+)@@", lambda match: parts[match.group(1)], template)


def _inline(text: str) -> str:
    """Text that can sit inside a script element: no ``</`` to end it early."""
    return text.replace("</", "<\\/")


@dataclasses.dataclass(frozen=True)
class Html:
    """Write each bundle as a web page that plays its motion, with a panel of visual properties.

    Pages are single files that work offline. A page's Look button saves its panel as JSON,
    which ``--look`` takes to start every page from.

    Attributes:
        bundles: Bundle directories.
        out: Directory for the pages, named after the bundles.
        fps: Frames per second of the motion in the pages.
        look: JSON file of the look to start from, as saved from a page.
        texture_size: Largest side of a texture, in pixels; larger ones are scaled down.
        quality: WebP quality of textures that are smaller when lossy.
        open: Whether to open each page in the default browser once it is written.
    """

    bundles: tyro.conf.Positional[tuple[Path, ...]]
    out: Path = Path("pages")
    fps: float = 60.0
    look: Path | None = None
    texture_size: int = 2048
    quality: int = 90
    open: bool = False

    def run(self) -> list[Path]:
        """Write the pages and return their paths."""
        look = Look() if self.look is None else Look.read(self.look)
        self.out.mkdir(parents=True, exist_ok=True)
        paths = []
        for path in self.bundles:
            scene = Scene.of(Bundle.read(path), fps=self.fps)
            target = self.out / f"{scene.name}.html"
            target.write_text(page(scene, look, self.texture_size, self.quality))
            if scene.skipped:
                print(f"{scene.name}: can't draw {', '.join(scene.skipped)}")
            print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")
            if self.open:
                webbrowser.open(target.resolve().as_uri())
            paths.append(target)
        return paths
