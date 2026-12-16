"""Render clip bundles of MuJoCo scenes and motion as web pages.

A bundle is a directory written by a producer, such as ``scripts/clips.py``:

- ``scene.xml``: the MJCF model to draw, with the camera to watch through;
- ``motion.parquet``: one row per recorded state, with ``time`` and ``qpos`` and, for
  models with mocap bodies, ``mocap_pos`` and ``mocap_quat``, each a fixed-size list;
- ``meta.json``: ``version`` (1), ``camera`` (the camera's name), and optionally
  ``label`` (text to show with the clip), along with the producer's own fields.

``mjnax-render html`` writes each bundle as a self-contained web page that plays its motion in
three.js, with a panel of visual properties; ``mjnax-render gif`` and ``mjnax-render mp4``
render videos drawn by the same pages, without their controls, in headless Chrome.
"""

from mjnax_render.bundle import Bundle
from mjnax_render.encode import Encoder, Gif, Mp4
from mjnax_render.html import Html, Look, page
from mjnax_render.motion import Frames
from mjnax_render.scene import Item, Mesh, Scene, Tendon
from mjnax_render.video import Browser, Video, frames

__all__ = [
    "Browser",
    "Bundle",
    "Encoder",
    "Frames",
    "Gif",
    "Html",
    "Item",
    "Look",
    "Mesh",
    "Mp4",
    "Scene",
    "Tendon",
    "Video",
    "frames",
    "page",
]
