"""Render clip bundles of MuJoCo scenes and motion to videos.

A bundle is a directory written by a producer, such as ``scripts/clips.py``:

- ``scene.xml``: the MJCF model to draw, with the camera to watch through;
- ``motion.parquet``: one row per recorded state, with ``time`` and ``qpos`` and, for
  models with mocap bodies, ``mocap_pos`` and ``mocap_quat``, each a fixed-size list;
- ``meta.json``: ``version`` (1), ``camera`` (the camera's name), and optionally
  ``label`` (text to show with the clip), along with the producer's own fields.

Rendering samples the motion at the video's frame times and poses the model at each.
"""

from mjnax_render.bundle import Bundle
from mjnax_render.motion import Frames
from mjnax_render.scene import Item, Mesh, Scene

__all__ = ["Bundle", "Frames", "Item", "Mesh", "Scene"]
