# mjnax-render

Render clip bundles of MuJoCo scenes and motion to videos.

A bundle is a directory written by a producer, such as `scripts/clips.py` of mjnax:

| File | Content |
|---|---|
| `scene.xml` | The MJCF model to draw, with the camera to watch through. |
| `motion.parquet` | One row per recorded state: `time`, `qpos`, and, for models with mocap bodies, `mocap_pos` and `mocap_quat`, each a fixed-size list. |
| `meta.json` | `version` (1), `camera` (the camera's name), and optionally `label` (text to show with the clip). |

The motion is sampled at the video's frame times: positions move between recorded states
at constant generalized velocity, so free and ball joints turn along the shortest rotation.
