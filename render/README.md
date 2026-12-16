# mjnax-render

Render clip bundles of MuJoCo scenes and motion as web pages.

A bundle is a directory written by a producer, such as `scripts/clips.py` of mjnax:

| File | Content |
|---|---|
| `scene.xml` | The MJCF model to draw, with the camera to watch through. Asset paths must resolve from the bundle. |
| `motion.parquet` | One row per recorded state: `time`, `qpos`, and, for models with mocap bodies, `mocap_pos` and `mocap_quat`, each a fixed-size list. |
| `meta.json` | `version` (1), `camera` (the camera's name), and optionally `label` (text to show with the clip). |

## Pages

```sh
mjnax-render html dev/clips/* --out pages
```

writes one `pages/<bundle>.html` per bundle: a single file that works offline and plays the
motion in three.js, with a panel of visual properties (light, shadows, ambient occlusion,
surfaces, haze, camera, playback). Its buttons save the current frame as PNG and the panel as
`look.json`; `--look look.json` starts every page from that look. See `mjnax-render html --help`.

The motion is sampled at `--fps` (50): positions move between recorded states at constant
generalized velocity, so free and ball joints turn along the shortest rotation. Pages draw the
geoms and sites that MuJoCo shows by default, in MuJoCo's colours: primitives, meshes (with
2D textures where they have texture coordinates) and planes (with their 2D textures; infinite
ones reach the haze). Height fields, signed distance fields, flexes and skins are skipped,
and named on the command line. The scene's lights give way to a sun placed relative to the
camera and light from the sky and the ground; the sky fades from the skybox gradient's top
colour to the haze at the horizon.

Meshes are quantized to 16 bits within their bounds and textures become WebP (lossless
unless lossy is smaller, at most `--texture-size` pixels a side), so a Menagerie robot makes a
page of 1–4 MB.

## The viewer

The page's code lives in `web/` and is built into `src/mjnax_render/web/`:

```sh
cd web
npm install
npm run build                                          # after editing web/src
npm run check -- ../pages/*.html --steps steps.js      # screenshots in shots/, fails on errors
```

The panel and its styles come from the research-figures controls (`panel`, `scrubber`,
`ui.css`).
