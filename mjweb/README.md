# mjweb

Render clip bundles of MuJoCo scenes and motion as web pages, GIFs and MP4s, with the
`mjweb` command of the Python package `mjnax-render` (`import mjnax_render`).

A bundle is a directory written by a producer, such as `scripts/clips.py` of mjnax:

| File | Content |
|---|---|
| `scene.xml` | The MJCF model to draw, with the camera to watch through. Asset paths must resolve from the bundle. |
| `motion.parquet` | One row per recorded state: `time`, `qpos`, and, for models with mocap bodies, `mocap_pos` and `mocap_quat`, each a fixed-size list. |
| `meta.json` | `version` (1), `camera` (the camera's name), and optionally `label` (text to show with the clip). |

## Pages

```sh
mjweb html dev/clips/* --out pages
```

writes one `pages/<bundle>.html` per bundle: a single file that works offline and plays the
motion in three.js, with a panel of visual properties (light, shadows, ambient occlusion,
surfaces, haze, camera, playback). Its buttons save the current frame as PNG and the panel as
`look.json`; `--look look.json` starts every page from that look, and `--open` opens each
page in the default browser once it is written. See `mjweb html --help`.

The motion is sampled at `--fps` (60): positions move between recorded states at constant
generalized velocity, so free and ball joints turn along the shortest rotation. Pages draw the
geoms and sites that MuJoCo shows by default, in MuJoCo's colours: primitives, meshes (with
2D textures where they have texture coordinates), planes (with their 2D textures; infinite
ones reach the haze), and spatial tendons as straight segments between their path points.
Height fields, signed distance fields, flexes and skins are skipped, and named on the command
line. The scene's lights give way to a sun placed relative to the camera and light from the
sky and the ground; the sky fades from the skybox gradient's top colour to the haze at the
horizon.

Meshes are quantized to 16 bits within their bounds and textures become WebP (lossless
unless lossy is smaller, at most `--texture-size` pixels a side), so a Menagerie robot makes a
page of 1–4 MB.

## Videos

```sh
mjweb gif dev/clips/* --out gifs     # 320 x 320 at 50 fps
mjweb mp4 dev/clips/* --out mp4s     # 640 x 640 at 60 fps
```

render each bundle's page without its controls in headless Chrome, frame by frame, and encode
the frames with ffmpeg (and gifsicle for GIFs). Videos look like the pages and take the same
`--look` and `--open`. Frames are drawn `--scale` (2) times larger and shrunk; the label is 15 px at 320 px.
Browsers play GIFs at most at 50 frames per second.

GIFs have one palette for the whole clip, and a pixel keeps its colour unless a channel
changes by more than `--encoder.hold` (3). The ambient occlusion's noise is seeded, so the same
bundle and look give the same frames.

Needs Google Chrome (or `--browser.channel None` after `playwright install chromium`),
`ffmpeg`, and `gifsicle` for GIFs. A 5 s clip takes about 5–9 s on an Apple M5.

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
