# mjweb

Render clip bundles of MuJoCo scenes and motion as web pages, which save GIFs and MP4s, with
the `mjweb` command of the Python package `mjnax-render` (`import mjnax_render`).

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
surfaces, haze, camera, playback) and buttons that save PNGs, GIFs and MP4s. `--look
look.json` starts every page from a look saved by the Look button, and `--open` opens each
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

## Saving

The page saves what it shows, with the current look and label; no other tool is needed:

| Button | File |
|---|---|
| PNG | the current frame, at the size on screen |
| GIF | the clip at 50 fps, `Video size` pixels square, looping |
| MP4 | the clip at 60 fps (H.264), `Video size` pixels square |
| Look | the panel as `look.json`, for `--look` |

Frames are drawn at exact times, between the stored ones if need be, twice as large and shrunk;
the label is 15 px at 320 px. GIFs have one palette for the whole clip, and a pixel keeps its
colour unless a channel changes by more than 3, so that only changes take space. MP4s use the
browser's H.264 encoder (WebCodecs: Chrome, Edge, Safari 16.4+, Firefox 130+). The ambient
occlusion's noise is seeded, so the same page and look give the same frames.

## The viewer

The page's code lives in `web/` and is built into `src/mjnax_render/web/`:

```sh
cd web
npm install
npm run build                                          # after editing web/src
npm run check -- ../pages/*.html --steps steps.js      # screenshots in shots/, fails on errors
```

The panel and its styles come from the research-figures controls (`panel`, `scrubber`,
`ui.css`); GIFs are encoded with gifenc and MP4s written with mediabunny.
