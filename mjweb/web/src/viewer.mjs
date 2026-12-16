/**
 * The page that mjweb writes: a bundle's scene in three.js, its motion, and a panel of visual
 * properties. The parts:
 *   page.mjs     the page's #scene, #look and #data blocks
 *   world.mjs    the three.js objects of the scene
 *   motion.mjs   bodies, tendons, focus and camera at any time
 *   stage.mjs    the renderer, lights, camera and label
 *   look.mjs     the panel's controls
 *   save.mjs     GIFs and MP4s encoded in the browser, and downloads
 * Scripts can drive the page through `window.viewer`.
 */
import { panel, scrubber } from './controls.mjs';
import { spec } from './look.mjs';
import { animate } from './motion.mjs';
import { open } from './page.mjs';
import { download, encode, saving } from './save.mjs';
import { stage } from './stage.mjs';
import { build } from './world.mjs';
import './ui.css';
import './viewer.css';

const { scene, look: start, array } = await open(document);
const world = await build(scene, array);
const motion = animate(scene, array, world);
const view = stage(document.getElementById('stage'), world, scene, motion.focus);
const duration = (scene.frames - 1) / scene.fps;
let look = { ...start };
let player = null;

/** Pose the scene at a time in seconds; the orbit camera moves along with the focus. */
function at(time) {
  const previous = motion.focus.clone();
  motion.pose(time);
  if (look.camera === 'bundle') motion.view(view.camera, time);
  else view.follow(previous);
  view.redraw();
}

function show(frame) {
  at(frame / scene.fps);
}

function apply(next, key) {
  look = { ...next };
  world.style(look);
  view.apply(look);
  if (key === 'speed') player?.retime();
  if (look.camera === 'bundle') show(player?.frame() ?? 0);
}

/** The clip as a GIF (50 fps) or MP4 (60 fps) of `side` by `side` pixels, with the current look. */
async function record(format, side, progress = () => {}) {
  const frame = player.frame();
  const playing = player.playing();
  player.stop();
  const draw = (time, canvas) => {
    at(time);
    return view.paint(canvas);
  };
  try {
    return await view.sized(side, () => encode(format, side, duration, draw, progress));
  } finally {
    show(frame);
    if (playing) player.play();
  }
}

const png = () => view.picture().toDataURL('image/png');
const status = Object.assign(document.createElement('output'), { className: 'status' });
const save = saving(status, record, scene.name);
const json = state => `data:application/json,${encodeURIComponent(JSON.stringify(state, null, 2))}`;
const buttons = [
  [
    { label: 'PNG', action: () => download(`${scene.name}-${player.frame()}.png`, png()) },
    { label: 'GIF', action: () => save('gif', look.video_size) },
    { label: 'MP4', action: () => save('mp4', look.video_size) },
  ],
  [
    { label: 'Look', action: state => download('look.json', json(state)) },
    { label: 'Reset', action: 'reset' },
  ],
];
const host = document.getElementById('panel');
const controls = panel(host, spec(start, buttons), apply, { vertical: true });
host.append(status);

motion.view(view.camera, 0);
player = scrubber(document.getElementById('playback'), {
  count: scene.frames,
  rate: () => scene.fps * look.speed,
  format: i => `${(i / scene.fps).toFixed(2)} s`,
  onInput: show,
});
apply(controls.state, 'reset');
view.start();
if (scene.frames > 1) player.play();

window.viewer = {
  frames: scene.frames,
  fps: scene.fps,
  panel: controls,
  show(i) {
    player.stop();
    player.set(i);
    view.render();
  },
  png,
  record,
  ready: true,
};
