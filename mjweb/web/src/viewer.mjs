/**
 * The page that mjweb html writes: a bundle's scene in three.js, its motion, and a panel of
 * visual properties. The page holds three JSON or base64 blocks: #scene (what to draw), #look
 * (where the panel starts) and #data (gzip of the arrays #scene refers to). The page saves
 * PNGs, GIFs and MP4s itself: frames are drawn at exact times, between the stored ones if need
 * be, and encoded in the browser (palette.mjs and gifenc for GIFs; WebCodecs H.264 and
 * mediabunny for MP4s).
 */
import { GIFEncoder } from 'gifenc';
import { BufferTarget, CanvasSource, canEncodeVideo, Mp4OutputFormat, Output, QUALITY_HIGH } from 'mediabunny';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { panel, scrubber } from './controls.mjs';
import { indexer, palette } from './palette.mjs';
import './ui.css';
import './viewer.css';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const FAR = 1000, SKY = 1500, HOLD = 3;
const TONES = { neutral: THREE.NeutralToneMapping, aces: THREE.ACESFilmicToneMapping, agx: THREE.AgXToneMapping, none: THREE.NoToneMapping };
const ARRAYS = { float32: Float32Array, uint16: Uint16Array, uint32: Uint32Array, int16: Int16Array };

const block = id => document.getElementById(id).textContent;
const info = JSON.parse(block('scene')), look = JSON.parse(block('look'));
const data = await unpack(block('data'));
const read = ref => new ARRAYS[ref.dtype](data, ref.offset, ref.shape.reduce((a, b) => a * b, 1));
const srgb = c => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
const frac = x => x - Math.floor(x);

async function unpack(text) {
  const binary = atob(text.trim()), bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

/** The result of `make` with Math.random seeded (mulberry32), so that its noise is the same on every load. */
function seeded(make, seed = 1) {
  const random = Math.random;
  Math.random = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  try { return make(); } finally { Math.random = random; }
}

/** Put an object at a MuJoCo pose: position, then quaternion (w, x, y, z), from `offset` in `array`. */
function place(object, array, offset = 0) {
  object.position.set(array[offset], array[offset + 1], array[offset + 2]);
  object.quaternion.set(array[offset + 4], array[offset + 5], array[offset + 6], array[offset + 3]);
}

const stage = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({ preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.max(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.VSMShadowMap;
const overlay = document.createElement('canvas');
overlay.className = 'overlay';
stage.append(renderer.domElement, overlay);

const textures = await Promise.all(info.textures.map(async url => {
  const texture = await new THREE.TextureLoader().loadAsync(url);
  Object.assign(texture, { flipY: false, colorSpace: THREE.SRGBColorSpace, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping });
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  texture.needsUpdate = true;
  return texture;
}));

const meshes = info.meshes.map(mesh => {
  const quantized = read(mesh.position), position = new Float32Array(quantized.length);
  for (let i = 0; i < quantized.length; i++) {
    const k = i % 3;
    position[i] = mesh.low[k] + (quantized[i] / 65535) * (mesh.high[k] - mesh.low[k]);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(read(mesh.normal), 3, true));
  if (mesh.uv) geometry.setAttribute('uv', new THREE.BufferAttribute(read(mesh.uv), 2));
  geometry.setIndex(new THREE.BufferAttribute(read(mesh.index), 1));
  return geometry;
});

const shapes = new Map();
function primitive(shape, s) {
  const key = `${shape}:${s}`;
  if (!shapes.has(key)) shapes.set(key, {
    sphere: () => new THREE.SphereGeometry(s[0], 48, 24),
    ellipsoid: () => new THREE.SphereGeometry(1, 48, 24).scale(s[0], s[1], s[2]),
    capsule: () => new THREE.CapsuleGeometry(s[0], 2 * s[1], 12, 32).rotateX(Math.PI / 2),
    cylinder: () => new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 48).rotateX(Math.PI / 2),
    box: () => new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]),
  }[shape]());
  return shapes.get(key);
}

const surfaces = new Map();
function surface(item) {
  const key = `${item.rgba}:${item.texture}:${item.repeat}`;
  if (!surfaces.has(key)) {
    let map = null;
    if (item.texture !== null) { map = textures[item.texture].clone(); map.repeat.set(...item.repeat); map.needsUpdate = true; }
    surfaces.set(key, new THREE.MeshStandardMaterial({ color: srgb(item.rgba), map, transparent: item.rgba[3] < 1, opacity: item.rgba[3] }));
  }
  return surfaces.get(key);
}

const grounds = [];
/** A plane, with texture coordinates in metres; infinite ones follow the camera within their plane. */
function plane(item) {
  const half = [item.size[0] || FAR, item.size[1] || FAR];
  const geometry = new THREE.PlaneGeometry(2 * half[0], 2 * half[1]);
  const { uv, position } = geometry.attributes;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, position.getX(i), position.getY(i));
  let map = null;
  if (item.texture !== null) { map = textures[item.texture].clone(); map.repeat.set(...item.repeat); map.needsUpdate = true; }
  const material = new THREE.MeshStandardMaterial({ color: srgb(item.rgba), map, roughness: 0.9, transparent: item.rgba[3] < 1, opacity: item.rgba[3] });
  const mesh = new THREE.Mesh(geometry, material), anchor = new THREE.Group();
  mesh.receiveShadow = true;
  anchor.add(mesh);
  grounds.push({ anchor, mesh, map, repeat: item.repeat, infinite: !(item.size[0] > 0 && item.size[1] > 0) });
  return anchor;
}

const world = new THREE.Scene();
world.background = srgb(info.haze);
world.fog = new THREE.Fog(srgb(info.haze), look.haze_near, look.haze_far);
const bodies = info.bodies.map(body => {
  const group = new THREE.Group();
  if (body.pose) place(group, body.pose);
  world.add(group);
  return group;
});
const moving = info.bodies.flatMap((body, b) => (body.pose ? [] : [b]));
for (const item of info.items) {
  let object;
  if (item.shape === 'plane') object = plane(item);
  else {
    object = new THREE.Mesh(item.shape === 'mesh' ? meshes[item.mesh] : primitive(item.shape, item.size), surface(item));
    object.castShadow = item.rgba[3] === 1;
    object.receiveShadow = true;
  }
  object.name = item.name;
  place(object, [...item.pos, ...item.quat]);
  bodies[item.body].add(object);
}

const rod = new THREE.CylinderGeometry(1, 1, 1, 12).translate(0, 0.5, 0);
const segments = info.tendons.flatMap(tendon => Array.from({ length: tendon.count }, () => {
  const segment = new THREE.Mesh(rod, surface({ rgba: tendon.rgba, texture: null, repeat: [1, 1] }));
  segment.castShadow = tendon.rgba[3] === 1;
  segment.receiveShadow = true;
  segment.name = tendon.name;
  world.add(segment);
  return segment;
}));

const sky = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, fog: false,
  uniforms: { top: { value: srgb(info.sky.top) }, horizon: { value: srgb(info.sky.horizon) }, haze: { value: srgb(info.haze) } },
  vertexShader: `varying vec3 dir;
    void main() { dir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `uniform vec3 top; uniform vec3 horizon; uniform vec3 haze; varying vec3 dir;
    void main() {
      vec3 sky = mix(horizon, top, smoothstep(0.0, 0.4, dir.z));
      gl_FragColor = vec4(mix(haze, sky, smoothstep(0.0, 0.06, dir.z)), 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
}));
sky.scale.setScalar(SKY);
sky.frustumCulled = false;
world.add(sky);

const reach = info.reach;
const hemisphere = new THREE.HemisphereLight(srgb(info.sky.top), srgb(info.ground), look.sky);
hemisphere.position.set(0, 0, 1);
const sun = new THREE.DirectionalLight(0xffffff, look.sun);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.blurSamples = 16;
const box = 1.2 * reach + 0.05, distance = 4 * reach + 2;
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = box / 400;
Object.assign(sun.shadow.camera, { left: -box, right: box, top: box, bottom: -box, near: 0.01, far: 2 * distance });
world.add(hemisphere, sun, sun.target);

const camera = new THREE.PerspectiveCamera(info.fovy, 1, 0.05, 4 * SKY);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enabled = false;

const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }));
const ao = seeded(() => new GTAOPass(world, camera, 1, 1));
ao.updateGtaoMaterial({ samples: 24 });
ao.updatePdMaterial({ samples: 24, rings: 3, radius: 6 });
composer.addPass(new RenderPass(world, camera));
composer.addPass(ao);
composer.addPass(new OutputPass());

const cameraPath = read(info.camera), focusPath = read(info.focus), motion = read(info.motion), paths = read(info.paths);
const widths = info.tendons.flatMap(tendon => Array(tendon.count).fill(tendon.width));
const ends = [new THREE.Vector3(), new THREE.Vector3()], along = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
const turns = [new THREE.Quaternion(), new THREE.Quaternion()];
const focus = new THREE.Vector3().fromArray(focusPath, 0);
let state = { ...look }, dirty = true, fixed = false, player = null, busy = false;

/** Put an object at the pose `offset` in `array`, blended by `a` toward the pose `stride` later. */
function blend(object, array, offset, stride, a) {
  place(object, array, offset);
  if (a === 0) return;
  const next = offset + stride;
  object.position.lerp(ends[0].set(array[next], array[next + 1], array[next + 2]), a);
  turns[0].copy(object.quaternion);
  turns[1].set(array[next + 4], array[next + 5], array[next + 6], array[next + 3]);
  object.quaternion.slerpQuaternions(turns[0], turns[1], a);
}

/** Stretch tendon segments between the ends of their paths, blended by `a` toward the next frame; unused ones hide. */
function stretch(frame, a) {
  const count = segments.length;
  segments.forEach((segment, k) => {
    const here = (frame * count + k) * 6, next = here + count * 6 * (a > 0 ? 1 : 0);
    ends[0].fromArray(paths, here).lerp(along.fromArray(paths, next), a);
    ends[1].fromArray(paths, here + 3).lerp(along.fromArray(paths, next + 3), a);
    along.subVectors(ends[1], ends[0]);
    const length = along.length();
    segment.visible = length > 1e-9;
    if (!segment.visible) return;
    segment.position.copy(ends[0]);
    segment.quaternion.setFromUnitVectors(up, along.divideScalar(length));
    segment.scale.set(widths[k], length, widths[k]);
  });
}

/** Pose the scene at a time in seconds, between the stored frames around it. */
function at(time) {
  const x = THREE.MathUtils.clamp(time * info.fps, 0, info.frames - 1);
  const frame = Math.min(Math.floor(x), Math.max(info.frames - 2, 0)), a = info.frames > 1 ? x - frame : 0;
  const count = moving.length;
  for (let k = 0; k < count; k++) blend(bodies[moving[k]], motion, (frame * count + k) * 7, count * 7, a);
  stretch(frame, a);
  const previous = focus.clone();
  focus.fromArray(focusPath, 3 * frame).lerp(along.fromArray(focusPath, 3 * Math.min(frame + 1, info.frames - 1)), a);
  if (state.camera === 'bundle') blend(camera, cameraPath, 7 * frame, 7, a);
  else { const step = focus.clone().sub(previous); camera.position.add(step); controls.target.add(step); controls.update(); }
  dirty = true;
}

function show(frame) {
  at(frame / info.fps);
}

/** Light from `sun_azimuth` degrees right of straight behind the camera, `sun_elevation` degrees up. */
function aim() {
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  if (Math.hypot(forward.x, forward.y) < 1e-3) forward.set(0, 1, 0).applyQuaternion(camera.quaternion);
  const azimuth = Math.atan2(forward.y, forward.x) + Math.PI + THREE.MathUtils.degToRad(state.sun_azimuth);
  const elevation = THREE.MathUtils.degToRad(state.sun_elevation);
  const toward = new THREE.Vector3(Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation));
  sun.position.copy(focus).addScaledVector(toward, distance);
  sun.target.position.copy(focus);
}

function render() {
  camera.near = THREE.MathUtils.clamp(0.05 * camera.position.distanceTo(focus), 0.005, 0.2);
  camera.updateProjectionMatrix();
  world.updateMatrixWorld();
  for (const ground of grounds) {
    if (!ground.infinite) continue;
    const local = ground.anchor.worldToLocal(camera.position.clone());
    ground.mesh.position.set(local.x, local.y, 0);
    ground.map?.offset.set(frac(local.x * ground.repeat[0]), frac(local.y * ground.repeat[1]));
  }
  aim();
  sky.position.copy(camera.position);
  composer.render();
  const context = overlay.getContext('2d');
  context.clearRect(0, 0, overlay.width, overlay.height);
  if (!fixed) label(context, overlay.width, overlay.height, 18 * renderer.getPixelRatio());
}

/** The clip's label on a rounded tag in the bottom-left corner: 15 px at a 320 px frame, at most `cap` px. */
function label(context, width, height, cap = Infinity) {
  if (!state.label || !info.label) return;
  const size = Math.min((15 / 320) * height, cap), margin = (6 / 15) * size, pad = (5 / 15) * size;
  context.font = `500 ${size}px "Helvetica Neue", Helvetica, Arial, sans-serif`;
  const text = context.measureText(info.label);
  const ascent = text.actualBoundingBoxAscent, descent = text.actualBoundingBoxDescent;
  const tag = [margin, height - margin - (ascent + descent + 2 * pad), text.width + 2 * pad, ascent + descent + 2 * pad];
  context.fillStyle = 'rgb(255 255 255 / 92%)';
  context.beginPath(); context.roundRect(...tag, pad); context.fill();
  context.fillStyle = 'rgb(25 25 28)';
  context.fillText(info.label, margin + pad, height - margin - pad - descent);
}

function apply(s, key) {
  const previous = state;
  state = { ...s };
  renderer.toneMapping = TONES[s.tone_mapping];
  renderer.toneMappingExposure = s.exposure;
  sun.intensity = s.sun;
  hemisphere.intensity = s.sky;
  sun.castShadow = s.shadows;
  sun.shadow.radius = s.softness;
  ao.enabled = s.ao;
  ao.blendIntensity = s.ao_intensity;
  ao.updateGtaoMaterial({ radius: s.ao_radius * reach });
  for (const material of surfaces.values()) { material.roughness = s.roughness; material.metalness = s.metalness; }
  for (const ground of grounds) ground.anchor.visible = s.ground;
  world.fog.near = s.haze_near;
  world.fog.far = Math.max(s.haze_far, s.haze_near + 0.01);
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(info.fovy) / 2) / s.zoom));
  controls.enabled = s.camera === 'orbit';
  if (s.camera === 'orbit' && previous.camera !== 'orbit') {
    controls.target.copy(focus);
    controls.update();
  }
  if (key === 'speed') player?.retime();
  if (s.camera === 'bundle') show(player?.frame() ?? 0);
  dirty = true;
}

function size(width, height, ratio) {
  renderer.setPixelRatio(ratio);
  renderer.setSize(width, height, false);
  composer.setPixelRatio(ratio);
  composer.setSize(width, height);
  overlay.width = Math.round(width * ratio);
  overlay.height = Math.round(height * ratio);
  camera.aspect = width / height;
  dirty = true;
}

function resize() {
  if (fixed) return;
  const { width, height } = stage.getBoundingClientRect();
  size(width, height, Math.max(window.devicePixelRatio, 2));
}

/** The current frame with its label, as a canvas. */
function picture() {
  render();
  const canvas = document.createElement('canvas');
  canvas.width = renderer.domElement.width;
  canvas.height = renderer.domElement.height;
  const context = canvas.getContext('2d');
  context.drawImage(renderer.domElement, 0, 0);
  context.drawImage(overlay, 0, 0);
  return canvas;
}

const output = document.createElement('canvas');
/** The scene at a time, with its label, on the `output` canvas: drawn twice as large and shrunk. */
function draw(time) {
  at(time);
  render();
  dirty = false;
  const context = output.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  context.drawImage(renderer.domElement, 0, 0, output.width, output.height);
  label(context, output.width, output.height);
  return context;
}

const tick = () => new Promise(resolve => setTimeout(resolve));

/**
 * A looping GIF of `count` frames: one palette for the whole clip, and pixels that change by no
 * more than HOLD keep their colour, stored as see-through so that only changes take space.
 */
async function gif(count, fps, progress) {
  const { width, height } = output, area = width * height;
  const samples = Math.min(count, 12), pool = new Uint8ClampedArray(samples * area * 4);
  for (let s = 0; s < samples; s++) {
    const time = (Math.round((s * (count - 1)) / Math.max(samples - 1, 1))) / fps;
    pool.set(draw(time).getImageData(0, 0, width, height).data, s * area * 4);
  }
  const colours = palette(pool, 255), clear = colours.length, index = indexer(colours);
  colours.push([0, 0, 0]);
  const encoder = GIFEncoder(), shown = new Uint8ClampedArray(area * 4), kept = new Uint8Array(area);
  for (let k = 0; k < count; k++) {
    const pixels = draw(k / fps).getImageData(0, 0, width, height).data;
    for (let p = 0; p < area; p++) {
      const i = 4 * p;
      const change = Math.max(Math.abs(pixels[i] - shown[i]), Math.abs(pixels[i + 1] - shown[i + 1]), Math.abs(pixels[i + 2] - shown[i + 2]));
      kept[p] = k > 0 && change <= HOLD ? 1 : 0;
      if (!kept[p]) { shown[i] = pixels[i]; shown[i + 1] = pixels[i + 1]; shown[i + 2] = pixels[i + 2]; shown[i + 3] = 255; }
    }
    const indices = index(shown);
    if (k > 0) for (let p = 0; p < area; p++) if (kept[p]) indices[p] = clear;
    encoder.writeFrame(indices, width, height, { palette: k === 0 ? colours : undefined, delay: 1000 / fps, transparent: k > 0, transparentIndex: clear, dispose: 1 });
    progress((k + 1) / count);
    await tick();
  }
  encoder.finish();
  return new Blob([encoder.bytes()], { type: 'image/gif' });
}

/** An H.264 MP4 of `count` frames, encoded by the browser. */
async function mp4(count, fps, progress) {
  const { width, height } = output;
  if (!(await canEncodeVideo('avc', { width, height }))) throw new Error('this browser cannot encode H.264 video');
  const target = new BufferTarget();
  const file = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target });
  const source = new CanvasSource(output, { codec: 'avc', bitrate: QUALITY_HIGH });
  file.addVideoTrack(source, { frameRate: fps });
  await file.start();
  for (let k = 0; k < count; k++) {
    draw(k / fps);
    await source.add(k / fps, 1 / fps);
    progress((k + 1) / count);
  }
  await file.finalize();
  return new Blob([target.buffer], { type: 'video/mp4' });
}

const FORMATS = { gif: { fps: 50, encode: gif }, mp4: { fps: 60, encode: mp4 } };

/** The clip as a GIF (50 fps) or MP4 (60 fps) of `side` by `side` pixels, with the current look. */
async function record(format, side, progress = () => {}) {
  const { fps, encode } = FORMATS[format];
  const count = Math.floor(((info.frames - 1) / info.fps) * fps + 1e-6) + 1;
  const frame = player.frame(), playing = player.playing();
  player.stop();
  fixed = true;
  output.width = output.height = side;
  size(side, side, 2);
  try {
    return await encode(count, fps, progress);
  } finally {
    fixed = false;
    resize();
    show(frame);
    if (playing) player.play();
  }
}

function download(name, url) {
  const link = Object.assign(document.createElement('a'), { href: url, download: name });
  link.click();
}

const status = Object.assign(document.createElement('output'), { className: 'status' });
async function save(format) {
  if (busy) return;
  busy = true;
  const name = format.toUpperCase();
  try {
    const file = await record(format, state.video_size, done => (status.textContent = `${name} ${Math.round(100 * done)}%`));
    const url = URL.createObjectURL(file);
    download(`${info.name}.${format}`, url);
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    status.textContent = `${name} ${(file.size / 1e6).toFixed(1)} MB`;
  } catch (error) {
    status.textContent = `${name}: ${error.message}`;
  } finally {
    busy = false;
  }
}

const degrees = v => `${v}°`, decimals = d => v => (+v).toFixed(d);
const host = document.getElementById('panel');
const controlsPanel = panel(host, [
  { type: 'group', label: 'Light' },
  { type: 'range', key: 'sun', label: 'Sun', min: 0, max: 8, step: 0.1, value: look.sun, format: decimals(1) },
  { type: 'range', key: 'sun_azimuth', label: 'Sun azimuth', min: -180, max: 180, step: 1, value: look.sun_azimuth, format: degrees },
  { type: 'range', key: 'sun_elevation', label: 'Sun elevation', min: 5, max: 90, step: 1, value: look.sun_elevation, format: degrees },
  { type: 'range', key: 'sky', label: 'Sky light', min: 0, max: 5, step: 0.05, value: look.sky, format: decimals(2) },
  { type: 'range', key: 'exposure', label: 'Exposure', min: 0.2, max: 3, step: 0.05, value: look.exposure, format: decimals(2) },
  { type: 'select', key: 'tone_mapping', label: 'Tone mapping', value: look.tone_mapping,
    options: [{ value: 'neutral', label: 'Neutral' }, { value: 'aces', label: 'ACES' }, { value: 'agx', label: 'AgX' }, { value: 'none', label: 'None' }] },
  { type: 'group', label: 'Shadows' },
  { type: 'switches', items: [{ key: 'shadows', label: 'Shadows', value: look.shadows }, { key: 'ao', label: 'Ambient occlusion', value: look.ao }] },
  { type: 'range', key: 'softness', label: 'Softness', min: 0, max: 20, step: 0.5, value: look.softness, format: decimals(1) },
  { type: 'range', key: 'ao_radius', label: 'Occlusion radius', min: 0.02, max: 1, step: 0.01, value: look.ao_radius, format: decimals(2) },
  { type: 'range', key: 'ao_intensity', label: 'Occlusion strength', min: 0, max: 2, step: 0.05, value: look.ao_intensity, format: decimals(2) },
  { type: 'group', label: 'Surfaces' },
  { type: 'range', key: 'roughness', label: 'Roughness', min: 0, max: 1, step: 0.01, value: look.roughness, format: decimals(2) },
  { type: 'range', key: 'metalness', label: 'Metalness', min: 0, max: 1, step: 0.01, value: look.metalness, format: decimals(2) },
  { type: 'group', label: 'Scene' },
  { type: 'switches', items: [{ key: 'ground', label: 'Ground', value: look.ground }, { key: 'label', label: 'Label', value: look.label }] },
  { type: 'range', key: 'haze_near', label: 'Haze from', min: 0, max: 200, step: 1, value: look.haze_near, format: v => `${v} m` },
  { type: 'range', key: 'haze_far', label: 'Haze to', min: 1, max: 500, step: 1, value: look.haze_far, format: v => `${v} m` },
  { type: 'group', label: 'Camera' },
  { type: 'segmented', key: 'camera', label: 'View', value: look.camera, options: [{ value: 'bundle', label: 'Clip' }, { value: 'orbit', label: 'Orbit' }] },
  { type: 'range', key: 'zoom', label: 'Zoom', min: 0.5, max: 3, step: 0.05, value: look.zoom, format: v => `${(+v).toFixed(2)}×` },
  { type: 'segmented', key: 'speed', label: 'Speed', value: look.speed, options: [{ value: 0.25, label: '¼×' }, { value: 0.5, label: '½×' }, { value: 1, label: '1×' }, { value: 2, label: '2×' }] },
  { type: 'group', label: 'Save' },
  { type: 'segmented', key: 'video_size', label: 'Video size', value: look.video_size, options: [320, 640, 1080, 2160].map(v => ({ value: v, label: `${v}` })) },
  { type: 'buttons', items: [
    { label: 'PNG', action: () => download(`${info.name}-${player.frame()}.png`, picture().toDataURL('image/png')) },
    { label: 'GIF', action: () => save('gif') },
    { label: 'MP4', action: () => save('mp4') },
  ] },
  { type: 'buttons', items: [
    { label: 'Look', action: s => download('look.json', `data:application/json,${encodeURIComponent(JSON.stringify(s, null, 2))}`) },
    { label: 'Reset', action: 'reset' },
  ] },
], apply, { vertical: true });
host.append(status);

player = scrubber(document.getElementById('playback'), {
  count: info.frames, rate: () => info.fps * state.speed, format: i => `${(i / info.fps).toFixed(2)} s`, onInput: show,
});
controls.addEventListener('change', () => (dirty = true));
new ResizeObserver(resize).observe(stage);
apply(controlsPanel.state, 'reset');
resize();
renderer.setAnimationLoop(() => { if (dirty) { dirty = false; render(); } });
if (info.frames > 1) player.play();

window.viewer = {
  frames: info.frames,
  fps: info.fps,
  panel: controlsPanel,
  show(i) { player.stop(); player.set(i); render(); },
  png: () => picture().toDataURL('image/png'),
  record,
  ready: true,
};
