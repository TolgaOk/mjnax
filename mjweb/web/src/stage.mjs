/**
 * What draws a world: a WebGL renderer with soft shadows, ambient occlusion and tone mapping, a
 * sun placed relative to the camera, a sky light, the camera (the clip's or an orbit), and the
 * clip's label over the picture.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { SKY, srgb } from './world.mjs';

const TONES = {
  neutral: THREE.NeutralToneMapping,
  aces: THREE.ACESFilmicToneMapping,
  agx: THREE.AgXToneMapping,
  none: THREE.NoToneMapping,
};
const LABEL = 18;

/** The result of `make` with Math.random seeded (mulberry32), so that its noise is the same on every load. */
function seeded(make, seed = 1) {
  const random = Math.random;
  let state = seed;
  Math.random = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  try {
    return make();
  } finally {
    Math.random = random;
  }
}

/** `text` on a rounded tag in the bottom-left corner: 15 px high in a 320 px frame, at most `cap` px. */
function label(context, text, height, cap = Infinity) {
  if (!text) return;
  const size = Math.min((15 / 320) * height, cap);
  const margin = (6 / 15) * size;
  const pad = (5 / 15) * size;
  context.font = `500 ${size}px "Helvetica Neue", Helvetica, Arial, sans-serif`;
  const metrics = context.measureText(text);
  const ascent = metrics.actualBoundingBoxAscent;
  const descent = metrics.actualBoundingBoxDescent;
  const tall = ascent + descent + 2 * pad;
  context.fillStyle = 'rgb(255 255 255 / 92%)';
  context.beginPath();
  context.roundRect(margin, height - margin - tall, metrics.width + 2 * pad, tall, pad);
  context.fill();
  context.fillStyle = 'rgb(25 25 28)';
  context.fillText(text, margin + pad, height - margin - pad - descent);
}

/**
 * The stage in `element` that draws `world`, built from `scene`, looking at `focus`:
 *   camera                the camera, posed by the caller in the clip's view
 *   apply(look)           light, shadows, occlusion, tone mapping, zoom and camera mode
 *   follow(previous)      move the orbit camera along with the focus, from where it was
 *   redraw()              draw on the next animation frame
 *   render()              draw now
 *   picture()             the frame as it is on screen, label included, as a canvas
 *   paint(canvas)         draw now, shrunk onto `canvas`, with the label at its size
 *   sized(side, work)     run `work` with the stage drawn at `side` by `side` pixels and no label
 *   start()               follow the element's size and draw on animation frames
 */
export function stage(element, world, scene, focus) {
  const renderer = new THREE.WebGLRenderer({ preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.max(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.VSMShadowMap;
  const overlay = document.createElement('canvas');
  overlay.className = 'overlay';
  element.append(renderer.domElement, overlay);
  const anisotropy = renderer.capabilities.getMaxAnisotropy();
  for (const map of world.maps) map.anisotropy = anisotropy;

  const hemisphere = new THREE.HemisphereLight(srgb(scene.sky.top), srgb(scene.ground));
  hemisphere.position.set(0, 0, 1);
  const sun = new THREE.DirectionalLight(0xffffff);
  const box = 1.2 * scene.reach + 0.05;
  const distance = 4 * scene.reach + 2;
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  sun.shadow.blurSamples = 16;
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = box / 400;
  Object.assign(sun.shadow.camera, { left: -box, right: box, top: box, bottom: -box, near: 0.01, far: 2 * distance });
  world.root.add(hemisphere, sun, sun.target);

  const camera = new THREE.PerspectiveCamera(scene.fovy, 1, 0.05, 4 * SKY);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enabled = false;

  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
  const composer = new EffectComposer(renderer, target);
  const ao = seeded(() => new GTAOPass(world.root, camera, 1, 1));
  ao.updateGtaoMaterial({ samples: 24 });
  ao.updatePdMaterial({ samples: 24, rings: 3, radius: 6 });
  composer.addPass(new RenderPass(world.root, camera));
  composer.addPass(ao);
  composer.addPass(new OutputPass());

  let look = null;
  let dirty = true;
  let fixed = false;
  const text = () => (look.label ? scene.label : null);

  /** Light from `sun_azimuth` degrees right of straight behind the camera, `sun_elevation` degrees up. */
  function aim() {
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    if (Math.hypot(forward.x, forward.y) < 1e-3) forward.set(0, 1, 0).applyQuaternion(camera.quaternion);
    const azimuth = Math.atan2(forward.y, forward.x) + Math.PI + THREE.MathUtils.degToRad(look.sun_azimuth);
    const elevation = THREE.MathUtils.degToRad(look.sun_elevation);
    const toward = new THREE.Vector3(
      Math.cos(elevation) * Math.cos(azimuth),
      Math.cos(elevation) * Math.sin(azimuth),
      Math.sin(elevation),
    );
    sun.position.copy(focus).addScaledVector(toward, distance);
    sun.target.position.copy(focus);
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
    const { width, height } = element.getBoundingClientRect();
    size(width, height, Math.max(window.devicePixelRatio, 2));
  }

  function render() {
    dirty = false;
    camera.near = THREE.MathUtils.clamp(0.05 * camera.position.distanceTo(focus), 0.005, 0.2);
    camera.updateProjectionMatrix();
    world.follow(camera.position);
    aim();
    composer.render();
    const context = overlay.getContext('2d');
    context.clearRect(0, 0, overlay.width, overlay.height);
    if (!fixed) label(context, text(), overlay.height, LABEL * renderer.getPixelRatio());
  }

  controls.addEventListener('change', () => {
    dirty = true;
  });

  return {
    camera,
    apply(next) {
      const previous = look;
      look = { ...next };
      renderer.toneMapping = TONES[look.tone_mapping];
      renderer.toneMappingExposure = look.exposure;
      sun.intensity = look.sun;
      hemisphere.intensity = look.sky;
      sun.castShadow = look.shadows;
      sun.shadow.radius = look.softness;
      ao.enabled = look.ao;
      ao.blendIntensity = look.ao_intensity;
      ao.updateGtaoMaterial({ radius: look.ao_radius * scene.reach });
      const fovy = THREE.MathUtils.degToRad(scene.fovy);
      camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(fovy / 2) / look.zoom));
      controls.enabled = look.camera === 'orbit';
      if (look.camera === 'orbit' && previous?.camera !== 'orbit') {
        controls.target.copy(focus);
        controls.update();
      }
      dirty = true;
    },
    follow(previous) {
      const step = focus.clone().sub(previous);
      camera.position.add(step);
      controls.target.add(step);
      controls.update();
    },
    redraw() {
      dirty = true;
    },
    render,
    picture() {
      render();
      const canvas = document.createElement('canvas');
      canvas.width = renderer.domElement.width;
      canvas.height = renderer.domElement.height;
      const context = canvas.getContext('2d');
      context.drawImage(renderer.domElement, 0, 0);
      context.drawImage(overlay, 0, 0);
      return canvas;
    },
    paint(canvas) {
      render();
      const context = canvas.getContext('2d', { willReadFrequently: true });
      context.imageSmoothingQuality = 'high';
      context.drawImage(renderer.domElement, 0, 0, canvas.width, canvas.height);
      label(context, text(), canvas.height);
      return context;
    },
    async sized(side, work) {
      fixed = true;
      size(side, side, 2);
      try {
        return await work();
      } finally {
        fixed = false;
        resize();
      }
    },
    start() {
      new ResizeObserver(resize).observe(element);
      resize();
      renderer.setAnimationLoop(() => {
        if (dirty) render();
      });
    },
  };
}
