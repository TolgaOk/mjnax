/**
 * The three.js objects of a scene: a group per body holding its geoms and sites, rods along
 * tendons, skins that follow their bones, planes (infinite ones follow the camera), and a sky
 * dome that fades into the haze.
 * Lengths are in metres and z is up, as in MuJoCo.
 */
import * as THREE from 'three';
import { dequantize } from './page.mjs';
import { deform, inflate, normals } from './skin.mjs';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

/** The radius of the sky dome, in metres. */
export const SKY = 1500;
const FAR = 1000;

const SHAPES = {
  sphere: s => new THREE.SphereGeometry(s[0], 48, 24),
  ellipsoid: s => new THREE.SphereGeometry(1, 48, 24).scale(s[0], s[1], s[2]),
  capsule: s => new THREE.CapsuleGeometry(s[0], 2 * s[1], 12, 32).rotateX(Math.PI / 2),
  cylinder: s => new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 48).rotateX(Math.PI / 2),
  box: s => new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]),
};

/** A colour from sRGB components in 0..1. */
export const srgb = c => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);

const frac = x => x - Math.floor(x);

/** Put an object at a MuJoCo pose: position, then quaternion (w, x, y, z), from `offset` in `array`. */
export function place(object, array, offset = 0) {
  object.position.set(array[offset], array[offset + 1], array[offset + 2]);
  object.quaternion.set(array[offset + 4], array[offset + 5], array[offset + 6], array[offset + 3]);
}

function cached(cache, key, make) {
  if (!cache.has(key)) cache.set(key, make());
  return cache.get(key);
}

async function load(url) {
  const texture = await new THREE.TextureLoader().loadAsync(url);
  Object.assign(texture, {
    flipY: false,
    colorSpace: THREE.SRGBColorSpace,
    wrapS: THREE.RepeatWrapping,
    wrapT: THREE.RepeatWrapping,
  });
  texture.needsUpdate = true;
  return texture;
}

function geometryOf(mesh, array) {
  const geometry = new THREE.BufferGeometry();
  const position = dequantize(array(mesh.position), mesh.low, mesh.high);
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(array(mesh.normal), 3, true));
  if (mesh.uv) geometry.setAttribute('uv', new THREE.BufferAttribute(array(mesh.uv), 2));
  geometry.setIndex(new THREE.BufferAttribute(array(mesh.index), 1));
  return geometry;
}

/** A dome around the camera, from the horizon colour up to the top colour, fading into the haze below. */
function dome(sky, haze) {
  const material = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: { top: { value: srgb(sky.top) }, horizon: { value: srgb(sky.horizon) }, haze: { value: srgb(haze) } },
    vertexShader: `varying vec3 dir;
      void main() {
        dir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `uniform vec3 top; uniform vec3 horizon; uniform vec3 haze; varying vec3 dir;
      void main() {
        vec3 sky = mix(horizon, top, smoothstep(0.0, 0.4, dir.z));
        gl_FragColor = vec4(mix(haze, sky, smoothstep(0.0, 0.06, dir.z)), 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), material);
  mesh.scale.setScalar(SKY);
  mesh.frustumCulled = false;
  return mesh;
}

/**
 * The world of a scene whose arrays `array` reads:
 *   root     the three.js scene
 *   moving   groups of the bodies that move, in the order of the scene's motion
 *   segments rods along tendons, in the order of the scene's paths, with their width in userData
 *   skins    meshes of the skins, each with update() to follow its bones' bodies
 *   maps     every texture in use
 *   style(look)  roughness and metalness of surfaces, the ground, and the haze
 *   follow(eye)  keep infinite planes and the sky around a point
 */
export async function build(scene, array) {
  const textures = await Promise.all(scene.textures.map(load));
  const meshes = scene.meshes.map(mesh => geometryOf(mesh, array));
  const shapes = new Map();
  const surfaces = new Map();
  const grounds = [];
  const maps = [];

  const texture = (index, repeat) => {
    if (index === null) return null;
    const map = textures[index].clone();
    map.repeat.set(...repeat);
    map.needsUpdate = true;
    maps.push(map);
    return map;
  };
  const material = (item, options = {}) =>
    new THREE.MeshStandardMaterial({
      color: srgb(item.rgba),
      map: texture(item.texture, item.repeat),
      transparent: item.rgba[3] < 1,
      opacity: item.rgba[3],
      ...options,
    });
  const surface = item => cached(surfaces, `${item.rgba}:${item.texture}:${item.repeat}`, () => material(item));

  /** A plane, with texture coordinates in metres; infinite ones follow the camera within their plane. */
  function plane(item) {
    const geometry = new THREE.PlaneGeometry(2 * (item.size[0] || FAR), 2 * (item.size[1] || FAR));
    const { uv, position } = geometry.attributes;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, position.getX(i), position.getY(i));
    const mesh = new THREE.Mesh(geometry, material(item, { roughness: 0.9 }));
    const anchor = new THREE.Group();
    mesh.receiveShadow = true;
    anchor.add(mesh);
    const infinite = !(item.size[0] > 0 && item.size[1] > 0);
    grounds.push({ anchor, mesh, map: mesh.material.map, repeat: item.repeat, infinite });
    return anchor;
  }

  function solid(item) {
    const geometry =
      item.shape === 'mesh'
        ? meshes[item.mesh]
        : cached(shapes, `${item.shape}:${item.size}`, () => SHAPES[item.shape](item.size));
    const mesh = new THREE.Mesh(geometry, surface(item));
    mesh.castShadow = item.rgba[3] === 1;
    mesh.receiveShadow = true;
    return mesh;
  }

  const root = new THREE.Scene();
  root.background = srgb(scene.haze);
  root.fog = new THREE.Fog(srgb(scene.haze));
  const bodies = scene.bodies.map(body => {
    const group = new THREE.Group();
    if (body.pose) place(group, body.pose);
    root.add(group);
    return group;
  });
  for (const item of scene.items) {
    const object = item.shape === 'plane' ? plane(item) : solid(item);
    object.name = item.name;
    place(object, [...item.pos, ...item.quat]);
    bodies[item.body].add(object);
  }

  const rod = new THREE.CylinderGeometry(1, 1, 1, 12).translate(0, 0.5, 0);
  const segments = scene.tendons.flatMap(tendon =>
    Array.from({ length: tendon.count }, () => {
      const segment = new THREE.Mesh(rod, surface({ rgba: tendon.rgba, texture: null, repeat: [1, 1] }));
      segment.castShadow = tendon.rgba[3] === 1;
      segment.receiveShadow = true;
      segment.name = tendon.name;
      segment.userData.width = tendon.width;
      root.add(segment);
      return segment;
    }),
  );

  const skins = (scene.skins ?? []).map(skin => {
    const rest = array(skin.position);
    const index = array(skin.index);
    const geometry = new THREE.BufferGeometry();
    const position = new THREE.BufferAttribute(new Float32Array(rest.length), 3).setUsage(THREE.DynamicDrawUsage);
    const normal = new THREE.BufferAttribute(new Float32Array(rest.length), 3).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('position', position);
    geometry.setAttribute('normal', normal);
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    if (skin.uv) geometry.setAttribute('uv', new THREE.BufferAttribute(array(skin.uv), 2));
    const mesh = new THREE.Mesh(
      geometry,
      surface({ rgba: skin.rgba, texture: skin.texture ?? null, repeat: skin.repeat ?? [1, 1] }),
    );
    Object.assign(mesh, { name: skin.name, castShadow: skin.rgba[3] === 1, receiveShadow: true, frustumCulled: false });
    root.add(mesh);
    const bones = skin.bones.map(b => bodies[b]);
    const poses = new Float64Array(7 * bones.length);
    const [bind, count, vertex, weight] = [skin.bind, skin.count, skin.vertex, skin.weight].map(array);
    return {
      mesh,
      update() {
        bones.forEach(({ position: p, quaternion: q }, b) => {
          poses.set([p.x, p.y, p.z, q.w, q.x, q.y, q.z], 7 * b);
        });
        deform(position.array, rest, poses, bind, count, vertex, weight);
        normals(normal.array, position.array, index);
        if (skin.inflate) inflate(position.array, normal.array, skin.inflate);
        position.needsUpdate = true;
        normal.needsUpdate = true;
      },
    };
  });

  const sky = dome(scene.sky, scene.haze);
  root.add(sky);

  return {
    root,
    moving: bodies.filter((_, b) => !scene.bodies[b].pose),
    segments,
    skins,
    maps,
    style(look) {
      for (const material of surfaces.values()) {
        material.roughness = look.roughness;
        material.metalness = look.metalness;
      }
      for (const ground of grounds) ground.anchor.visible = look.ground;
      root.fog.near = look.haze_near;
      root.fog.far = Math.max(look.haze_far, look.haze_near + 0.01);
    },
    follow(eye) {
      root.updateMatrixWorld();
      for (const ground of grounds) {
        if (!ground.infinite) continue;
        const local = ground.anchor.worldToLocal(eye.clone());
        ground.mesh.position.set(local.x, local.y, 0);
        ground.map?.offset.set(frac(local.x * ground.repeat[0]), frac(local.y * ground.repeat[1]));
      }
      sky.position.copy(eye);
    },
  };
}
