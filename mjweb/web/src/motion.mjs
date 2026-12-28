/**
 * The motion of a scene: stored frames of the moving bodies, the tendon paths, the focus and the
 * camera, posed at any time, between stored frames by lerp and slerp; skins follow the bodies.
 */
import * as THREE from 'three';
import { place } from './world.mjs';

const position = new THREE.Vector3();
const turns = [new THREE.Quaternion(), new THREE.Quaternion()];

/** Put an object at the pose `offset` in `array`, blended by `a` toward the pose `stride` later. */
function blend(object, array, offset, stride, a) {
  place(object, array, offset);
  if (a === 0) return;
  const next = offset + stride;
  object.position.lerp(position.set(array[next], array[next + 1], array[next + 2]), a);
  turns[0].copy(object.quaternion);
  turns[1].set(array[next + 4], array[next + 5], array[next + 6], array[next + 3]);
  object.quaternion.slerpQuaternions(turns[0], turns[1], a);
}

/**
 * The motion of `world`, built from `scene`, whose arrays `array` reads:
 *   focus         the point the camera looks at, kept current by `pose`
 *   pose(time)    bodies, skins, tendons and focus at a time in seconds
 *   view(camera, time)  the clip's camera at a time in seconds
 */
export function animate(scene, array, world) {
  const { frames, fps } = scene;
  const { moving, segments, skins = [] } = world;
  const poses = array(scene.motion);
  const cameras = array(scene.camera);
  const foci = array(scene.focus);
  const paths = array(scene.paths);
  const focus = new THREE.Vector3().fromArray(foci, 0);
  const ends = [new THREE.Vector3(), new THREE.Vector3()];
  const along = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);

  /** The stored frame at or before a time, and how far the time is from it toward the next. */
  function split(time) {
    const x = THREE.MathUtils.clamp(time * fps, 0, frames - 1);
    const frame = Math.min(Math.floor(x), Math.max(frames - 2, 0));
    return [frame, frames > 1 ? x - frame : 0];
  }

  /** Stretch tendon segments between the ends of their paths; unused ones hide. */
  function stretch(frame, a) {
    const count = segments.length;
    segments.forEach((segment, k) => {
      const here = (frame * count + k) * 6;
      const next = here + count * 6 * (a > 0 ? 1 : 0);
      ends[0].fromArray(paths, here).lerp(along.fromArray(paths, next), a);
      ends[1].fromArray(paths, here + 3).lerp(along.fromArray(paths, next + 3), a);
      along.subVectors(ends[1], ends[0]);
      const length = along.length();
      segment.visible = length > 1e-9;
      if (!segment.visible) return;
      segment.position.copy(ends[0]);
      segment.quaternion.setFromUnitVectors(up, along.divideScalar(length));
      segment.scale.set(segment.userData.width, length, segment.userData.width);
    });
  }

  return {
    focus,
    pose(time) {
      const [frame, a] = split(time);
      const count = moving.length;
      for (let k = 0; k < count; k++) blend(moving[k], poses, (frame * count + k) * 7, count * 7, a);
      for (const skin of skins) skin.update();
      stretch(frame, a);
      const next = 3 * Math.min(frame + 1, frames - 1);
      focus.fromArray(foci, 3 * frame).lerp(along.fromArray(foci, next), a);
    },
    view(camera, time) {
      const [frame, a] = split(time);
      blend(camera, cameras, 7 * frame, 7, a);
    },
  };
}
