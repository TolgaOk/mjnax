/**
 * Skins as MuJoCo deforms them: each vertex moves to the weighted sum, over its bones, of where
 * each bone's motion since its bind pose takes it; a normal sums the normals of the vertex's
 * triangles, weighted by area; and `inflate` pushes vertices along their normals. Poses are a
 * position (x, y, z), then an orientation (w, x, y, z), as in MuJoCo.
 */

/**
 * Write into `out` the vertices `rest` (xyz triples in the bind pose) moved by bones whose
 * bodies are at `poses` and were at `bind` (7 numbers per bone). Bone b moves `count[b]`
 * vertices, listed bone after bone in `vertex`, each with its `weight`.
 */
export function deform(out, rest, poses, bind, count, vertex, weight) {
  out.fill(0);
  let k = 0;
  for (let b = 0; b < count.length; b++) {
    const p = 7 * b;
    // The turn since the bind pose: the body's orientation times the bind orientation's inverse.
    const [aw, ax, ay, az] = [poses[p + 3], poses[p + 4], poses[p + 5], poses[p + 6]];
    const [bw, bx, by, bz] = [bind[p + 3], -bind[p + 4], -bind[p + 5], -bind[p + 6]];
    const w = aw * bw - ax * bx - ay * by - az * bz;
    const x = aw * bx + ax * bw + ay * bz - az * by;
    const y = aw * by - ax * bz + ay * bw + az * bx;
    const z = aw * bz + ax * by - ay * bx + az * bw;
    const m00 = 1 - 2 * (y * y + z * z);
    const m01 = 2 * (x * y - w * z);
    const m02 = 2 * (x * z + w * y);
    const m10 = 2 * (x * y + w * z);
    const m11 = 1 - 2 * (x * x + z * z);
    const m12 = 2 * (y * z - w * x);
    const m20 = 2 * (x * z - w * y);
    const m21 = 2 * (y * z + w * x);
    const m22 = 1 - 2 * (x * x + y * y);
    // The shift that takes the bind position to the body's position after the turn.
    const [px, py, pz] = [bind[p], bind[p + 1], bind[p + 2]];
    const tx = poses[p] - (m00 * px + m01 * py + m02 * pz);
    const ty = poses[p + 1] - (m10 * px + m11 * py + m12 * pz);
    const tz = poses[p + 2] - (m20 * px + m21 * py + m22 * pz);
    for (const end = k + count[b]; k < end; k++) {
      const v = 3 * vertex[k];
      const s = weight[k];
      const [rx, ry, rz] = [rest[v], rest[v + 1], rest[v + 2]];
      out[v] += s * (m00 * rx + m01 * ry + m02 * rz + tx);
      out[v + 1] += s * (m10 * rx + m11 * ry + m12 * rz + ty);
      out[v + 2] += s * (m20 * rx + m21 * ry + m22 * rz + tz);
    }
  }
}

/** Write into `out` the unit normals of the vertices `position` of the triangles `index`. */
export function normals(out, position, index) {
  out.fill(0);
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [3 * index[f], 3 * index[f + 1], 3 * index[f + 2]];
    const [ux, uy, uz] = [
      position[b] - position[a],
      position[b + 1] - position[a + 1],
      position[b + 2] - position[a + 2],
    ];
    const [vx, vy, vz] = [
      position[c] - position[a],
      position[c + 1] - position[a + 1],
      position[c + 2] - position[a + 2],
    ];
    const [nx, ny, nz] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    for (const v of [a, b, c]) {
      out[v] += nx;
      out[v + 1] += ny;
      out[v + 2] += nz;
    }
  }
  for (let v = 0; v < out.length; v += 3) {
    const length = Math.max(Math.hypot(out[v], out[v + 1], out[v + 2]), 1e-12);
    out[v] /= length;
    out[v + 1] /= length;
    out[v + 2] /= length;
  }
}

/** Push the vertices `position` a distance along their unit `normal`. */
export function inflate(position, normal, distance) {
  for (let i = 0; i < position.length; i++) position[i] += distance * normal[i];
}
