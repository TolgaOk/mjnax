import assert from 'node:assert/strict';
import { test } from 'node:test';
import { deform, inflate, normals } from '../src/skin.mjs';

const close = (actual, expected) => {
  expected.forEach((x, i) => {
    assert.ok(Math.abs(actual[i] - x) < 1e-9, `${i}: ${actual[i]} != ${x}`);
  });
};
const IDENTITY = [0, 0, 0, 1, 0, 0, 0];
const QUARTER = [Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // a quarter turn about z

test('a bone carries its vertices along its motion since its bind pose', () => {
  const out = new Float64Array(6);
  const rest = [1, 0, 0, 0, 2, 0];
  deform(out, rest, [1, 0, 0, ...QUARTER], IDENTITY, [2], [0, 1], [1, 1]);
  close(out, [1, 1, 0, -1, 0, 0]);
});

test('a bone at its bind pose leaves its vertices where they are', () => {
  const out = new Float64Array(3);
  const pose = [0.3, -0.2, 1, ...QUARTER];
  deform(out, [0.5, 0.4, 0.1], pose, pose, [1], [0], [1]);
  close(out, [0.5, 0.4, 0.1]);
});

test('vertices of several bones take the weighted sum', () => {
  const out = new Float64Array(3);
  const poses = [...IDENTITY, 2, 0, 0, 1, 0, 0, 0];
  deform(out, [0, 1, 0], poses, [...IDENTITY, ...IDENTITY], [1, 1], [0, 0], [0.25, 0.75]);
  close(out, [1.5, 1, 0]);
});

test('normals sum the area-weighted normals of their triangles', () => {
  const out = new Float64Array(12);
  const position = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
  normals(out, position, [0, 1, 2, 0, 3, 1]);
  close(out.slice(6, 9), [0, 0, 1]);
  close(out.slice(9, 12), [0, 1, 0]);
  close(out.slice(0, 3), [0, Math.SQRT1_2, Math.SQRT1_2]);
});

test('inflate pushes vertices along their normals', () => {
  const position = [0, 0, 0];
  inflate(position, [0, 0, 1], 0.1);
  close(position, [0, 0, 0.1]);
});
