import assert from 'node:assert/strict';
import { test } from 'node:test';
import { hold, indexer, palette } from '../src/palette.mjs';

const pixels = colours => Uint8ClampedArray.from(colours.flatMap(([r, g, b]) => [r, g, b, 255]));
const key = ([r, g, b]) => `${r},${g},${b}`;

test('palette keeps every colour when there are fewer than its size', () => {
  const colours = [
    [255, 0, 0],
    [0, 128, 0],
    [10, 20, 30],
    [250, 250, 250],
  ];
  const image = pixels(Array.from({ length: 300 }, (_, i) => colours[i % 4]));
  const result = palette(image, 16, 1);
  assert.deepEqual(new Set(result.map(key)), new Set(colours.map(key)));
});

test('palette splits a fine gradient into even steps', () => {
  const image = pixels(Array.from({ length: 256 }, (_, v) => [v, v, v]));
  const greys = palette(image, 16, 1)
    .map(([r]) => r)
    .sort((a, b) => a - b);
  assert.equal(greys.length, 16);
  const steps = greys.slice(1).map((v, i) => v - greys[i]);
  assert.ok(steps.every(step => step === 16));
});

test('palette never gives more colours than its size', () => {
  const image = pixels(Array.from({ length: 4096 }, (_, i) => [i % 256, (i * 3) % 256, (i * 7) % 256]));
  assert.ok(palette(image, 255).length <= 255);
});

test('indexer finds the nearest colour of each pixel', () => {
  const colours = [
    [0, 0, 0],
    [255, 255, 255],
    [255, 0, 0],
  ];
  const index = indexer(colours);
  const image = pixels([
    [10, 10, 10],
    [240, 250, 245],
    [200, 30, 20],
    [10, 10, 10],
  ]);
  assert.deepEqual(Array.from(index(image)), [0, 1, 2, 0]);
});

test('hold copies everything first, then only changes larger than 3', () => {
  const shown = new Uint8ClampedArray(12);
  const kept = new Uint8Array(3);
  hold(
    pixels([
      [100, 100, 100],
      [0, 0, 0],
      [50, 60, 70],
    ]),
    shown,
    kept,
    true,
  );
  assert.deepEqual(Array.from(kept), [0, 0, 0]);
  assert.deepEqual(Array.from(shown), [100, 100, 100, 255, 0, 0, 0, 255, 50, 60, 70, 255]);
  hold(
    pixels([
      [103, 97, 100],
      [0, 0, 4],
      [50, 60, 70],
    ]),
    shown,
    kept,
  );
  assert.deepEqual(Array.from(kept), [1, 0, 1]);
  assert.deepEqual(Array.from(shown), [100, 100, 100, 255, 0, 0, 4, 255, 50, 60, 70, 255]);
});
