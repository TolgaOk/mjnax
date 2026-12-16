import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gzipSync } from 'node:zlib';
import { dequantize, open, unpack } from '../src/page.mjs';

const pack = bytes => gzipSync(bytes).toString('base64');

test('unpack reads gzip in base64, around whitespace', async () => {
  const bytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 7) % 256);
  const data = await unpack(`\n  ${pack(bytes)}\n`);
  assert.deepEqual(new Uint8Array(data), bytes);
});

test('open parses the blocks and reads arrays by ref', async () => {
  const floats = new Float32Array([0.5, -1, 2, 3.25, 4, 5]);
  const shorts = new Uint16Array([1, 65535, 7, 9]);
  const bytes = new Uint8Array(floats.byteLength + shorts.byteLength);
  bytes.set(new Uint8Array(floats.buffer), 0);
  bytes.set(new Uint8Array(shorts.buffer), floats.byteLength);
  const blocks = {
    scene: JSON.stringify({
      name: 'clip',
      a: { dtype: 'float32', offset: 0, shape: [2, 3] },
      b: { dtype: 'uint16', offset: 24, shape: [4] },
    }),
    look: JSON.stringify({ sun: 2 }),
    data: pack(bytes),
  };
  const page = await open({ getElementById: id => ({ textContent: blocks[id] }) });
  assert.equal(page.scene.name, 'clip');
  assert.deepEqual(page.look, { sun: 2 });
  assert.deepEqual(page.array(page.scene.a), floats);
  assert.deepEqual(page.array(page.scene.b), shorts);
});

test('dequantize maps 0 and 65535 to the low and high corners, per axis', () => {
  const position = dequantize(new Uint16Array([0, 0, 0, 65535, 65535, 65535, 32768, 0, 65535]), [-1, 0, 2], [1, 4, 3]);
  assert.deepEqual(Array.from(position.slice(0, 6)), [-1, 0, 2, 1, 4, 3]);
  assert.ok(Math.abs(position[6]) < 1e-4);
  assert.equal(position[7], 0);
  assert.equal(position[8], 3);
});
