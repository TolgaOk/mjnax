import assert from 'node:assert/strict';
import { test } from 'node:test';
import { KEYS, spec } from '../src/look.mjs';

const controls = entries => entries.flatMap(c => c.items ?? [c]).filter(c => c.key);

test('every key has one control', () => {
  assert.equal(new Set(KEYS).size, KEYS.length);
  assert.deepEqual(
    controls(spec({}, [])).map(c => c.key),
    KEYS,
  );
});

test('controls start at the look', () => {
  const look = Object.fromEntries(KEYS.map((key, i) => [key, i]));
  for (const control of controls(spec(look, []))) assert.equal(control.value, look[control.key]);
});

test('rows of buttons come last', () => {
  const row = [{ label: 'Reset', action: 'reset' }];
  const entries = spec({}, [row, row]);
  assert.deepEqual(entries.slice(-2), [
    { type: 'buttons', items: row },
    { type: 'buttons', items: row },
  ]);
  assert.ok(entries.slice(0, -2).every(c => c.type !== 'buttons'));
});
