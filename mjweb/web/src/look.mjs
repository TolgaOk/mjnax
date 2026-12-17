/**
 * The panel's controls of the look, under the keys of #look (and of Python's Look), for the
 * panel of controls.mjs.
 */

const group = label => ({ type: 'group', label });
const range = (key, label, min, max, step, format) => ({ type: 'range', key, label, min, max, step, format });
const choice = (type, key, label, options) => ({ type, key, label, options });
const switches = (...items) => ({ type: 'switches', items: items.map(([key, label]) => ({ key, label })) });
const option = (value, label = `${value}`) => ({ value, label });

const decimals = digits => v => (+v).toFixed(digits);
const degrees = v => `${v}°`;
const metres = v => `${v} m`;
const times = v => `${(+v).toFixed(2)}×`;

const CONTROLS = [
  group('Light'),
  range('sun', 'Sun', 0, 8, 0.1, decimals(1)),
  range('sun_azimuth', 'Sun azimuth', -180, 180, 1, degrees),
  range('sun_elevation', 'Sun elevation', 5, 90, 1, degrees),
  range('sky', 'Sky light', 0, 5, 0.05, decimals(2)),
  range('exposure', 'Exposure', 0.2, 3, 0.05, decimals(2)),
  choice('select', 'tone_mapping', 'Tone mapping', [
    option('neutral', 'Neutral'),
    option('aces', 'ACES'),
    option('agx', 'AgX'),
    option('none', 'None'),
  ]),
  group('Shadows'),
  switches(['shadows', 'Shadows'], ['ao', 'Ambient occlusion']),
  range('softness', 'Softness', 0, 20, 0.5, decimals(1)),
  range('ao_radius', 'Occlusion radius', 0.02, 1, 0.01, decimals(2)),
  range('ao_intensity', 'Occlusion strength', 0, 2, 0.05, decimals(2)),
  group('Surfaces'),
  range('roughness', 'Roughness', 0, 1, 0.01, decimals(2)),
  range('metalness', 'Metalness', 0, 1, 0.01, decimals(2)),
  group('Scene'),
  switches(['ground', 'Ground'], ['label', 'Label']),
  range('haze_near', 'Haze from', 0, 200, 1, metres),
  range('haze_far', 'Haze to', 1, 500, 1, metres),
  group('Camera'),
  choice('segmented', 'camera', 'View', [option('bundle', 'Clip'), option('orbit', 'Orbit')]),
  range('zoom', 'Zoom', 0.5, 3, 0.05, times),
  choice('segmented', 'speed', 'Speed', [option(0.25, '¼×'), option(0.5, '½×'), option(1, '1×'), option(2, '2×')]),
  group('Save'),
  choice(
    'segmented',
    'video_size',
    'Video size',
    [240, 320, 640, 1080, 2160].map(v => option(v)),
  ),
];

/** The keys of the look, in the panel's order. */
export const KEYS = CONTROLS.flatMap(c => c.items?.map(item => item.key) ?? (c.key ? [c.key] : []));

/** The panel's spec: the controls, each starting at its value in `look`, then rows of `buttons`. */
export function spec(look, buttons) {
  const start = control => (control.key ? { ...control, value: look[control.key] } : control);
  return [
    ...CONTROLS.map(c => (c.items ? { ...c, items: c.items.map(start) } : start(c))),
    ...buttons.map(items => ({ type: 'buttons', items })),
  ];
}
