/**
 * Controls of the viewer, adapted from the research-figures skill (controls.mjs):
 *   panel     a control panel built from a spec (select, range, segmented, switches, buttons)
 *   scrubber  play/pause plus a slider over frames, timed by animation frames
 */
import * as d3 from 'd3-selection';

/**
 * Control panel template. Describe the controls and get the house-style markup, wiring, state and Reset.
 *   panel(el, spec, onChange, { vertical })  →  { state, set(key, value), reset() }
 * spec entries:
 *   { type: 'group', label }
 *   { type: 'select', key, label, options: [v | {value, label}], value }
 *   { type: 'range', key, label, min, max, step, value, format }
 *   { type: 'segmented', key, label, options, value }
 *   { type: 'switches', items: [{ key, label, value }] }
 *   { type: 'buttons', items: [{ label, action: 'reset' | (state, panel) => void }] }
 * onChange(state, key) runs after every change; key is 'reset' after Reset.
 */
export function panel(el, spec, onChange, { vertical = false } = {}) {
  const state = {}, defaults = {}, setters = {};
  const root = d3.select(el).classed('panel', true).classed('vertical', vertical);
  const emit = key => onChange({ ...state }, key);
  const opt = o => (typeof o === 'object' ? o : { value: o, label: String(o) });
  const field = (label, cls = '') => root.append('label').attr('class', `field ${cls}`).text(label);
  for (const c of spec) {
    if (c.type === 'group') { root.append('div').attr('class', 'group').text(c.label); continue; }
    if (c.type === 'select') {
      const sel = field(c.label, 'wide').append('select').attr('name', c.key);
      sel.selectAll('option').data(c.options.map(opt)).join('option').attr('value', o => o.value).text(o => o.label);
      setters[c.key] = v => sel.property('value', v);
      sel.on('change', () => { state[c.key] = sel.property('value'); emit(c.key); });
    } else if (c.type === 'range') {
      const f = c.format ?? (v => v), lab = field(c.label, 'range'), out = lab.append('output');
      const input = lab.append('input').attr('type', 'range').attr('name', c.key)
        .attr('min', c.min).attr('max', c.max).attr('step', c.step ?? 'any');
      setters[c.key] = v => { input.property('value', v); out.text(f(v)); };
      input.on('input', () => { state[c.key] = +input.property('value'); out.text(f(state[c.key])); emit(c.key); });
    } else if (c.type === 'segmented') {
      const wrap = root.append('div').attr('class', 'field').text(c.label);
      const fs = wrap.append('div').attr('class', 'segmented').attr('role', 'radiogroup').attr('aria-label', c.label);
      const name = `seg-${c.key}`;
      const radios = fs.selectAll('label').data(c.options.map(opt)).join('label').text(o => o.label)
        .insert('input', function () { return this.firstChild; }).attr('type', 'radio').attr('name', name).attr('value', o => o.value);
      setters[c.key] = v => radios.property('checked', o => o.value === v);
      radios.on('change', (e, o) => { state[c.key] = o.value; emit(c.key); });
    } else if (c.type === 'switches') {
      const fs = root.append('fieldset').attr('class', 'choices');
      for (const it of c.items) {
        const lab = fs.append('label').text(it.label);
        const input = lab.insert('input', function () { return this.firstChild; })
          .attr('type', 'checkbox').attr('role', 'switch').attr('name', it.key);
        setters[it.key] = v => input.property('checked', v);
        input.on('change', () => { state[it.key] = input.property('checked'); emit(it.key); });
        state[it.key] = defaults[it.key] = it.value ?? true;
      }
      continue;
    } else if (c.type === 'buttons') {
      const row = root.append('div').attr('class', 'buttons');
      for (const b of c.items) row.append('button').attr('type', 'button').text(b.label)
        .on('click', () => (b.action === 'reset' ? api.reset() : b.action(state, api)));
      continue;
    }
    state[c.key] = defaults[c.key] = c.value;
  }
  for (const [k, v] of Object.entries(state)) setters[k]?.(v);
  const api = {
    state,
    set(key, value) { state[key] = value; setters[key]?.(value); emit(key); },
    reset() { Object.assign(state, defaults); for (const [k, v] of Object.entries(state)) setters[k]?.(v); emit('reset'); },
  };
  return api;
}

/**
 * Play/pause and a slider over `count` frames, advanced on animation frames at `rate()` frames per second.
 *   scrubber(el, { count, rate, format, onInput })  →  { set(i), play(), stop(), frame() }
 */
export function scrubber(el, { count, rate, format = i => i, onInput }) {
  const root = d3.select(el).classed('scrubber', true);
  const play = root.append('button').attr('type', 'button').attr('class', 'play').attr('aria-label', 'Play');
  const range = root.append('input').attr('type', 'range').attr('name', 'frame')
    .attr('min', 0).attr('max', count - 1).attr('step', 1).attr('value', 0);
  const out = root.append('output');
  let request = null, start = 0, from = 0, current = 0;
  const icon = playing => play.html(playing
    ? '<svg viewBox="0 0 16 16"><rect x="4" y="3" width="3" height="10" rx="1"/><rect x="9" y="3" width="3" height="10" rx="1"/></svg>'
    : '<svg viewBox="0 0 16 16"><path d="M5 3.2v9.6a.6.6 0 0 0 .9.5l7.6-4.8a.6.6 0 0 0 0-1L5.9 2.7a.6.6 0 0 0-.9.5z"/></svg>').attr('aria-label', playing ? 'Pause' : 'Play');
  const set = i => {
    current = i;
    range.property('value', i); out.text(format(i)); onInput(i);
  };
  const tick = now => {
    const i = (from + Math.floor(((now - start) / 1000) * rate())) % count;
    if (i !== current) set(i);
    request = requestAnimationFrame(tick);
  };
  const api = {
    set(i) { if (request) { from = i; start = performance.now(); } set(i); },
    play() { if (request) return; from = current; start = performance.now(); icon(true); request = requestAnimationFrame(tick); },
    stop() { cancelAnimationFrame(request); request = null; icon(false); },
    retime() { if (request) { from = current; start = performance.now(); } },
    frame: () => current,
    playing: () => request !== null,
  };
  play.on('click', () => (request ? api.stop() : api.play()));
  range.on('input', () => { api.stop(); set(+range.property('value')); });
  icon(false); set(0);
  return api;
}
