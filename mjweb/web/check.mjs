/**
 * Headless check of written pages, adapted from the research-figures skill (check.mjs): web and phone
 * screenshots at a fixed frame, the frame alone, and every console error. Exits 1 on errors.
 *   node check.mjs <page.html | url>... [--out shots] [--frame 0.5] [--steps steps.js]
 * --frame: the frame to show, as a fraction of the clip. --steps: a JS file whose body runs in the page
 * after the web screenshot, e.g. to click controls; it may `await`, and a throw is reported as an error.
 * Needs Node 22+ and Chrome (override with CHROME=...).
 */
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const argv = process.argv.slice(2);
const flag = (name, fallback) => (argv.includes(`--${name}`) ? argv[argv.indexOf(`--${name}`) + 1] : fallback);
const pages = argv.filter((a, i) => !a.startsWith('--') && !argv[i - 1]?.startsWith('--'));
if (!pages.length) {
  console.error('usage: node check.mjs <page.html | url>... [--out shots] [--frame 0.5] [--steps steps.js]');
  process.exit(2);
}
const out = flag('out', 'shots');
const fraction = +flag('frame', '0.5');
const steps = flag('steps', null);
const chromePath = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(
  chromePath,
  [
    '--headless=new',
    '--hide-scrollbars',
    '--use-angle=metal',
    '--enable-gpu',
    '--ignore-gpu-blocklist',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), 'viewer-check-'))}`,
    'about:blank',
  ],
  { stdio: 'ignore' },
);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try {
    target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page');
  } catch {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0;
const errors = [];
const pending = new Map();
ws.addEventListener('message', e => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) {
    pending.get(m.id)(m.result);
    pending.delete(m.id);
  }
  if (m.method === 'Runtime.exceptionThrown')
    errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error')
    errors.push(m.params.args.map(a => a.value ?? a.description).join(' '));
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error')
    errors.push(`${m.params.entry.text} ${m.params.entry.url ?? ''}`);
});
const send = (method, params = {}) =>
  new Promise(r => {
    const i = ++id;
    pending.set(i, r);
    ws.send(JSON.stringify({ id: i, method, params }));
  });
async function run(js) {
  const r = await send('Runtime.evaluate', { expression: js, awaitPromise: true, returnByValue: true });
  if (r?.exceptionDetails) {
    errors.push(`script: ${r.exceptionDetails.exception?.description ?? r.exceptionDetails.text}`);
    return undefined;
  }
  return r?.result?.value;
}
await send('Runtime.enable');
await send('Log.enable');
await send('Page.enable');
mkdirSync(out, { recursive: true });

async function load(url, width, height) {
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 2, mobile: width < 600 });
  await send('Page.navigate', { url });
  const start = performance.now();
  for (let i = 0; i < 150 && !(await run('window.viewer?.ready === true')); i++) await sleep(200);
  const loaded = performance.now() - start;
  await run(`viewer.show(Math.round(${fraction} * (viewer.frames - 1)))`);
  await sleep(300);
  return loaded;
}
async function shot(name) {
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(out, `${name}.png`), Buffer.from(data, 'base64'));
}

for (const page of pages) {
  const url = /^[a-z]+:/.test(page) ? page : pathToFileURL(resolve(page)).href;
  const name = basename(page).replace(/\.html$/, '');
  const before = errors.length;
  const loaded = await load(url, 1100, 820);
  await shot(`${name}-web`);
  const frame = await run('viewer.png()');
  if (frame) writeFileSync(join(out, `${name}-frame.png`), Buffer.from(frame.split(',')[1], 'base64'));
  const timing = await run(
    `(() => { const t = performance.now(); for (let i = 0; i < 20; i++) viewer.show(i % viewer.frames); return (performance.now() - t) / 20; })()`,
  );
  if (steps) {
    await run(`(async () => { ${readFileSync(steps, 'utf8')} })()`);
    await sleep(300);
    await shot(`${name}-steps`);
  }
  await load(url, 390, 844);
  await shot(`${name}-phone`);
  console.log(
    `${name}: ready in ${(loaded / 1000).toFixed(1)} s, ${timing?.toFixed(1)} ms/frame${errors.length > before ? ' — ERRORS' : ''}`,
  );
}
console.log(errors.length ? `errors:\n${[...new Set(errors)].join('\n')}` : 'console: clean');
ws.close();
chrome.kill();
process.exit(errors.length ? 1 : 0);
