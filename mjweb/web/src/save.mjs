/**
 * Files saved from the page: GIFs (50 fps, the most that GIF delays allow) and MP4s (60 fps) of
 * the clip, drawn frame by frame at exact times and encoded in the browser, and downloads.
 */
import { GIFEncoder } from 'gifenc';
import { BufferTarget, CanvasSource, canEncodeVideo, Mp4OutputFormat, Output, QUALITY_HIGH } from 'mediabunny';
import { hold, indexer, palette } from './palette.mjs';

const SAMPLES = 12;

const tick = () => new Promise(resolve => setTimeout(resolve));

/**
 * A looping GIF of `count` frames: one palette for the whole clip, from frames sampled across
 * it, and pixels that `hold` keeps stored as see-through so that only changes take space.
 */
async function gif(canvas, count, fps, draw, progress) {
  const { width, height } = canvas;
  const area = width * height;
  const pixels = time => draw(time).getImageData(0, 0, width, height).data;
  const samples = Math.min(count, SAMPLES);
  const pool = new Uint8ClampedArray(samples * area * 4);
  for (let s = 0; s < samples; s++) {
    const k = Math.round((s * (count - 1)) / Math.max(samples - 1, 1));
    pool.set(pixels(k / fps), s * area * 4);
  }
  const colours = palette(pool, 255);
  const clear = colours.length;
  const index = indexer(colours);
  colours.push([0, 0, 0]);
  const encoder = GIFEncoder();
  const shown = new Uint8ClampedArray(area * 4);
  const kept = new Uint8Array(area);
  for (let k = 0; k < count; k++) {
    hold(pixels(k / fps), shown, kept, k === 0);
    const indices = index(shown);
    for (let p = 0; p < area; p++) if (kept[p]) indices[p] = clear;
    encoder.writeFrame(indices, width, height, {
      palette: k === 0 ? colours : undefined,
      delay: 1000 / fps,
      transparent: k > 0,
      transparentIndex: clear,
      dispose: 1,
    });
    progress((k + 1) / count);
    await tick();
  }
  encoder.finish();
  return new Blob([encoder.bytes()], { type: 'image/gif' });
}

/** An H.264 MP4 of `count` frames, encoded by the browser. */
async function mp4(canvas, count, fps, draw, progress) {
  const { width, height } = canvas;
  if (!(await canEncodeVideo('avc', { width, height }))) throw new Error('this browser cannot encode H.264 video');
  const target = new BufferTarget();
  const file = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target });
  const source = new CanvasSource(canvas, { codec: 'avc', bitrate: QUALITY_HIGH });
  file.addVideoTrack(source, { frameRate: fps });
  await file.start();
  for (let k = 0; k < count; k++) {
    draw(k / fps);
    await source.add(k / fps, 1 / fps);
    progress((k + 1) / count);
  }
  await file.finalize();
  return new Blob([target.buffer], { type: 'video/mp4' });
}

const FORMATS = { gif: { fps: 50, write: gif }, mp4: { fps: 60, write: mp4 } };

/**
 * A clip of `duration` seconds as a `format` ('gif' or 'mp4') file of `side` by `side` pixels.
 * `draw(time, canvas)` paints the frame at a time onto the canvas and returns its 2D context;
 * `progress` gets the fraction done.
 */
export async function encode(format, side, duration, draw, progress) {
  const { fps, write } = FORMATS[format];
  const canvas = Object.assign(document.createElement('canvas'), { width: side, height: side });
  const count = Math.floor(duration * fps + 1e-6) + 1;
  return write(canvas, count, fps, time => draw(time, canvas), progress);
}

/** Download a URL as a file called `name`. */
export function download(name, url) {
  Object.assign(document.createElement('a'), { href: url, download: name }).click();
}

/**
 * `save(format, side)`: download `record(format, side, progress)` as `<name>.<format>`, one at a
 * time, with its progress, size or failure in `status`.
 */
export function saving(status, record, name) {
  let busy = false;
  return async (format, side) => {
    if (busy) return;
    busy = true;
    const tag = format.toUpperCase();
    const report = done => {
      status.textContent = `${tag} ${Math.round(100 * done)}%`;
    };
    try {
      const file = await record(format, side, report);
      const url = URL.createObjectURL(file);
      download(`${name}.${format}`, url);
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      status.textContent = `${tag} ${(file.size / 1e6).toFixed(1)} MB`;
    } catch (error) {
      status.textContent = `${tag}: ${error.message}`;
    } finally {
      busy = false;
    }
  };
}
