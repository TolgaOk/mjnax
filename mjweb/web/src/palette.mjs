/**
 * Colours of GIF frames: a palette by median cut on full 8-bit colours, so that gentle gradients
 * such as a sky keep their steps fine, the nearest palette colour of every pixel, and the pixels
 * that can keep the colour already shown.
 */

const CHANNEL = [16, 8, 0];
const HOLD = 3;

/** The box's range along each channel, and its widest channel. */
function measure(colours, start, end) {
  const low = [255, 255, 255];
  const high = [0, 0, 0];
  for (let k = start; k < end; k++) {
    for (let c = 0; c < 3; c++) {
      const v = (colours[k] >> CHANNEL[c]) & 255;
      if (v < low[c]) low[c] = v;
      if (v > high[c]) high[c] = v;
    }
  }
  const range = high.map((v, c) => v - low[c]);
  const axis = range.indexOf(Math.max(...range));
  return { start, end, range: range[axis], axis };
}

/** Sort colours[start:end] along a channel: rotate it to the top bits, sort as numbers, rotate back. */
function sortAlong(colours, start, end, axis) {
  const part = colours.subarray(start, end);
  const shift = 8 * axis;
  const rotate = (v, s) => ((v << s) | (v >>> (24 - s))) & 0xffffff;
  for (let k = 0; k < part.length; k++) part[k] = rotate(part[k], shift);
  part.sort();
  for (let k = 0; k < part.length; k++) part[k] = rotate(part[k], 24 - shift);
}

/**
 * Up to `size` colours for RGBA pixels: boxes of colours are split at their median along their
 * widest channel, largest first, and each box gives its mean colour.
 */
export function palette(pixels, size, step = 3) {
  const count = Math.floor(pixels.length / 4 / step);
  const colours = new Uint32Array(count);
  for (let k = 0; k < count; k++) {
    const i = 4 * k * step;
    colours[k] = (pixels[i] << 16) | (pixels[i + 1] << 8) | pixels[i + 2];
  }
  const boxes = [measure(colours, 0, count)];
  while (boxes.length < size) {
    let best = -1;
    let score = 0;
    boxes.forEach((box, b) => {
      const s = box.range * (box.end - box.start);
      if (box.end - box.start > 1 && s > score) {
        best = b;
        score = s;
      }
    });
    if (best < 0) break;
    const { start, end, axis } = boxes[best];
    const middle = (start + end) >> 1;
    sortAlong(colours, start, end, axis);
    boxes.splice(best, 1, measure(colours, start, middle), measure(colours, middle, end));
  }
  return boxes.map(({ start, end }) => {
    const sum = [0, 0, 0];
    for (let k = start; k < end; k++) for (let c = 0; c < 3; c++) sum[c] += (colours[k] >> CHANNEL[c]) & 255;
    return sum.map(v => Math.round(v / Math.max(end - start, 1)));
  });
}

/** The index of the nearest palette colour of each RGBA pixel, remembered per 7-bit colour. */
export function indexer(colours) {
  const memory = new Int16Array(1 << 21).fill(-1);
  const nearest = (r, g, b) => {
    let best = 0;
    let distance = Infinity;
    colours.forEach(([pr, pg, pb], k) => {
      const d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2;
      if (d < distance) {
        best = k;
        distance = d;
      }
    });
    return best;
  };
  return pixels => {
    const index = new Uint8Array(pixels.length / 4);
    for (let p = 0; p < index.length; p++) {
      const r = pixels[4 * p];
      const g = pixels[4 * p + 1];
      const b = pixels[4 * p + 2];
      const key = ((r >> 1) << 14) | ((g >> 1) << 7) | (b >> 1);
      if (memory[key] < 0) memory[key] = nearest(r, g, b);
      index[p] = memory[key];
    }
    return index;
  };
}

/**
 * Compare RGBA `pixels` with the `shown` ones: pixels that change by no more than HOLD in every
 * channel are marked in `kept`, the others are copied into `shown`. On the first frame, all are copied.
 */
export function hold(pixels, shown, kept, first = false) {
  for (let p = 0; p < kept.length; p++) {
    const i = 4 * p;
    const change = Math.max(
      Math.abs(pixels[i] - shown[i]),
      Math.abs(pixels[i + 1] - shown[i + 1]),
      Math.abs(pixels[i + 2] - shown[i + 2]),
    );
    kept[p] = !first && change <= HOLD ? 1 : 0;
    if (kept[p]) continue;
    shown[i] = pixels[i];
    shown[i + 1] = pixels[i + 1];
    shown[i + 2] = pixels[i + 2];
    shown[i + 3] = 255;
  }
}
