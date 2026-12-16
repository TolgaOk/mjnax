/**
 * The blocks of a page that mjweb writes: #scene (what to draw, with arrays as refs {dtype,
 * offset, shape} into #data), #look (where the panel starts) and #data (the gzip of the arrays,
 * in base64).
 */

const ARRAYS = { float32: Float32Array, uint16: Uint16Array, uint32: Uint32Array, int16: Int16Array };

/** The bytes of gzip data in base64. */
export async function unpack(text) {
  const binary = atob(text.trim());
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

/** The page's scene and look, and `array(ref)`, the typed array of a ref into the page's data. */
export async function open(document) {
  const block = id => document.getElementById(id).textContent;
  const data = await unpack(block('data'));
  return {
    scene: JSON.parse(block('scene')),
    look: JSON.parse(block('look')),
    array: ref =>
      new ARRAYS[ref.dtype](
        data,
        ref.offset,
        ref.shape.reduce((a, b) => a * b, 1),
      ),
  };
}

/** Positions from xyz triples quantized to 0..65535 within `low` and `high`. */
export function dequantize(quantized, low, high) {
  const position = new Float32Array(quantized.length);
  for (let i = 0; i < quantized.length; i++) {
    const k = i % 3;
    position[i] = low[k] + (quantized[i] / 65535) * (high[k] - low[k]);
  }
  return position;
}
