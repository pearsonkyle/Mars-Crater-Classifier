// Reading the user's image in the browser. Nothing is uploaded: files are read locally.
// PNG, JPEG, WebP and GIF through the browser's decoder (grey level = mean of R, G, B); TIFF
// (uncompressed, single band) through core/tiff.js; JPEG 2000 (HiRISE .JP2) through OpenJPEG in a worker.
import { readTiff } from "../core/tiff.js";

export const MAX_PIXELS = 64e6; // larger images are reduced (JP2) or refused (others)

const ext = (name) => name.toLowerCase().split(".").pop();

/** {width, height, data: Float64Array, pixel_m (from GeoTIFF or null), note} */
export async function readImage(file, { reduce = null } = {}) {
  const e = ext(file.name);
  if (e === "jp2" || e === "j2k" || e === "jpx") return readJp2(file, reduce);
  if (e === "tif" || e === "tiff") {
    const t = readTiff(await file.arrayBuffer());
    if (t.width * t.height > MAX_PIXELS) throw new Error("image larger than 64 Mpixel: crop it first");
    return { ...t, note: "" };
  }
  const bmp = await createImageBitmap(file);
  if (bmp.width * bmp.height > MAX_PIXELS) throw new Error("image larger than 64 Mpixel: crop it first");
  const cv = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = cv.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
  const data = new Float64Array(bmp.width * bmp.height);
  for (let i = 0; i < data.length; i++) data[i] = (rgba[4 * i] + rgba[4 * i + 1] + rgba[4 * i + 2]) / 3;
  return { width: bmp.width, height: bmp.height, data, pixel_m: null, note: "" };
}

function readJp2(file, reduce) {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("../workers/jp2.worker.js", import.meta.url));
    w.onmessage = (ev) => {
      w.terminate();
      const m = ev.data;
      if (m.error) return reject(new Error(`JPEG 2000: ${m.error}`));
      resolve({
        width: m.width, height: m.height, data: m.pixels, pixel_m: null, reduce: m.reduce,
        note: m.reduce ? `Read at 1/${2 ** m.reduce} of full resolution (${m.fullWidth} × ${m.fullHeight}); the pixel scale was multiplied by ${2 ** m.reduce}.` : "",
      });
    };
    w.onerror = (err) => { w.terminate(); reject(new Error(err.message || "JPEG 2000 decoder failed")); };
    file.arrayBuffer().then((buffer) => w.postMessage({ buffer, reduce, maxPixels: 24e6 }, [buffer]));
  });
}

/** Grey levels stretched between the 0.5 and 99.5 percentiles, as RGBA for display. */
export function displayRgba(data, width, height, valid = null) {
  const sample = [];
  const step = Math.max(1, Math.floor(data.length / 200000));
  for (let i = 0; i < data.length; i += step) if (!valid || valid[i]) sample.push(data[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.005)] ?? 0, hi = sample[Math.floor(sample.length * 0.995)] ?? 1;
  const out = new Uint8ClampedArray(width * height * 4);
  const s = 255 / Math.max(hi - lo, 1e-12);
  for (let i = 0; i < data.length; i++) {
    const v = valid && !valid[i] ? 0 : (data[i] - lo) * s;
    out[4 * i] = out[4 * i + 1] = out[4 * i + 2] = v; out[4 * i + 3] = 255;
  }
  return out;
}

/** Pixels equal to 0 in an image with many of them (map-projected margins) are taken as no data. */
export function noDataMask(data) {
  let zeros = 0;
  for (const v of data) if (v === 0) zeros++;
  if (zeros < data.length * 0.01) return null;
  const m = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i++) m[i] = data[i] !== 0 ? 1 : 0;
  return m;
}

/** Crop rows/cols of an image record. */
export function cropImage(im, r0, c0, h, w) {
  const data = new Float64Array(h * w);
  for (let y = 0; y < h; y++) data.set(im.data.subarray((r0 + y) * im.width + c0, (r0 + y) * im.width + c0 + w), y * w);
  return { ...im, width: w, height: h, data };
}
