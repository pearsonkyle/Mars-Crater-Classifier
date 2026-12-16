// Multi-scale crater detection by normalised cross-correlation: the browser port of
// marscrater.detect (detect_craters, refine_detection, non_max_suppression). The detection pass runs
// on tiles of the resampled image so memory stays bounded; tiles overlap by the template and
// neighbourhood widths, so every score equals the whole-image one. web/test/detect.test.mjs checks
// the detections against Python's on the same scene.
import { fft2, nextPow2 } from "./fft.js";
import {
  SIZING_DEGRADATION, SUPPORT, TEMPLATE_DEGRADATION, TEMPLATE_RADII_PX, craterTemplate,
} from "./crater.js";

/** Python's round(): halves go to the even neighbour. */
export function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function median(arr) {
  const a = Float64Array.from(arr).sort();
  const n = a.length;
  if (!n) return NaN;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}

/** Robust pixel noise from horizontal differences (MAD), as marscrater.detect.noise_sigma. */
export function noiseSigma(img, ny, nx) {
  const d = new Float64Array(ny * (nx - 1));
  let k = 0;
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx - 1; x++) d[k++] = img[y * nx + x + 1] - img[y * nx + x];
  const m = median(d);
  for (let i = 0; i < d.length; i++) d[i] = Math.abs(d[i] - m);
  return (1.4826 * median(d)) / Math.SQRT2;
}

export function scaleFactor(radiusPx, target) {
  return 2 ** Math.floor(Math.log2(radiusPx / target));
}

/** Size of an ny x nx image resampled by `factor` (block mean >= 1, bilinear upsampling < 1). */
export function levelShape(ny, nx, factor) {
  if (factor >= 1) { const f = pyRound(factor); return [Math.floor(ny / f), Math.floor(nx / f)]; }
  const n = pyRound(1 / factor);
  return [ny * n, nx * n];
}

/**
 * Rows r0..r0+h and columns c0..c0+w of the image resampled by `factor`, as marscrater.detect.resample
 * would give for the whole image.
 */
export function resampleRegion(img, ny, nx, factor, r0, c0, h, w) {
  const out = new Float64Array(h * w);
  if (factor >= 1) {
    const f = pyRound(factor), inv = 1 / (f * f);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let s = 0;
        const by = (r0 + y) * f, bx = (c0 + x) * f;
        for (let i = 0; i < f; i++) for (let j = 0; j < f; j++) s += img[(by + i) * nx + bx + j];
        out[y * w + x] = s * inv;
      }
    return out;
  }
  const n = pyRound(1 / factor);
  const axis = (j, size) => {
    const pos = Math.min(Math.max((j + 0.5) / n - 0.5, 0), size - 1);
    const lo = size > 1 ? Math.min(Math.floor(pos), size - 2) : 0;
    return [lo, Math.min(lo + 1, size - 1), pos - lo];
  };
  const cols = [];
  for (let x = 0; x < w; x++) cols.push(axis(c0 + x, nx));
  for (let y = 0; y < h; y++) {
    const [ra, rb, fr] = axis(r0 + y, ny);
    for (let x = 0; x < w; x++) {
      const [ca, cb, fc] = cols[x];
      const top = img[ra * nx + ca] * (1 - fr) + img[rb * nx + ca] * fr;
      const bot = img[ra * nx + cb] * (1 - fr) + img[rb * nx + cb] * fr;
      out[y * w + x] = top * (1 - fc) + bot * fc;
    }
  }
  return out;
}

/** Whole-array resample (used on crops, as Python's refine and features do). */
export function resample(img, ny, nx, factor) {
  const [h, w] = levelShape(ny, nx, factor);
  return { data: resampleRegion(img, ny, nx, factor, 0, 0, h, w), ny: h, nx: w };
}

/** Integral image with a zero first row and column: (ny+1) x (nx+1). */
function integral(a, ny, nx, square) {
  const s = new Float64Array((ny + 1) * (nx + 1));
  for (let y = 0; y < ny; y++) {
    let row = 0;
    for (let x = 0; x < nx; x++) {
      const v = a[y * nx + x];
      row += square ? v * v : v;
      s[(y + 1) * (nx + 1) + x + 1] = s[y * (nx + 1) + x + 1] + row;
    }
  }
  return s;
}

const boxAt = (s, nx, y0, x0, y1, x1) =>
  s[y1 * (nx + 1) + x1] - s[y0 * (nx + 1) + x1] - s[y1 * (nx + 1) + x0] + s[y0 * (nx + 1) + x0];

/**
 * NCC and amplitude of several templates over a tile (ny x nx), valid where the window is inside the
 * tile. Two real templates share one complex FFT.
 */
export function correlateTile(tile, ny, nx, templates) {
  const side = Math.max(...templates.map((t) => t.side));
  const N = nextPow2(Math.max(ny, nx) + side);
  const are = new Float64Array(N * N), aim = new Float64Array(N * N);
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) are[y * N + x] = tile[y * nx + x];
  fft2(are, aim, N, N);
  const s1 = integral(tile, ny, nx, false), s2 = integral(tile, ny, nx, true);
  const out = [];
  for (let p = 0; p < templates.length; p += 2) {
    const pair = templates.slice(p, p + 2);
    const re = new Float64Array(N * N), im = new Float64Array(N * N);
    pair.forEach((t, q) => {
      const dst = q === 0 ? re : im;
      for (let y = 0; y < t.side; y++) for (let x = 0; x < t.side; x++) dst[y * N + x] = t.data[y * t.side + x];
    });
    fft2(re, im, N, N);
    const pr = new Float64Array(N * N), pi = new Float64Array(N * N);
    for (let y = 0; y < N; y++) {
      const my = (N - y) % N;
      for (let x = 0; x < N; x++) {
        const k = y * N + x, m = my * N + ((N - x) % N);
        // spectra of the two real templates from the packed transform
        const f1r = (re[k] + re[m]) / 2, f1i = (im[k] - im[m]) / 2;
        const f2r = (im[k] + im[m]) / 2, f2i = -(re[k] - re[m]) / 2;
        const ar = are[k], ai = aim[k];
        // A conj(F1) + i A conj(F2)
        const p1r = ar * f1r + ai * f1i, p1i = ai * f1r - ar * f1i;
        const p2r = ar * f2r + ai * f2i, p2i = ai * f2r - ar * f2i;
        pr[k] = p1r - p2i; pi[k] = p1i + p2r;
      }
    }
    fft2(pr, pi, N, N, true);
    pair.forEach((t, q) => {
      const c = q === 0 ? pr : pi, th = t.half, n = t.side * t.side;
      const ncc = new Float64Array(ny * nx), amp = new Float64Array(ny * nx);
      for (let y = th; y < ny - th; y++)
        for (let x = th; x < nx - th; x++) {
          const num = c[(y - th) * N + (x - th)];
          const a = boxAt(s1, nx, y - th, x - th, y + th + 1, x + th + 1);
          const b = boxAt(s2, nx, y - th, x - th, y + th + 1, x + th + 1);
          ncc[y * nx + x] = num / Math.sqrt(Math.max(b - (a * a) / n, 1e-12));
          amp[y * nx + x] = num;
        }
      out.push({ ncc, amp });
    });
  }
  return out;
}

/**
 * Keep the best-scoring detection among those of similar size with nearby centres
 * (marscrater.detect.non_max_suppression).
 */
export function nonMaxSuppression(dets, overlap = 0.5, maxRatio = 2.0) {
  const order = [...dets].sort((a, b) => b.score - a.score);
  const sup = new Uint8Array(order.length);
  const keep = [];
  for (let i = 0; i < order.length; i++) {
    if (sup[i]) continue;
    keep.push(order[i]);
    const di = order[i];
    for (let j = 0; j < order.length; j++) {
      const dj = order[j];
      const big = Math.max(dj.diameter_m, di.diameter_m);
      if (big / Math.min(dj.diameter_m, di.diameter_m) < maxRatio &&
          Math.hypot(dj.row - di.row, dj.col - di.col) < (overlap * big) / 2) sup[j] = 1;
    }
  }
  return keep;
}

/** NCC of `t` centred within +-search of (r, c) of a patch, by direct sums; -1 where off the patch. */
export function nccWindow(patch, t, r, c, search) {
  const { data: P, ny, nx } = patch;
  const h = t.half, n = t.side * t.side, w = 2 * search + 1;
  const out = new Float64Array(w * w).fill(-1);
  const rlo = Math.max(r - search, h), rhi = Math.min(r + search, ny - 1 - h);
  const clo = Math.max(c - search, h), chi = Math.min(c + search, nx - 1 - h);
  for (let y = rlo; y <= rhi; y++)
    for (let x = clo; x <= chi; x++) {
      let num = 0, s1 = 0, s2 = 0;
      for (let i = 0; i < t.side; i++) {
        const row = (y - h + i) * nx + x - h;
        for (let j = 0; j < t.side; j++) {
          const v = P[row + j];
          num += v * t.data[i * t.side + j]; s1 += v; s2 += v * v;
        }
      }
      out[(y - r + search) * w + (x - c + search)] = num / Math.sqrt(Math.max(s2 - (s1 * s1) / n, 1e-12));
    }
  return out;
}

/** Crop rows/cols [r0, r1) x [c0, c1) (clipped to the image) of a row-major image. */
export function crop(img, ny, nx, r0, r1, c0, c1) {
  r1 = Math.min(r1, ny); c1 = Math.min(c1, nx);
  const h = r1 - r0, w = c1 - c0, out = new Float64Array(h * w);
  for (let y = 0; y < h; y++) out.set(img.subarray((r0 + y) * nx + c0, (r0 + y) * nx + c1), y * w);
  return { data: out, ny: h, nx: w };
}

/** Patch at the detection's own scale around a detection (shared by refine and features). */
export function scalePatch(img, ny, nx, row, col, factor, pad) {
  const step = factor >= 1 ? Math.trunc(factor) : 1;
  const rlo = Math.floor(Math.max(Math.trunc(row) - pad, 0) / step) * step;
  const clo = Math.floor(Math.max(Math.trunc(col) - pad, 0) / step) * step;
  const c = crop(img, ny, nx, rlo, Math.trunc(row) + pad + 1, clo, Math.trunc(col) + pad + 1);
  const patch = resample(c.data, c.ny, c.nx, factor);
  return {
    patch, rlo, clo,
    pr: pyRound((row - rlo + 0.5) / factor - 0.5),
    pc: pyRound((col - clo + 0.5) / factor - 0.5),
  };
}

/** Refine centre and diameter on a finer grid (marscrater.detect.refine_detection). */
export function refineDetection(img, ny, nx, pixel, sun, det, radiusPx = TEMPLATE_RADII_PX[0], steps = 13) {
  const factor = scaleFactor(det.diameter_m / 2 / pixel, radiusPx);
  const px = pixel * factor;
  const scales = Array.from({ length: steps }, (_, i) => 2 ** (-0.375 + (0.75 * i) / (steps - 1)));
  const halfMax = (SUPPORT * det.diameter_m * scales[steps - 1]) / 2 / px + 1;
  const search = Math.max(2, Math.trunc(det.diameter_m / 4 / px));
  const pad = Math.ceil((halfMax + search + 1) * factor);
  const { patch, rlo, clo, pr, pc } = scalePatch(img, ny, nx, det.row, det.col, factor, pad);
  let best = null;
  const w = 2 * search + 1;
  for (const sc of scales)
    for (const kd of SIZING_DEGRADATION) {
      const dm = det.diameter_m * sc;
      const win = nccWindow(patch, craterTemplate(dm / 2 / px, sun, kd), pr, pc, search);
      let k = 0;
      for (let i = 1; i < win.length; i++) if (win[i] > win[k]) k = i;
      const y = Math.floor(k / w), x = k % w;
      if (best === null || win[k] > best.score) {
        best = {
          row: rlo + (pr - search + y + 0.5) * factor - 0.5,
          col: clo + (pc - search + x + 0.5) * factor - 0.5,
          diameter_m: dm, score: win[k], template_degradation: kd,
        };
      }
    }
  if (best === null) return det;
  return {
    row: best.row, col: best.col, diameter_m: best.diameter_m,
    score: Math.max(det.score, best.score),
    template_degradation: det.score >= best.score ? det.template_degradation : best.template_degradation,
    snr: det.snr,
  };
}


/** Check detection options; throws RangeError with a message for the user. */
export function checkOptions(pixel, dMin, dMax, threshold) {
  if (!(pixel > 0)) throw new RangeError("pixel scale must be a positive number of metres");
  if (!(dMin > 0 && dMin < dMax)) throw new RangeError("need 0 < D min < D max");
  if (!(threshold > -1 && threshold < 1)) throw new RangeError("threshold must be in (-1, 1)");
}

/** Image with invalid pixels (mask 0) replaced by the median of the valid ones, as Python does. */
export function fillInvalid(img, valid) {
  if (!valid) return img;
  const vals = [];
  for (let i = 0; i < img.length; i++) if (valid[i]) vals.push(img[i]);
  const m = median(vals);
  return img.map((v, i) => (valid[i] ? v : m));
}

/**
 * The correlation pass of detectCraters: local maxima of every scale, before suppression and
 * refinement. `tiles(i)` chooses which of the numbered tiles to run (for a pool of workers);
 * `tileCount` in the result is the number of tiles in all. Each maximum carries `key`, its place in
 * the order Python finds them, so passes run in pieces can be merged with sortPass.
 */
export function detectionPass(img, ny, nx, pixel, sun, opts = {}) {
  const {
    dMin = 20, dMax = 1000, threshold = 0.35, valid = null, snrMin = 5, noise = null,
    progress = null, tile: TILE = 900, tiles = null,
  } = opts;
  checkOptions(pixel, dMin, dMax, threshold);
  const R = TEMPLATE_RADII_PX, K = TEMPLATE_DEGRADATION;
  const baseNoise = noise ?? noiseSigma(img, ny, nx);
  const levels = [];
  let level = Math.max(Math.min(0, Math.floor(Math.log2(dMin / (2 * R[0] * pixel)))), -2);
  for (;; level++) {
    const factor = 2 ** level, px = pixel * factor;
    if (2 * R[0] * px > dMax) break;
    if (2 * R[R.length - 1] * 2 ** 0.25 * px < dMin) continue;
    const [ly, lx] = levelShape(ny, nx, factor);
    if (Math.min(ly, lx) <= 2 * SUPPORT * R[R.length - 1] + 2) break;
    levels.push({ factor, px, ly, lx });
  }
  const tileCount = levels.reduce((s, l) => s + Math.ceil(l.ly / TILE) * Math.ceil(l.lx / TILE), 0);
  const mine = tiles ? Array.from({ length: tileCount }, (_, i) => tiles(i)).filter(Boolean).length : tileCount;
  let index = -1, done = 0;
  const found = [];
  levels.forEach(({ factor, px, ly, lx }, li) => {
    const sigma = baseNoise / Math.max(factor, 1);
    const radii = R.map((r, ri) => ({ r, ri })).filter(({ r }) => dMin <= 2 * r * px && 2 * r * px <= dMax);
    const bank = radii.map(({ r }) => K.map((k) => craterTemplate(r, sun, k)));
    const margin = radii.length
      ? Math.max(...bank.flat().map((t) => t.half)) + Math.max(...radii.map(({ r }) => Math.max(1, Math.trunc(r / 2)))) + 1
      : 0;
    for (let ty = 0; ty < ly; ty += TILE)
      for (let tx = 0; tx < lx; tx += TILE) {
        index++;
        if (!radii.length || (tiles && !tiles(index))) continue;
        const y0 = Math.max(ty - margin, 0), x0 = Math.max(tx - margin, 0);
        const y1 = Math.min(ty + TILE + margin, ly), x1 = Math.min(tx + TILE + margin, lx);
        const h = y1 - y0, w = x1 - x0;
        const tile = resampleRegion(img, ny, nx, factor, y0, x0, h, w);
        const maps = correlateTile(tile, h, w, bank.flat());
        radii.forEach(({ r, ri: rIndex }, ri) => {
          const th = bank[ri][0].half, half = Math.max(1, Math.trunc(r / 2));
          const score = new Float64Array(h * w), best = new Uint8Array(h * w), snr = new Float64Array(h * w);
          for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) {
              const i = y * w + x, gy = y0 + y, gx = x0 + x;
              // the whole-image map is zero within th of the image's edges
              if (gy >= th && gy < ly - th && gx >= th && gx < lx - th) {
                let b = 0;
                for (let k = 1; k < K.length; k++) if (maps[ri * K.length + k].ncc[i] > maps[ri * K.length + b].ncc[i]) b = k;
                score[i] = maps[ri * K.length + b].ncc[i]; best[i] = b; snr[i] = maps[ri * K.length + b].amp[i] / sigma;
              }
              if (!(snr[i] >= snrMin)) score[i] = -1;
            }
          for (let y = ty - y0; y < Math.min(ty + TILE, ly) - y0; y++)
            for (let x = tx - x0; x < Math.min(tx + TILE, lx) - x0; x++) {
              const v = score[y * w + x];
              if (!(v > threshold)) continue;
              let isMax = true;
              for (let dy = -half; dy <= half && isMax; dy++)
                for (let dx = -half; dx <= half; dx++) {
                  const yy = y + dy, xx = x + dx;
                  if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                  if (score[yy * w + xx] > v) { isMax = false; break; }
                }
              if (!isMax) continue;
              const gy = y0 + y, gx = x0 + x;
              const fr = (gy + 0.5) * factor - 0.5, fc = (gx + 0.5) * factor - 0.5;
              if (valid && !valid[pyRound(fr) * nx + pyRound(fc)]) continue;
              found.push({
                row: fr, col: fc, diameter_m: 2 * r * px, score: v,
                template_degradation: K[best[y * w + x]], snr: snr[y * w + x], key: [li, rIndex, gy, gx],
              });
            }
        });
        done++;
        if (progress) progress(done / mine);
      }
  });
  return { found, tileCount };
}

/** Maxima of one or several passes in the order of the Python detector. */
export function sortPass(found) {
  return [...found].sort((a, b) => {
    for (let i = 0; i < 4; i++) if (a.key[i] !== b.key[i]) return a.key[i] - b.key[i];
    return 0;
  });
}

/** Suppression, refinement and the final cut that follow the correlation pass. */
export function finishDetections(img, ny, nx, pixel, sun, found, opts = {}, refined = null) {
  const { dMin = 20, dMax = 1000, threshold = 0.35, refine = true, nmsRatio = 2 } = opts;
  let out = nonMaxSuppression(sortPass(found), 0.5, nmsRatio);
  if (refine) out = nonMaxSuppression(refined ?? out.map((d) => refineDetection(img, ny, nx, pixel, sun, d)), 0.5, nmsRatio);
  return out.filter((d) => dMin <= d.diameter_m && d.diameter_m <= dMax && d.score > threshold);
}

/**
 * Detect craters between dMin and dMax (m) in an image (Float64Array, ny x nx, row-major) of `pixel`
 * metres per pixel. Options as marscrater.detect.detect_craters (dMin, dMax, threshold, valid, refine,
 * snrMin, noise, nmsRatio); `valid` is a Uint8Array mask; `progress(fraction)` follows the tiles.
 */
export function detectCraters(img, ny, nx, pixel, sun, opts = {}) {
  img = fillInvalid(img, opts.valid);
  const { found } = detectionPass(img, ny, nx, pixel, sun, opts);
  return finishDetections(img, ny, nx, pixel, sun, found, opts);
}
