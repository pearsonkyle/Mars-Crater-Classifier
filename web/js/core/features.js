// Candidate features for the second-stage classifier and the classifier itself: the browser port of
// marscrater.features and of scikit-learn's HistGradientBoostingClassifier prediction (trees exported
// by scripts/ctx_benchmark.py export). web/test/detect.test.mjs compares both with Python.
import { TEMPLATE_DEGRADATION, craterTemplate, sample } from "./crater.js";
import { median, nccWindow, scaleFactor, scalePatch } from "./detect.js";

export const RINGS = [0, 0.5, 0.85, 1.15, 1.5];
export const SECTORS = 8;
export const BACKGROUND = [1.6, 2.4];

export function featureNames() {
  const n = TEMPLATE_DEGRADATION.map((k) => `ncc_k${k}`).concat(["snr", "log2_radius_px"]);
  for (let i = 0; i < RINGS.length - 1; i++) for (let j = 0; j < SECTORS; j++) n.push(`ring${i}_sector${j}`);
  return n.concat(["inner_contrast", "rim_contrast", "sun_axis_asymmetry", "cross_axis_asymmetry"]);
}

const nanFilter = (a) => a.filter((v) => !Number.isNaN(v));
const nanMax = (a) => { const b = nanFilter(a); return b.length ? Math.max(...b) : NaN; };
const nanMin = (a) => { const b = nanFilter(a); return b.length ? Math.min(...b) : NaN; };
const nanMean = (a) => { const b = nanFilter(a); return b.length ? b.reduce((s, v) => s + v, 0) / b.length : NaN; };

/** Feature vector of a detection (length featureNames().length); NaN where off the image. */
export function candidateFeatures(img, ny, nx, pixel, sun, det) {
  const radius = det.diameter_m / 2 / pixel;
  const out = [];
  const factor = scaleFactor(radius, 5);
  const px = pixel * factor;
  const pad = Math.ceil(((2 * radius) / factor + 3) * factor);
  const { patch, pr, pc } = scalePatch(img, ny, nx, det.row, det.col, factor, pad);
  for (const k of TEMPLATE_DEGRADATION) {
    const t = craterTemplate(det.diameter_m / 2 / px, sun, k);
    out.push(Math.max(...nccWindow(patch, t, pr, pc, 1)));
  }
  out.push(det.snr ?? NaN, Math.log2(radius));

  const sunAngle = Math.atan2(sun.towardSun[0], sun.towardSun[1]);
  const nAng = 4 * SECTORS;
  const ang = Array.from({ length: nAng }, (_, i) => sunAngle + ((i + 0.5) * 2 * Math.PI) / nAng - Math.PI / SECTORS);
  const ring = (r0, r1) => {
    const vals = [];
    let off = false;
    for (let q = 0; q < 4; q++) {
      const rad = (r0 + ((r1 - r0) * q) / 3) * radius;
      for (const a of ang) {
        const rr = det.row + rad * Math.sin(a), cc = det.col + rad * Math.cos(a);
        if (rr < 0 || cc < 0 || rr > ny - 1 || cc > nx - 1) off = true;
        vals.push([rr, cc]);
      }
    }
    return vals.map(([rr, cc]) => (off ? NaN : sample(img, ny, nx, rr, cc)));
  };
  const bg = nanFilter(ring(...BACKGROUND));
  const level = bg.length ? median(bg) : NaN;
  let spread = NaN;
  if (bg.length) {
    const m = bg.reduce((s, v) => s + v, 0) / bg.length;
    spread = Math.sqrt(bg.reduce((s, v) => s + (v - m) ** 2, 0) / bg.length);
  }
  spread = spread > 0 ? spread : 1;
  const sec = [];
  for (let i = 0; i < RINGS.length - 1; i++) {
    const s = ring(RINGS[i], RINGS[i + 1]).map((v) => (v - level) / spread);
    const row = [];
    for (let j = 0; j < SECTORS; j++) {
      let acc = 0;
      for (let q = 0; q < 4; q++) for (let u = 0; u < 4; u++) acc += s[q * nAng + j * 4 + u];
      row.push(acc / 16);
    }
    sec.push(row);
  }
  for (const row of sec) out.push(...row);
  const inner = [...sec[0], ...sec[1]];
  out.push(nanMax(inner) - nanMin(inner), nanMax(sec[2]) - nanMin(sec[2]));
  const half = SECTORS / 2, q = SECTORS / 4;
  const pick = (rows, f) => rows.flatMap((r) => r.filter((_, j) => f(j)));
  out.push(nanMean(pick(sec.slice(0, 2), (j) => j < half)) - nanMean(pick(sec.slice(0, 2), (j) => j >= half)));
  const cross = sec.slice(0, 2).map((r) => r.map((_, j) => r[(j - q + SECTORS) % SECTORS]));
  out.push(nanMean(pick(cross, (j) => j < half)) - nanMean(pick(cross, (j) => j >= half)));
  return out;
}

/** Crater probability from an exported HistGradientBoostingClassifier (binary). */
export function predictProba(model, x) {
  let raw = model.baseline;
  for (const tree of model.trees) {
    let i = 0;
    while (!tree.leaf[i]) {
      const v = x[tree.feature[i]];
      const left = Number.isNaN(v) ? tree.missingLeft[i] : v <= tree.threshold[i];
      i = left ? tree.left[i] : tree.right[i];
    }
    raw += tree.value[i];
  }
  return 1 / (1 + Math.exp(-raw));
}

// ---- standardized patch: the rock classifier's preprocessing (marscrater.features.patch_features)
export const PATCH_CELLS = 16;
export const PATCH_WINDOW = 4;

export function patchFeatureNames(cells = PATCH_CELLS) {
  const n = [];
  for (let i = 0; i < cells; i++) for (let j = 0; j < cells; j++) n.push(`patch_r${i}_c${j}`);
  return n;
}

/** Cells × cells box means over `window` diameters around `det`, sampled bilinearly at the cell
 *  centres and standardized as (x − mean) / (1 + std); equal to Python's patch_features. */
export function patchFeatures(img, ny, nx, pixel, det, window = PATCH_WINDOW, cells = PATCH_CELLS) {
  if (!(window > 0) || cells < 2 || !(pixel > 0)) throw new RangeError("need window > 0, cells >= 2, pixel > 0");
  const side = window * det.diameter_m / pixel;
  let k = Math.max(1, Math.trunc(side / cells));
  if (k % 2 === 0) k += 1;
  const h = (k - 1) / 2;
  const t = Array.from({ length: cells }, (_, i) => (cells === 1 ? 0 : -0.5 + i / (cells - 1)) * side * (1 - 1 / cells));
  const rmin = det.row + t[0], rmax = det.row + t[cells - 1], cmin = det.col + t[0], cmax = det.col + t[cells - 1];
  const r0 = Math.min(Math.max(Math.floor(rmin) - 1, 0), Math.max(ny - 2, 0));
  const c0 = Math.min(Math.max(Math.floor(cmin) - 1, 0), Math.max(nx - 2, 0));
  const r1 = Math.max(Math.min(Math.ceil(rmax) + 2, ny), r0 + 2);
  const c1 = Math.max(Math.min(Math.ceil(cmax) + 2, nx), c0 + 2);
  const H = r1 - r0 + 2 * h, W = c1 - c0 + 2 * h;
  const clamp = (v, n) => Math.min(Math.max(v, 0), n - 1);
  const sat = new Float64Array((H + 1) * (W + 1));
  for (let i = 0; i < H; i++) {
    const ry = clamp(r0 - h + i, ny);
    let run = 0;
    for (let j = 0; j < W; j++) {
      run += img[ry * nx + clamp(c0 - h + j, nx)];
      sat[(i + 1) * (W + 1) + j + 1] = sat[i * (W + 1) + j + 1] + run;
    }
  }
  const bh = r1 - r0, bw = c1 - c0, box = new Float64Array(bh * bw);
  for (let i = 0; i < bh; i++) for (let j = 0; j < bw; j++) {
    const a = (i + k) * (W + 1), b = i * (W + 1);
    box[i * bw + j] = (sat[a + j + k] - sat[b + j + k] - sat[a + j] + sat[b + j]) / (k * k);
  }
  const v = [];
  for (let i = 0; i < cells; i++) for (let j = 0; j < cells; j++) v.push(sample(box, bh, bw, det.row + t[i] - r0, det.col + t[j] - c0));
  const mean = v.reduce((s, x) => s + x, 0) / v.length;
  const sd = Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / v.length);
  return v.map((x) => (x - mean) / (1 + sd));
}
