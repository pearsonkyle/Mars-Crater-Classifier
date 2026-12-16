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
