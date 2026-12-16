// Mars crater production and chronology functions, Poisson model ages, CSFD binning.
// A line-for-line port of src/marscrater/chronology.py and csfd.py; web/test/ checks it
// against Morgan et al. (2025) Table 1 and against the Python package's numbers.
// Diameters in km unless a name says _m; times in Ga unless a name says _ma.

const HD2016_H = [
  1.1e5, 7.5e4, 4.5e4, 2.4e4, 1.1e4, 4.2e3, 1.6e3, 6.0e2, 1.9e2, 6.7e1, 2.4e1, 9.44, 3.3, 1.22,
  4.37e-1, 1.47e-1, 4.7e-2, 1.38e-2, 4.02e-3, 1.15e-3, 3.08e-4, 1.28e-4, 6.85e-5, 3.67e-5, 1.98e-5,
  1.06e-5, 5.68e-6, 3.04e-6, 1.62e-6, 8.71e-7, 4.67e-7, 2.4e-7, 1.12e-7, 5.21e-8, 2.43e-8, 1.13e-8,
  5.28e-9, 2.47e-9, 1.15e-9, 5.37e-10,
];
const INDEX_1KM = 20;

function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  const n = xs.length;
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const f = (x - xs[lo]) / (xs[hi] - xs[lo]);
  return ys[lo] + f * (ys[hi] - ys[lo]);
}

const logC = (() => {
  const c = new Array(HD2016_H.length);
  let s = 0;
  for (let i = HD2016_H.length - 1; i >= 0; i--) {
    s += HD2016_H[i];
    c[i] = Math.log10(s);
  }
  const ref = c[INDEX_1KM];
  return c.map((v) => v - ref);
})();
const logDmin = HD2016_H.map((_, i) => ((i - INDEX_1KM) / 2) * Math.log10(2));

/** Cumulative density N(>=D) km^-2 of the Hartmann & Daubar (2016) production function. */
export function cumulative(dKm, a0) {
  return 10 ** (interp(Math.log10(dKm), logDmin, logC) + a0);
}

/** Michael (2013) iteration of the Hartmann (2005) chronology: N(1 km) at t Ga. */
export const CHRONOLOGY = { a: 3.79e-14, b: 6.93, c: 5.84e-4 };
export function n1(t, p = CHRONOLOGY) {
  return p.a * (Math.exp(p.b * t) - 1) + p.c * t;
}
export function rate(t, p = CHRONOLOGY) {
  return p.a * p.b * Math.exp(p.b * t) + p.c;
}
export function timeFromN1(value, p = CHRONOLOGY) {
  let t = Math.min(value / p.c, Math.log1p(value / p.a) / p.b);
  for (let k = 0; k < 100; k++) {
    const step = (n1(t, p) - value) / rate(t, p);
    t -= step;
    if (Math.abs(step) <= 1e-13 * Math.max(t, 1e-9)) break;
  }
  return t;
}

function lgamma(x) {
  // Lanczos approximation (g = 7), accurate to ~1e-15 for x > 0.
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/**
 * Poisson model age (Michael et al. 2016) of n craters with dMin <= D < dMax (m) on areaKm2.
 * Returns median and 15.9 / 84.1 percentiles in Ma, and the pdf on a grid of t (Ga).
 */
export function poissonAge(n, dMinM, dMaxM, areaKm2, samples = 20000) {
  if (!(Number.isInteger(n) && n >= 0)) throw new Error("n must be a whole number >= 0");
  if (!(dMinM > 0 && dMaxM > dMinM)) throw new Error("need 0 < D min < D max");
  if (!(areaKm2 > 0)) throw new Error("area must be positive");
  const window = cumulative(dMinM / 1e3, 0) - cumulative(dMaxM / 1e3, 0);
  const a0ref = Math.log10(n1(1));
  const t = new Float64Array(samples);
  const logp = new Float64Array(samples);
  let maxLog = -Infinity;
  for (let i = 0; i < samples; i++) {
    const a0 = a0ref - 10 + (15 * i) / (samples - 1);
    t[i] = timeFromN1(10 ** a0);
    const lam = window * 10 ** a0 * areaKm2;
    logp[i] = n * Math.log(lam) - lam - lgamma(n + 1);
    if (logp[i] > maxLog) maxLog = logp[i];
  }
  const pdf = new Float64Array(samples);
  let norm = 0;
  const dt = (i) => (i === 0 ? t[1] - t[0] : i === samples - 1 ? t[i] - t[i - 1] : (t[i + 1] - t[i - 1]) / 2);
  for (let i = 0; i < samples; i++) {
    pdf[i] = Math.exp(logp[i] - maxLog) * rate(t[i]);
    norm += pdf[i] * dt(i);
  }
  const cdf = new Float64Array(samples);
  let acc = 0;
  for (let i = 0; i < samples; i++) {
    pdf[i] /= norm;
    acc += pdf[i] * dt(i);
    cdf[i] = acc;
  }
  const q = (f) => interp(f, cdf, t) * 1e3;
  return { median: q(0.5), lower: q(0.15866), upper: q(0.84134), n, t, pdf };
}

const PSEUDO_LOG = [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9];

/**
 * CraterStats pseudo-log cumulative points: [{d (km), y (km^-2), err}] per occupied bin. Optional
 * `weights` (one per crater, e.g. a classifier's probability) count each crater by its weight.
 */
export function cumulativeBinned(diametersKm, areaKm2, weights = null) {
  const keep = diametersKm.map((v, i) => i).filter((i) => diametersKm[i] > 0 && Number.isFinite(diametersKm[i]));
  const d = keep.map((i) => diametersKm[i]);
  const w = keep.map((i) => (weights ? weights[i] : 1));
  if (!d.length) return [];
  const lo = Math.log10(Math.min(...d));
  const hi = Math.log10(Math.max(...d)) + 0.001;
  const edges = [];
  for (let e = Math.floor(lo); e < Math.ceil(hi + 0.1); e++) for (const m of PSEUDO_LOG) edges.push(m * 10 ** e);
  const counts = new Array(edges.length - 1).fill(0);
  for (let k = 0; k < d.length; k++) {
    const v = d[k];
    for (let i = 0; i < edges.length - 1; i++) {
      if (v >= edges[i] && v < edges[i + 1]) {
        counts[i] += w[k];
        break;
      }
    }
  }
  const out = [];
  let cum = 0;
  for (let i = counts.length - 1; i >= 0; i--) {
    cum += counts[i];
    if (counts[i] > 0 && cum > 0) out.unshift({ d: edges[i], y: cum / areaKm2, err: cum / areaKm2 / Math.sqrt(cum) });
  }
  return out;
}

/** Isochron of age tGa as cumulative density at diameter dKm. */
export function isochron(dKm, tGa) {
  return cumulative(dKm, Math.log10(n1(tGa)));
}
