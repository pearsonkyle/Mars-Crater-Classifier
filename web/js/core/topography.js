// Port of marscrater.topography: morphometry, profile features and the measured rim, depth
// and rim height of a crater on a DEM (z: Float64Array, ny rows by nx columns, metres).
// Tested against Python's numbers (web/test/topography_reference.json, scripts/make_web_reference.py).

export const MORPH = ["depth_ratio", "rim_height", "rim_fraction", "rim_radius_scatter", "bowl_fraction", "wall_radius", "wall_scatter"];
const PROFILE_RADII_N = 12;
const SPREAD_BANDS = [[0, 0.5], [0.5, 1.0], [1.0, 1.5], [1.5, 2.4]];

function sample(z, ny, nx, r, c) {
  r = Math.min(Math.max(r, 0), ny - 1); c = Math.min(Math.max(c, 0), nx - 1);
  const r0 = Math.min(Math.floor(r), ny - 2), c0 = Math.min(Math.floor(c), nx - 2);
  const fr = r - r0, fc = c - c0, i = r0 * nx + c0;
  return z[i] * (1 - fr) * (1 - fc) + z[i + nx] * fr * (1 - fc) + z[i + 1] * (1 - fr) * fc + z[i + nx + 1] * fr * fc;
}

// numpy.linspace's own arithmetic (i * step + a, the last point exactly b), so band edges such
// as r = 1.3 fall on the same side as in Python.
const linspace = (a, b, n) => {
  const step = (b - a) / (n - 1);
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? b : i * step + a));
};
const PROFILE_RADII = linspace(0.1, 2.3, PROFILE_RADII_N);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
function median(a) {
  const s = [...a].sort((x, y) => x - y), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** Least squares of y on the columns of A (n x 3), by the normal equations. */
function lstsq3(A, y) {
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], v = [0, 0, 0];
  for (let i = 0; i < y.length; i++) {
    for (let j = 0; j < 3; j++) { v[j] += A[i][j] * y[i]; for (let k = 0; k < 3; k++) M[j][k] += A[i][j] * A[i][k]; }
  }
  // Gaussian elimination with partial pivoting.
  const a = M.map((r, j) => [...r, v[j]]);
  for (let col = 0; col < 3; col++) {
    let p = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(a[r][col]) > Math.abs(a[p][col])) p = r;
    [a[col], a[p]] = [a[p], a[col]];
    for (let r = col + 1; r < 3; r++) {
      const f = a[r][col] / a[col][col];
      for (let k = col; k < 4; k++) a[r][k] -= f * a[col][k];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = a[r][3];
    for (let k = r + 1; k < 3; k++) s -= a[r][k] * x[k];
    x[r] = s / a[r][r];
  }
  return x;
}

/** Radial lines with the plane of the outer annulus removed: { rNorm, rr, cc, prof } or null. */
function lines(z, ny, nx, row, col, radiusPx, nAz, rMax, outerMax = Infinity) {
  const nR = Math.max(24, Math.ceil(rMax * radiusPx));
  const rNorm = linspace(0, rMax, nR + 1);
  const rr = [], cc = [], prof = [];
  for (let a = 0; a < nAz; a++) {
    const ang = (a * 2 * Math.PI) / nAz, s = Math.sin(ang), c = Math.cos(ang);
    const r1 = rNorm.map((r) => row + s * r * radiusPx), c1 = rNorm.map((r) => col + c * r * radiusPx);
    for (let i = 0; i < r1.length; i++) if (r1[i] < 0 || c1[i] < 0 || r1[i] > ny - 1 || c1[i] > nx - 1) return null;
    const p = r1.map((r, i) => sample(z, ny, nx, r, c1[i]));
    if (!p.every(Number.isFinite)) return null;
    rr.push(r1); cc.push(c1); prof.push(p);
  }
  const A = [], y = [];
  for (let a = 0; a < nAz; a++) for (let i = 0; i < rNorm.length; i++) {
    if (rNorm[i] >= 1.6 && rNorm[i] <= outerMax) { A.push([1, rr[a][i], cc[a][i]]); y.push(prof[a][i]); }
  }
  const [k0, k1, k2] = lstsq3(A, y);
  for (let a = 0; a < nAz; a++) for (let i = 0; i < rNorm.length; i++) prof[a][i] -= k0 + k1 * rr[a][i] + k2 * cc[a][i];
  return { rNorm, rr, cc, prof };
}

/** marscrater.topography.morphometry: the seven numbers of MORPH (NaN, 0 where invalid). */
export function morphometry(z, ny, nx, pixel, row, col, diameter, nAz = 16, minRise = 0.005) {
  const bad = [NaN, NaN, 0, NaN, 0, NaN, NaN];
  const L = lines(z, ny, nx, row, col, diameter / 2 / pixel, nAz, 2.4);
  if (!L) return bad;
  const { rNorm, prof } = L;
  const crest = [], crestR = [], floor = [], ground = [], hasRim = [], fR = [];
  const rise = minRise * diameter;
  for (const p of prof) {
    let k = -1, f = Infinity, fi = 0;
    rNorm.forEach((r, i) => {
      if (r >= 0.7 && r <= 1.4 && (k < 0 || p[i] > p[k])) k = i;
      if (r <= 0.5 && p[i] < f) { f = p[i]; fi = i; }
    });
    const g = median(p.filter((_, i) => rNorm[i] >= 1.6));
    crest.push(p[k]); crestR.push(rNorm[k]); floor.push(f); ground.push(g); fR.push(rNorm[fi]);
    hasRim.push(p[k] - f > rise && p[k] - g > rise);
  }
  const inner = rNorm.map((r, i) => i).filter((i) => rNorm[i] <= 0.5);
  const bowlFloor = Math.min(...inner.map((i) => mean(prof.map((p) => p[i]))));
  const wall = prof.map((p, a) => {
    const half = (floor[a] + ground[a]) / 2;
    const i = rNorm.findIndex((r, j) => r > fR[a] && p[j] >= half);
    return i < 0 ? NaN : rNorm[i];
  });
  const w = wall.filter(Number.isFinite);
  return [
    (median(crest) - bowlFloor) / diameter,
    median(crest.map((c, a) => c - ground[a])) / diameter,
    mean(hasRim.map(Number)),
    std(crestR) / mean(crestR),
    mean(ground.map((g, a) => Number(g - floor[a] > rise))),
    w.length ? median(w) : NaN,
    w.length === nAz ? std(w) / mean(w) : Infinity,
  ];
}

/** marscrater.topography.profile_features: 12 mean heights / D and 4 spreads / D. */
export function profileFeatures(z, ny, nx, pixel, row, col, diameter, nAz = 16) {
  const out = new Array(PROFILE_RADII.length + SPREAD_BANDS.length).fill(NaN);
  const L = lines(z, ny, nx, row, col, diameter / 2 / pixel, nAz, 2.4, 2.4);
  if (!L) return out;
  const { rNorm } = L;
  const prof = L.prof.map((p) => p.map((v) => v / diameter));
  const m = rNorm.map((_, i) => mean(prof.map((p) => p[i])));
  const g = median(m.filter((_, i) => rNorm[i] >= 1.6));
  const mm = m.map((v) => v - g);
  PROFILE_RADII.forEach((r, k) => {
    let i = 1; while (i < rNorm.length - 1 && rNorm[i] < r) i++;
    const t = (r - rNorm[i - 1]) / (rNorm[i] - rNorm[i - 1]);
    out[k] = mm[i - 1] + t * (mm[i] - mm[i - 1]);
  });
  SPREAD_BANDS.forEach(([a, b], k) => {
    const vals = [];
    prof.forEach((p) => rNorm.forEach((r, i) => { if (r >= a && r <= b) vals.push(p[i] - m[i]); }));
    out[PROFILE_RADII.length + k] = std(vals);
  });
  return out;
}

/** marscrater.topography.measure_crater: { row, col, diameter, depth, rimHeight, valid }. */
export function measureCrater(z, ny, nx, pixel, row, col, diameter, nAz = 32, iterations = 4) {
  const bad = { row, col, diameter: NaN, depth: NaN, rimHeight: NaN, valid: false };
  let radius = diameter / 2 / pixel;
  for (let it = 0; it < iterations; it++) {
    const L = lines(z, ny, nx, row, col, radius, nAz, 2.4, 2.4);
    if (!L) return bad;
    const A = [], y = [];
    L.prof.forEach((p, a) => {
      let k = -1;
      L.rNorm.forEach((r, i) => { if (r >= 0.5 && r <= 1.6 && (k < 0 || p[i] > p[k])) k = i; });
      const yy = L.rr[a][k], xx = L.cc[a][k];
      A.push([2 * xx, 2 * yy, 1]); y.push(xx * xx + yy * yy);
    });
    const [cx, cy, c0] = lstsq3(A, y);
    const r = Math.sqrt(Math.max(c0 + cx * cx + cy * cy, 0));
    if (!Number.isFinite(r) || r <= 1) return bad;
    row = cy; col = cx; radius = r;
  }
  const L = lines(z, ny, nx, row, col, radius, nAz, 2.4, 2.4);
  if (!L) return bad;
  const { rNorm, prof } = L;
  const crest = prof.map((p) => Math.max(...p.filter((_, i) => rNorm[i] >= 0.7 && rNorm[i] <= 1.3)));
  const m = rNorm.map((_, i) => mean(prof.map((p) => p[i])));
  const floor = Math.min(...m.filter((_, i) => rNorm[i] <= 0.5));
  const ground = median(prof.flatMap((p) => p.filter((_, i) => rNorm[i] >= 1.6)));
  const rim = median(crest);
  return { row, col, diameter: 2 * radius * pixel, depth: rim - floor, rimHeight: rim - ground, valid: true };
}

/** The DTM inputs of the image + DTM model, in its feature order (scripts/export_models.py). */
export function dtmInputs(z, ny, nx, pixel, det) {
  const m = morphometry(z, ny, nx, pixel, det.row, det.col, det.diameter_m);
  const p = profileFeatures(z, ny, nx, pixel, det.row, det.col, det.diameter_m);
  const c = measureCrater(z, ny, nx, pixel, det.row, det.col, det.diameter_m);
  return [...m, ...p, c.depth / det.diameter_m];
}

/** Number of DEM inputs `dtmInputs` appends to the image features (morphometry, profile, depth / D). */
export const DTM_INPUTS = 24;

/**
 * A DEM of zy × zx posts covering the same ground as an ny × nx image, resampled bilinearly onto
 * the image's pixel centres. Posts that are not finite or below -1e30 (the PDS no-data value) are
 * missing, and any image pixel that leans on one is NaN.
 */
export function resampleToGrid(z, zy, zx, ny, nx) {
  for (const [v, name] of [[zy, "DEM rows"], [zx, "DEM columns"], [ny, "image rows"], [nx, "image columns"]]) {
    if (!Number.isInteger(v) || v < 2) throw new RangeError(`${name} must be a whole number of at least 2`);
  }
  if (z.length !== zy * zx) throw new RangeError("DEM size does not match its rows and columns");
  const at = (r, c) => { const v = z[r * zx + c]; return Number.isFinite(v) && v > -1e30 ? v : NaN; };
  const out = new Float64Array(ny * nx);
  for (let i = 0; i < ny; i++) {
    const r = Math.min(Math.max((i + 0.5) * zy / ny - 0.5, 0), zy - 1);
    const r0 = Math.min(Math.floor(r), zy - 2), fr = r - r0;
    for (let j = 0; j < nx; j++) {
      const c = Math.min(Math.max((j + 0.5) * zx / nx - 0.5, 0), zx - 1);
      const c0 = Math.min(Math.floor(c), zx - 2), fc = c - c0;
      out[i * nx + j] = (1 - fr) * ((1 - fc) * at(r0, c0) + fc * at(r0, c0 + 1))
        + fr * ((1 - fc) * at(r0 + 1, c0) + fc * at(r0 + 1, c0 + 1));
    }
  }
  return out;
}
