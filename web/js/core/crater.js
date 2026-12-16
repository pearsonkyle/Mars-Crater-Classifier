// Crater templates: the browser port of marscrater.morphology, marscrater.render and the template
// part of marscrater.detect. Same model, same grids; web/test/detect.test.mjs compares the templates
// with Python's. Conventions: rows run south, columns east; sun azimuth is toward the sun, clockwise
// from north (image up).
import { fft2 } from "./fft.js";

export const FRESH_DEPTH_RATIO = 0.2;
export const RIM_HEIGHT_RATIO = 0.04;
export const SUPPORT = 1.6;
export const TEMPLATE_RADII_PX = [5, 5 * 2 ** 0.25, 5 * 2 ** 0.5, 5 * 2 ** 0.75];
export const TEMPLATE_DEGRADATION = [0, 0.004, 0.01, 0.02, 0.035];
export const SIZING_DEGRADATION = [0, 0.004, 0.01];

/** Sun with incidence (deg from vertical, 0 to 89) and azimuth (deg toward the sun, clockwise from north). */
export function makeSun(incidence, azimuth) {
  if (!(incidence >= 0 && incidence < 89)) throw new RangeError("incidence must be in [0, 89) degrees");
  if (!Number.isFinite(azimuth)) throw new RangeError("azimuth must be a number of degrees");
  const a = (azimuth * Math.PI) / 180, i = (incidence * Math.PI) / 180;
  return {
    incidence, azimuth,
    towardSun: [-Math.cos(a), Math.sin(a)],
    vector: [Math.sin(i) * Math.sin(a), Math.sin(i) * Math.cos(a), Math.cos(i)],
  };
}

export function craterProfile(r, depthRatio = FRESH_DEPTH_RATIO) {
  const h = RIM_HEIGHT_RATIO, floor = h - depthRatio;
  return r <= 1 ? floor + (h - floor) * r * r : h * Math.max(r, 1) ** -3;
}

/** Square elevation grid (m), size x size, holding one fresh crater at the centre. */
export function craterDem(size, pixel, diameter) {
  const z = new Float64Array(size * size), c = (size - 1) / 2, R = diameter / 2;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++)
      z[y * size + x] = craterProfile((Math.hypot(x - c, y - c) * pixel) / R) * diameter;
  return z;
}

/** Exact linear diffusion (periodic) of a square power-of-two grid for kappa t = kt (m^2). */
export function diffuse(z, size, pixel, kt) {
  if (kt === 0) return Float64Array.from(z);
  const re = Float64Array.from(z), im = new Float64Array(z.length);
  fft2(re, im, size, size);
  const k = (j) => (2 * Math.PI * (j < size / 2 ? j : j - size)) / (size * pixel);
  for (let y = 0; y < size; y++) {
    const ky = k(y);
    for (let x = 0; x < size; x++) {
      const kx = x === size / 2 ? (2 * Math.PI * (size / 2)) / (size * pixel) : k(x);
      const g = Math.exp(-kt * (ky * ky + kx * kx));
      re[y * size + x] *= g; im[y * size + x] *= g;
    }
  }
  fft2(re, im, size, size, true);
  return re;
}

/** Bilinear sample with edge clamping, as marscrater.render._sample. */
export function sample(z, ny, nx, r, c) {
  r = Math.min(Math.max(r, 0), ny - 1);
  c = Math.min(Math.max(c, 0), nx - 1);
  const r0 = Math.min(Math.floor(r), ny - 2), c0 = Math.min(Math.floor(c), nx - 2);
  const fr = r - r0, fc = c - c0, i = r0 * nx + c0;
  return z[i] * (1 - fr) * (1 - fc) + z[i + nx] * fr * (1 - fc) + z[i + 1] * (1 - fr) * fc + z[i + nx + 1] * fr * fc;
}

/** Relative Lambertian brightness with cast shadows (haze 0), as marscrater.render.hillshade. */
export function hillshade(z, ny, nx, pixel, sun) {
  const [east, north, up] = sun.vector;
  const [dr, dc] = sun.towardSun;
  const out = new Float64Array(ny * nx);
  const g = (i, a, b, n, d) => (a === 0 ? z[i + d] - z[i] : a === n - 1 ? z[i] - z[i - d] : (z[i + d] - z[i - d]) / 2) / pixel;
  let zmin = Infinity, zmax = -Infinity;
  for (const v of z) { if (v < zmin) zmin = v; if (v > zmax) zmax = v; }
  const rise = pixel / Math.tan((sun.incidence * Math.PI) / 180);
  const steps = Math.ceil((zmax - zmin) / rise) + 1;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i = y * nx + x;
      const dzr = g(i, y, 0, ny, nx), dzc = g(i, x, 0, nx, 1);
      const cosl = (-dzc * east + dzr * north + up) / Math.sqrt(1 + dzc * dzc + dzr * dzr);
      let v = Math.max(cosl, 0) / up;
      if (v > 0) {
        for (let k = 1; k <= steps; k++) {
          const rr = y + k * dr, cc = x + k * dc;
          if (rr < 0 || rr > ny - 1 || cc < 0 || cc > nx - 1) break;
          if (sample(z, ny, nx, rr, cc) > z[i] + k * rise + 1e-9) { v = 0; break; }
        }
      }
      out[i] = v;
    }
  }
  return out;
}

export function quantizeRadius(r) {
  return 2 ** (Math.round(Math.log2(r) * 32) / 32);
}

const cache = new Map();

/** Zero-mean, unit-norm template of side 2 ceil(1.6 r) + 1 (Float64Array, row-major), cached. */
export function craterTemplate(radius, sun, kd = 0) {
  const r = quantizeRadius(radius);
  const key = `${r}|${sun.incidence}|${sun.azimuth}|${kd}`;
  let t = cache.get(key);
  if (t) return t;
  const half = Math.ceil(SUPPORT * r), side = 2 * half + 1, os = 4;
  const size = side * os, pixel = 1 / os, d = 2 * r;
  const big = 2 ** Math.ceil(Math.log2(size * 1.3));
  let z = craterDem(big, pixel, d);
  z = diffuse(z, big, pixel, kd * d * d);
  const shade = hillshade(z, big, big, pixel, sun);
  const lo = (big - size) / 2;
  const data = new Float64Array(side * side);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++)
      data[Math.floor(y / os) * side + Math.floor(x / os)] += shade[(lo + y) * big + lo + x] / (os * os);
  let mean = 0;
  for (const v of data) mean += v;
  mean /= data.length;
  let ss = 0;
  for (let i = 0; i < data.length; i++) { data[i] -= mean; ss += data[i] * data[i]; }
  const norm = Math.sqrt(ss);
  for (let i = 0; i < data.length; i++) data[i] /= norm;
  t = { data, side, half, radius: r };
  if (cache.size > 2048) cache.clear();
  cache.set(key, t);
  return t;
}
