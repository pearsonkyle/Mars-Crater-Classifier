// Radix-2 complex FFT, in place, on separate real and imaginary Float64Arrays.
// Used for the detector's cross-correlations and the template diffusion; no DOM, runs in Node.

const twiddles = new Map();

function tables(n) {
  let t = twiddles.get(n);
  if (!t) {
    const cos = new Float64Array(n / 2);
    const sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      cos[i] = Math.cos((2 * Math.PI * i) / n);
      sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    const rev = new Uint32Array(n);
    const bits = Math.log2(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev[i] = r;
    }
    t = { cos, sin, rev };
    twiddles.set(n, t);
  }
  return t;
}

export function nextPow2(n) {
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

/** FFT of length n (a power of two) of re[off .. off+n), im likewise, in place; the inverse is unscaled. */
export function fft1(re, im, n, off = 0, inverse = false) {
  const { cos, sin, rev } = tables(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      const a = off + i, b = off + j;
      let t = re[a]; re[a] = re[b]; re[b] = t;
      t = im[a]; im[a] = im[b]; im[b] = t;
    }
  }
  const sgn = inverse ? 1 : -1;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1, step = n / size;
    for (let k = 0; k < half; k++) {
      const wr = cos[k * step], wi = sgn * sin[k * step];
      for (let s = off + k; s < off + n; s += size) {
        const b = s + half;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[s] - xr; im[b] = im[s] - xi;
        re[s] += xr; im[s] += xi;
      }
    }
  }
}

function transpose(src, dst, ny, nx) {
  const B = 32;
  for (let y0 = 0; y0 < ny; y0 += B)
    for (let x0 = 0; x0 < nx; x0 += B)
      for (let y = y0; y < Math.min(y0 + B, ny); y++)
        for (let x = x0; x < Math.min(x0 + B, nx); x++) dst[x * ny + y] = src[y * nx + x];
}

/** 2-D FFT of an ny x nx row-major grid (both powers of two), in place. Inverse is scaled by 1/(ny nx). */
export function fft2(re, im, ny, nx, inverse = false) {
  for (let y = 0; y < ny; y++) fft1(re, im, nx, y * nx, inverse);
  // columns as rows of the transpose: contiguous memory is several times faster than strided
  const tr = new Float64Array(re.length), ti = new Float64Array(im.length);
  transpose(re, tr, ny, nx);
  transpose(im, ti, ny, nx);
  for (let x = 0; x < nx; x++) fft1(tr, ti, ny, x * ny, inverse);
  transpose(tr, re, nx, ny);
  transpose(ti, im, nx, ny);
  if (inverse) {
    const s = 1 / (ny * nx);
    for (let i = 0; i < re.length; i++) { re[i] *= s; im[i] *= s; }
  }
}
