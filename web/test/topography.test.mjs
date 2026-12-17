import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { measureCrater, morphometry, profileFeatures } from "../js/core/topography.js";

const ref = JSON.parse(readFileSync(new URL("./topography_reference.json", import.meta.url)));
const dem = new Float64Array(Buffer.from(ref.dem_b64, "base64").buffer.slice(0));
const close = (a, b, what) => {
  if (b === null) return assert.ok(!Number.isFinite(a) || Number.isNaN(a), `${what}: ${a} should be missing`);
  assert.ok(Math.abs(a - b) <= 1e-7 * Math.max(1, Math.abs(b)), `${what}: ${a} vs Python ${b}`);
};

test("morphometry, profile features and the measured crater equal Python's", () => {
  for (const c of ref.cases) {
    const m = morphometry(dem, ref.ny, ref.nx, ref.pixel_m, c.row, c.col, c.diameter_m);
    m.forEach((v, i) => {
      if (i === 6 && c.morph_inf[0]) return assert.equal(v, Infinity);
      close(v, c.morph[i], `morph ${i} at ${c.row},${c.col}`);
    });
    profileFeatures(dem, ref.ny, ref.nx, ref.pixel_m, c.row, c.col, c.diameter_m).forEach((v, i) => close(v, c.profile[i], `profile ${i}`));
    const mc = measureCrater(dem, ref.ny, ref.nx, ref.pixel_m, c.row, c.col, c.diameter_m);
    if (c.measure === null) assert.equal(mc.valid, false);
    else [mc.row, mc.col, mc.diameter, mc.depth, mc.rimHeight].forEach((v, i) => close(v, c.measure[i], `measure ${i}`));
  }
});

test("a DEM resampled to the image grid keeps a plane and marks no-data", async () => {
  const { resampleToGrid } = await import("../js/core/topography.js");
  const zy = 20, zx = 30, ny = 50, nx = 75;
  const z = new Float64Array(zy * zx);
  for (let r = 0; r < zy; r++) for (let c = 0; c < zx; c++) z[r * zx + c] = 3 * r - 2 * c + 7;
  const out = resampleToGrid(z, zy, zx, ny, nx);
  assert.equal(out.length, ny * nx);
  for (let i = 2; i < ny - 3; i += 7) for (let j = 2; j < nx - 3; j += 5) {
    const r = (i + 0.5) * zy / ny - 0.5, c = (j + 0.5) * zx / nx - 0.5;
    assert.ok(Math.abs(out[i * nx + j] - (3 * r - 2 * c + 7)) < 1e-9, `plane at ${i},${j}`);
  }
  z[5 * zx + 5] = -3.4028226550889045e38;
  const holed = resampleToGrid(z, zy, zx, ny, nx);
  const i = Math.round((5 + 0.5) * ny / zy - 0.5), j = Math.round((5 + 0.5) * nx / zx - 0.5);
  assert.ok(Number.isNaN(holed[i * nx + j]), "no-data spreads to its neighbours");
  assert.throws(() => resampleToGrid(z, zy, zx, 0, nx), RangeError);
});

test("the image + DEM model gets the image features then the DEM inputs", async () => {
  const { dtmInputs, DTM_INPUTS } = await import("../js/core/topography.js");
  const model = JSON.parse(readFileSync(new URL("../models/hirise_image_dtm.json", import.meta.url)));
  const { featureNames } = await import("../js/core/features.js");
  assert.equal(featureNames().length + DTM_INPUTS, model.features.length);
  const c = ref.cases[0];
  assert.equal(dtmInputs(dem, ref.ny, ref.nx, ref.pixel_m, { row: c.row, col: c.col, diameter_m: c.diameter_m }).length, DTM_INPUTS);
});
