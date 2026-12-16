// The browser detector against the Python package on the same scenes (scripts/make_web_reference.py).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { craterTemplate, makeSun } from "../js/core/crater.js";
import { detectCraters } from "../js/core/detect.js";
import { candidateFeatures, predictProba } from "../js/core/features.js";

const ref = JSON.parse(readFileSync(new URL("./detect_reference.json", import.meta.url), "utf8"));
const model = JSON.parse(readFileSync(new URL("../models/ctx_stage2.json", import.meta.url), "utf8"));
const image = (s) => new Float64Array(new Uint8Array(Buffer.from(s.image_b64, "base64")).buffer);

test("templates equal Python's", () => {
  for (const t of ref.templates) {
    const js = craterTemplate(t.radius, makeSun(t.incidence, t.azimuth), t.kd);
    assert.equal(js.data.length, t.data.length);
    let worst = 0;
    t.data.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - js.data[i])); });
    assert.ok(worst < 1e-9, `template r=${t.radius} kd=${t.kd}: ${worst}`);
  }
});

for (const s of ref.scenes) {
  test(`detections, features and probabilities equal Python's: ${s.name}`, () => {
    const img = image(s);
    const sun = makeSun(s.incidence, s.azimuth);
    const dets = detectCraters(img, s.ny, s.nx, s.pixel_m, sun, {
      dMin: s.d_min_m, dMax: s.d_max_m, threshold: s.threshold, snrMin: s.snr_min,
    });
    assert.equal(dets.length, s.detections.length, "number of detections");
    s.detections.forEach((p, i) => {
      const d = dets[i];
      assert.ok(Math.abs(d.row - p.row) < 1e-6 && Math.abs(d.col - p.col) < 1e-6, `centre ${i}`);
      assert.ok(Math.abs(d.diameter_m - p.diameter_m) < 1e-6, `diameter ${i}`);
      assert.ok(Math.abs(d.score - p.score) < 1e-8, `score ${i}`);
      assert.equal(d.template_degradation, p.kd);
      // Features from Python's own detection: a diameter of exactly 2^k template radii sits on the
      // edge between two scales, where the last bit decides which one is used.
      const f = candidateFeatures(img, s.ny, s.nx, s.pixel_m, sun, { ...p, template_degradation: p.kd });
      p.features.forEach((v, k) => {
        if (v === null) assert.ok(Number.isNaN(f[k]), `feature ${k} should be NaN`);
        else assert.ok(Math.abs(f[k] - v) < 1e-7 * Math.max(1, Math.abs(v)), `feature ${k} of ${i}: ${f[k]} vs ${v}`);
      });
      assert.ok(Math.abs(predictProba(model, f) - p.p) < 1e-9, `probability ${i}`);
    });
  });
}

test("tiling does not change the detections", () => {
  const s = ref.scenes[0];
  const img = image(s);
  const sun = makeSun(s.incidence, s.azimuth);
  const o = { dMin: s.d_min_m, dMax: s.d_max_m, threshold: s.threshold, snrMin: s.snr_min };
  const whole = detectCraters(img, s.ny, s.nx, s.pixel_m, sun, o);
  const tiled = detectCraters(img, s.ny, s.nx, s.pixel_m, sun, { ...o, tile: 50 });
  assert.deepEqual(tiled.map((d) => [d.row, d.col, d.diameter_m]), whole.map((d) => [d.row, d.col, d.diameter_m]));
});

test("a pass split over workers merges to the same detections", async () => {
  const { detectionPass, finishDetections } = await import("../js/core/detect.js");
  const s = ref.scenes[0];
  const img = image(s);
  const sun = makeSun(s.incidence, s.azimuth);
  const o = { dMin: s.d_min_m, dMax: s.d_max_m, threshold: s.threshold, snrMin: s.snr_min, tile: 60 };
  const parts = [0, 1, 2].flatMap((w) => detectionPass(img, s.ny, s.nx, s.pixel_m, sun, { ...o, tiles: (i) => i % 3 === w }).found);
  const merged = finishDetections(img, s.ny, s.nx, s.pixel_m, sun, parts, o);
  assert.deepEqual(merged.map((d) => [d.row, d.col, d.diameter_m]), s.detections.map((d) => [d.row, d.col, d.diameter_m]));
});
