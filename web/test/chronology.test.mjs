// The browser port against the published ages of Morgan et al. (2025) Table 1 and the Python package.
// Run: node --test web/test/
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { cumulative, cumulativeBinned, n1, poissonAge, timeFromN1 } from "../js/core/chronology.js";

const table = readFileSync(new URL("../../data/reference/morgan2025_table1.csv", import.meta.url), "utf8")
  .split("\n")
  .filter((l) => l && !l.startsWith("#"));
const head = table[0].split(",");
const rows = table.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));

test("Poisson ages reproduce Morgan et al. (2025) Table 1 within 5 %", () => {
  for (const r of rows) {
    const a = poissonAge(+r.n, +r.d_min_m, +r.d_max_m, +r.area_km2);
    const rel = Math.abs(a.median / +r.age_ma - 1);
    assert.ok(rel < 0.05, `${r.region} ${r.landform} ${r.population}: ${a.median} vs ${r.age_ma}`);
  }
});

test("matches the Python package to 1e-6", () => {
  const ref = JSON.parse(readFileSync(new URL("./python_reference.json", import.meta.url), "utf8"));
  for (const c of ref.cumulative) assert.ok(Math.abs(cumulative(c.d_km, c.a0) / c.value - 1) < 1e-9);
  for (const a of ref.ages) {
    const got = poissonAge(a.n, a.d_min_m, a.d_max_m, a.area_km2);
    for (const k of ["median", "lower", "upper"]) assert.ok(Math.abs(got[k] / a[k] - 1) < 1e-6, `${k}`);
  }
});

test("chronology inverts and normalises at 1 km", () => {
  for (const t of [1e-4, 0.003, 0.2, 1, 3.5]) assert.ok(Math.abs(timeFromN1(n1(t)) / t - 1) < 1e-9);
  assert.ok(Math.abs(cumulative(1, -3) - 1e-3) < 1e-15);
});

test("binned cumulative counts every crater once", () => {
  const pts = cumulativeBinned([0.06, 0.07, 0.11, 0.25, 0.5], 10);
  assert.equal(pts[0].y * 10, 5);
  assert.throws(() => poissonAge(-1, 50, 100, 10));
  assert.throws(() => poissonAge(3, 100, 50, 10));
});
