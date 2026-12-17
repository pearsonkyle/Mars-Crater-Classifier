import { test } from "node:test";
import assert from "node:assert/strict";
import { GRADE_KEYS, cycle, fromCsv, toCsv } from "../js/analyze/labelcsv.js";

const items = [
  { id: "PSP_001410_2210:12", row: 10.5, col: 20, diameter_m: 124 },
  { id: "ESP_016287_2205:7", row: 1, col: 2, diameter_m: 99.5 },
];

test("click cycles through the three labels and back", () => {
  assert.deepEqual([cycle(undefined), cycle(1), cycle(0), cycle(-1)], [1, 0, -1, undefined]);
});

test("CSV round trip keeps every label and quotes the name", () => {
  const labels = { "PSP_001410_2210:12": 1, "ESP_016287_2205:7": -1 };
  const csv = toCsv(labels, items, 'K, "P"', "2026-12-16T00:00:00Z");
  assert.match(csv, /^id,scene,row,col,diameter_m,label,labeller,time,grade\n/);
  assert.match(csv, /PSP_001410_2210:12,PSP_001410_2210,10.5,20,124,1,"K, ""P""",/);
  assert.deepEqual(fromCsv(csv.replace(/"K, ""P"""/g, "K")).labels, labels);
});

test("unknown ids are not exported; malformed rows are skipped on import", () => {
  assert.equal(toCsv({ "XYZ:1": 1 }, items, "").trim().split("\n").length, 1);
  const { labels, skipped } = fromCsv("id,label\nPSP_001410_2210:3,0\nbad,1\nPSP_001410_2210:4,7\n");
  assert.deepEqual(labels, { "PSP_001410_2210:3": 0 });
  assert.equal(skipped, 2);
  assert.throws(() => fromCsv("a,b\n1,2\n"), /columns id and label/);
});

test("CTX ids carry a prefix and survive the round trip", () => {
  const items = [{ id: "CTX-ESP_045640_2210:17", row: 1, col: 2, diameter_m: 60 }];
  const csv = toCsv({ "CTX-ESP_045640_2210:17": 1 }, items, "K");
  assert.match(csv, /CTX-ESP_045640_2210:17,CTX-ESP_045640_2210,/);
  assert.deepEqual(fromCsv(csv).labels, { "CTX-ESP_045640_2210:17": 1 });
});

test("grades (Morgan et al. 2025: fresh, moderate, heavy) round trip and imply a crater", () => {
  const labels = { "PSP_001410_2210:12": 1, "ESP_016287_2205:7": 0 };
  const grades = { "PSP_001410_2210:12": "moderate", "ESP_016287_2205:7": "fresh" };
  const csv = toCsv(labels, items, "K", "2026-12-17T00:00:00Z", grades);
  assert.match(csv, /^id,scene,row,col,diameter_m,label,labeller,time,grade\n/);
  assert.match(csv, /PSP_001410_2210:12,.*,1,K,2026-12-17T00:00:00Z,moderate\n/);
  // A grade on something not marked a crater is not written.
  assert.match(csv, /ESP_016287_2205:7,.*,0,K,2026-12-17T00:00:00Z,\n/);
  const back = fromCsv(csv);
  assert.deepEqual(back.labels, labels);
  assert.deepEqual(back.grades, { "PSP_001410_2210:12": "moderate" });
  // Files without the column still load, with no grades.
  assert.deepEqual(fromCsv("id,label\nPSP_001410_2210:3,1\n").grades, {});
  assert.deepEqual(GRADE_KEYS, { 1: "fresh", 2: "moderate", 3: "heavy" });
});
