// Label and TIFF readers against the Python script's numbers and PIL-written files.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { readLabels } from "../js/core/pdslabel.js";
import { readTiff } from "../js/core/tiff.js";

const fx = (n) => readFileSync(new URL(`./fixtures/${n}`, import.meta.url));

test("HiRISE labels give the sun of scripts/hirise_dtm_check.py and the ortho's scale", () => {
  const r = readLabels([fx("ESP_016287_2205_RED_D_01_ORTHO.LBL").toString(), fx("ESP_016287_2205_RED.LBL").toString()]);
  assert.ok(Math.abs(r.pixel_m - 2.0039046041249) < 1e-12);
  assert.ok(Math.abs(r.incidence - 43.164773) < 1e-9);
  assert.ok(Math.abs(r.azimuth - 247.184777) < 1e-9); // 157.184777 - 270 mod 360, as the Python script
  assert.ok(Math.abs(r.scaling - 0.0003257661673375) < 1e-15);
  const p = readLabels([fx("PSP_001410_2210_RED.LBL").toString()]);
  assert.ok(Math.abs(p.azimuth - 257.321421) < 1e-5 && Math.abs(p.incidence - 49.260774) < 1e-6);
});

test("TIFF reader returns PIL's pixels", () => {
  const ref = JSON.parse(fx("tiff_reference.json"));
  for (const c of ref) {
    const buf = fx(c.file);
    const t = readTiff(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
    assert.equal(t.width, c.width); assert.equal(t.height, c.height);
    c.pixels.forEach(([y, x, v]) => assert.ok(Math.abs(t.data[y * t.width + x] - v) < 1e-6, `${c.file} ${y},${x}`));
  }
});
