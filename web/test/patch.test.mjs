import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { patchFeatures } from "../js/core/features.js";

const ref = JSON.parse(readFileSync(new URL("./patch_reference.json", import.meta.url)));
const img = new Float64Array(Buffer.from(ref.image_b64, "base64").buffer.slice(0));

test("the standardized patch equals Python's patch_features", () => {
  for (const c of ref.cases) {
    const got = patchFeatures(img, ref.ny, ref.nx, ref.pixel_m, { row: c.row, col: c.col, diameter_m: c.diameter_m }, c.window);
    assert.equal(got.length, c.patch.length);
    got.forEach((v, i) => assert.ok(Math.abs(v - c.patch[i]) < 1e-9, `${c.row},${c.col} w${c.window} cell ${i}: ${v} vs ${c.patch[i]}`));
  }
});
