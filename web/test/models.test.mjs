import { test } from "node:test";
import assert from "node:assert/strict";
import { chooseModel } from "../js/core/models.js";

const manifest = {
  models: [
    { id: "ctx_image", file: "ctx_image.json", pixel_m: [3, 30], dem: false },
    { id: "hirise_image", file: "hirise_image.json", pixel_m: [0.2, 3], dem: false },
    { id: "hirise_image_dtm", file: "hirise_image_dtm.json", pixel_m: [0.2, 3], dem: true },
  ],
};

test("the pixel scale picks CTX or HiRISE, a DEM picks the topography model where there is one", () => {
  assert.equal(chooseModel(manifest, 5, false).model.id, "ctx_image");
  assert.equal(chooseModel(manifest, 0.5, false).model.id, "hirise_image");
  assert.equal(chooseModel(manifest, 1, true).model.id, "hirise_image_dtm");
  // CTX with a DEM: no topography model for CTX, so the image model, and a note saying why.
  const c = chooseModel(manifest, 6, true);
  assert.equal(c.model.id, "ctx_image");
  assert.match(c.note, /no model with topography/);
  // Between the ranges (3 m is CTX's lower edge, HiRISE's upper; edges go to the coarser).
  assert.equal(chooseModel(manifest, 3, false).model.id, "ctx_image");
});

test("outside every range: the nearest, with a warning", () => {
  const far = chooseModel(manifest, 100, false);
  assert.equal(far.model.id, "ctx_image");
  assert.match(far.note, /outside/);
  assert.equal(chooseModel(manifest, 0.05, false).model.id, "hirise_image");
  assert.throws(() => chooseModel(manifest, -1, false), /pixel/);
});
