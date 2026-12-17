// Which classifier fits the data a user brings: the pixel scale picks CTX or HiRISE, a DEM the
// model with topography where one exists (web/models/index.json, scripts/export_models.py).

/** { model, note } for an image of `pixelM` metres per pixel, with or without a DEM. */
export function chooseModel(manifest, pixelM, hasDem) {
  if (!(pixelM > 0) || !Number.isFinite(pixelM)) throw new RangeError("pixel scale must be a positive number");
  const inRange = (m) => pixelM >= m.pixel_m[0] && pixelM < m.pixel_m[1];
  const gap = (m) => (inRange(m) ? 0 : Math.min(Math.abs(Math.log(pixelM / m.pixel_m[0])), Math.abs(Math.log(pixelM / m.pixel_m[1]))));
  const plain = manifest.models.filter((m) => !m.dem);
  const best = plain.reduce((a, b) => (gap(b) < gap(a) ? b : a));
  let note = gap(best) > 0 ? `${pixelM} m per pixel is outside the range the models were trained on; using the nearest.` : "";
  if (!hasDem) return { model: best, note };
  const topo = manifest.models.find((m) => m.dem && m.pixel_m[0] === best.pixel_m[0] && m.pixel_m[1] === best.pixel_m[1]);
  if (topo) return { model: topo, note };
  note = (note ? note + " " : "") + "There is no model with topography at this resolution (MESA's 18 m DEM did not help on CTX), so the DEM is not used.";
  return { model: best, note };
}
