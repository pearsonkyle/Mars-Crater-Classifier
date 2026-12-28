// Module worker of the detection pool: holds one image and runs pieces of the detector on it.
import { makeSun } from "../core/crater.js";
import { detectionPass, refineDetection } from "../core/detect.js";
import { candidateFeatures, featureNames, patchFeatures, predictProba } from "../core/features.js";
import { dtmInputs } from "../core/topography.js";

let img = null, dem = null, ny = 0, nx = 0, pixel = 1, sun = null, model = null;
const N_IMAGE = featureNames().length;

self.onmessage = (ev) => {
  const m = ev.data;
  try {
    if (m.cmd === "image") {
      ({ ny, nx, pixel } = m);
      img = m.img; sun = makeSun(m.incidence, m.azimuth); model = m.model ?? model; dem = m.dem ?? null;
      self.postMessage({ id: m.id, ok: true });
    } else if (m.cmd === "pass") {
      const { found, tileCount } = detectionPass(img, ny, nx, pixel, sun, {
        ...m.opts, tiles: (i) => i % m.workers === m.worker,
        progress: (f) => self.postMessage({ id: m.id, progress: f }),
      });
      self.postMessage({ id: m.id, found, tileCount });
    } else if (m.cmd === "refine") {
      const out = m.dets.map((d) => refineDetection(img, ny, nx, pixel, sun, d));
      self.postMessage({ id: m.id, dets: out });
    } else if (m.cmd === "score") {
      const out = m.dets.map((d) => {
        let f = candidateFeatures(img, ny, nx, pixel, sun, d);
        // A model with the standardized patch takes it next (features.patchFeatures).
        let n = N_IMAGE;
        if (model?.patch) {
          const p = patchFeatures(img, ny, nx, pixel, d, model.patch.window_diameters, model.patch.cells);
          f = f.concat(Array.from(p));
          n += p.length;
        }
        // A model with topography takes the DEM's inputs after those (on the image grid).
        if (model && model.features.length > n) {
          if (!dem) throw new Error("this model needs a DEM");
          f = f.concat(dtmInputs(dem, ny, nx, pixel, d));
        }
        return { ...d, p: model ? predictProba(model, f) : null };
      });
      self.postMessage({ id: m.id, dets: out });
    }
  } catch (e) {
    self.postMessage({ id: m.id, error: String(e?.message || e) });
  }
};
