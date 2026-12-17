// A pool of detection workers. Each holds a copy of the image; the correlation pass is split by tile,
// refinement and scoring by candidate; suppression runs here, so the result equals detectCraters.
import { fillInvalid, finishDetections, nonMaxSuppression, sortPass } from "../core/detect.js";

export class DetectorPool {
  constructor(size = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1))) {
    this.workers = Array.from({ length: size }, () => new Worker(new URL("../workers/detect.worker.js", import.meta.url), { type: "module" }));
    this.next = 0;
  }

  call(w, msg, onProgress) {
    const id = ++this.next;
    return new Promise((resolve, reject) => {
      const h = (ev) => {
        if (ev.data.id !== id) return;
        if (ev.data.progress !== undefined) { onProgress?.(ev.data.progress); return; }
        w.removeEventListener("message", h);
        ev.data.error ? reject(new Error(ev.data.error)) : resolve(ev.data);
      };
      w.addEventListener("message", h);
      w.postMessage({ ...msg, id });
    });
  }

  /** Detect craters; `progress(fraction, stage)`. Returns detections with `p` when a model is given;
   *  `dem` (heights on the same grid as `image`) is needed by a model with topography. */
  async detect(image, ny, nx, pixel, sun, opts, model, progress = () => {}, dem = null) {
    const img = fillInvalid(image, opts.valid);
    const k = this.workers.length;
    await Promise.all(this.workers.map((w) => this.call(w, {
      cmd: "image", img: img.slice(), ny, nx, pixel, incidence: sun.incidence, azimuth: sun.azimuth, model, dem,
    })));
    const frac = new Array(k).fill(0);
    const passes = await Promise.all(this.workers.map((w, i) => this.call(w, { cmd: "pass", opts: { ...opts, valid: null }, worker: i, workers: k },
      (f) => { frac[i] = f; progress(0.8 * frac.reduce((a, b) => a + b, 0) / k, "Correlating"); })));
    const found = passes.flatMap((p) => p.found);
    let dets = nonMaxSuppression(sortPass(found), 0.5, opts.nmsRatio ?? 2);
    progress(0.8, "Refining");
    const split = (list) => Array.from({ length: k }, (_, i) => list.filter((_, j) => j % k === i));
    const unsplit = (parts, n) => Array.from({ length: n }, (_, j) => parts[j % k][Math.floor(j / k)]);
    if (opts.refine !== false) {
      const parts = await Promise.all(split(dets).map((c, i) => this.call(this.workers[i], { cmd: "refine", dets: c })));
      dets = finishDetections(img, ny, nx, pixel, sun, [], opts, unsplit(parts.map((p) => p.dets), dets.length));
    } else dets = finishDetections(img, ny, nx, pixel, sun, found, { ...opts, refine: false });
    progress(0.9, "Scoring");
    const scored = await Promise.all(split(dets).map((c, i) => this.call(this.workers[i], { cmd: "score", dets: c })));
    progress(1, "Done");
    return unsplit(scored.map((s) => s.dets), dets.length);
  }

  terminate() { this.workers.forEach((w) => w.terminate()); }
}
