// Methods page: tabs, and the training and validation tables built from the scripts' JSON files.
import { mountNav, mountTabs } from "./site/nav.js";

mountNav();
mountTabs(document.querySelector(".tabs"));
const $ = (id) => document.getElementById(id);

function table(el, head, rows, numeric = []) {
  const t = document.createElement("table");
  const tr = document.createElement("tr");
  head.forEach((h, i) => { const th = document.createElement("th"); th.textContent = h; if (numeric.includes(i)) th.className = "num"; tr.append(th); });
  t.append(tr);
  for (const r of rows) {
    const x = document.createElement("tr");
    r.forEach((v, i) => { const td = document.createElement("td"); td.textContent = v; if (numeric.includes(i)) td.className = "num"; x.append(td); });
    t.append(x);
  }
  el.replaceChildren(t);
}
const get = (u) => fetch(u).then((r) => (r.ok ? r.json() : null)).catch(() => null);

const [bench, model] = await Promise.all([get("../data/validation/ctx/benchmark.json"), get("../models/ctx_stage2.json")]);
if (bench) {
  table($("val-ctx"), ["Reference marks", "Craters ≥ 100 m", "Template score only, best F1", "Classifier, best F1", "Precision at p ≥ 0.5", "Recall at p ≥ 0.5"],
    Object.entries(bench.totals).map(([k, t]) => [k, Object.entries(t).find(([n]) => n.startsWith("n_ref"))[1], t.stage1_only_best_f1.toFixed(2),
      t.stage2_best_f1.toFixed(2), t.stage2_by_threshold["0.5"].precision.toFixed(2), t.stage2_by_threshold["0.5"].recall.toFixed(2)]), [1, 2, 3, 4, 5]);
  table($("train-tiles"), ["Tile", "Sun azimuth fitted (°)", "Candidates", "Marked craters", "Most found by stage 1", "F1", "200–800 m: human", "corrected automatic"],
    Object.entries(bench.tiles).map(([t, r]) => {
      const c = bench.completeness?.tiles["200-800 m"][t] ?? {};
      return [t, r.sun_azimuth_deg, r.candidates, r.clustered.n_ref, r.clustered.recall_ceiling.toFixed(2), r.clustered.best_f1.toFixed(2), c.human ?? "", c.auto_corrected ?? ""];
    }), [1, 2, 3, 4, 5, 6, 7]);
}
if (model) {
  const tr = model.trained_on;
  table($("train-model"), ["Quantity", "Value"], [
    ["Classifier", "scikit-learn HistGradientBoostingClassifier, learning rate 0.05, up to 300 trees (early stopping)"],
    ["Trees", String(model.trees.length)],
    ["Features", `${model.features.length}: ${model.features.slice(0, 7).join(", ")}, 32 ring × sector brightnesses, 4 contrasts`],
    ["Training candidates", `${tr.candidates} from ${tr.tiles.length} tiles, ${tr.craters} matched to a marked crater`],
    ["Image scale, sun", `${tr.pixel_m} m/pixel, incidence ${tr.incidence_deg}° (assumed)`],
  ]);
  if (model.completeness) {
    const c = model.completeness;
    table($("train-completeness"), ["Diameter (pixels)", "Human / Σp"],
      c.ratio.map((r, i) => [`${c.edges_px[i]}–${c.edges_px[i + 1]}`, r === null ? "–" : r.toFixed(2)]), [1]);
  }
}
