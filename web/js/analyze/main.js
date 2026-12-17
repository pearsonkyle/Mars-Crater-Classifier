// The Analyze page: an image of the user's, the detector, review and labelling, the count area and
// the age diagram. Every value typed by the user is checked; user text reaches the page through
// textContent only (no HTML is built from it). Labels are kept in this browser (localStorage).
import { mountNav, mountTabs } from "../site/nav.js";
import { cumulativeBinned, poissonAge } from "../core/chronology.js";
import { makeSun } from "../core/crater.js";
import { chooseModel } from "../core/models.js";
import { readLabels } from "../core/pdslabel.js";
import { readTiff } from "../core/tiff.js";
import { resampleToGrid } from "../core/topography.js";
import { download, downloadCanvas, drawAgePdf, drawCsfd, formatAge } from "../site/plots.js";
import { cropImage, displayRgba, noDataMask, readImage } from "./image.js";
import { DetectorPool } from "./pool.js";
import { Viewer } from "./viewer.js";

mountNav();
const $ = (id) => document.getElementById(id);
const say = (el, text, error = false) => { el.textContent = text; el.classList.toggle("error", error); };
const MODELS = new URL("../../models/", import.meta.url);
const EXAMPLE = new URL("../../examples/ESP_016287_2205_crop.png", import.meta.url);
const EXAMPLE_DEM = new URL("../../examples/ESP_016287_2205_crop_dtm.tif", import.meta.url);
const EXAMPLE_LABELS = [new URL("../../examples/ESP_016287_2205_crop.lbl", import.meta.url)];

const S = {
  name: "", image: null, valid: null, labels: {}, cands: [], area: null, current: -1, queue: [],
  manifest: null, models: {}, scored: null, pool: null, diamFile: null, dem: null,
};

// ---- input checks -----------------------------------------------------------------------------
function num(id, name, lo, hi) {
  const v = Number($(id).value);
  if ($(id).value === "" || !Number.isFinite(v) || v < lo || v > hi) throw new RangeError(`${name} must be between ${lo} and ${hi}`);
  return v;
}
const geometry = () => ({
  pixel: num("pixel", "Pixel scale", 0.01, 1000),
  incidence: num("incidence", "Sun incidence", 0, 85),
  azimuth: num("azimuth", "Sun azimuth", 0, 360),
});

// ---- image ------------------------------------------------------------------------------------
const viewer = new Viewer($("view"), {
  onCircle: (row, col, r) => addDrawn(row, col, r),
  onPolygon: (pts) => setArea(pts),
  onPick: (p) => pick(p),
  onCursor: (p) => { if (S.image) $("cursor").textContent = `row ${p.row.toFixed(0)}, col ${p.col.toFixed(0)}`; },
  draw: (ctx, v) => drawOverlay(ctx, v),
});

async function openImage(file, labelTexts) {
  say($("image-out"), `Reading ${file.name}…`);
  try {
    const im = await readImage(file);
    const lab = readLabels(labelTexts);
    S.name = file.name; S.image = im; S.valid = noDataMask(im.data); S.dem = null;
    $("file-dem").value = ""; say($("dem-out"), "");
    let pixel = lab.pixel_m ?? im.pixel_m;
    if (pixel && im.reduce) pixel *= 2 ** im.reduce;
    if (lab.scaling !== null) for (let i = 0; i < im.data.length; i++) im.data[i] = im.data[i] * lab.scaling + lab.offset;
    if (pixel) $("pixel").value = +pixel.toPrecision(6);
    if (lab.incidence !== null) $("incidence").value = +lab.incidence.toFixed(3);
    if (lab.azimuth !== null) $("azimuth").value = +lab.azimuth.toFixed(3);
    defaultSizes();
    await viewer.setImage(displayRgba(im.data, im.width, im.height, S.valid), im.width, im.height);
    const parts = [`${im.width} × ${im.height} pixels`];
    if (lab.product) parts.push(lab.product);
    if (lab.scaling !== null) parts.push("DN converted to I/F");
    if (!pixel) parts.push("enter the pixel scale");
    if (lab.azimuth === null) parts.push("check the sun azimuth");
    say($("image-out"), parts.join(" · ") + (im.note ? `. ${im.note}` : ""));
    loadLabels();
    showModel();
    $("run").disabled = false;
  } catch (e) {
    say($("image-out"), e.message, true);
  }
}

function defaultSizes() {
  const px = Number($("pixel").value);
  if (!(px > 0)) return;
  $("dmin").value = +(Math.max(10 * px, 1)).toPrecision(2);
  $("dmax").value = +(Math.min(Math.min(S.image.width, S.image.height) * px / 4, 3000)).toPrecision(2);
}

$("file-image").addEventListener("change", async () => {
  const f = $("file-image").files[0];
  if (!f) return;
  const texts = await Promise.all([...$("file-labels").files].map((l) => l.text()));
  openImage(f, texts);
});
$("file-labels").addEventListener("change", async () => {
  const f = $("file-image").files[0];
  if (f) openImage(f, await Promise.all([...$("file-labels").files].map((l) => l.text())));
});
$("load-example").addEventListener("click", async () => {
  const r = await fetch(EXAMPLE);
  if (!r.ok) return say($("image-out"), "Example not found", true);
  const texts = await Promise.all(EXAMPLE_LABELS.map((u) => fetch(u).then((x) => (x.ok ? x.text() : ""))));
  openImage(new File([await r.blob()], "ESP_016287_2205_crop.png", { type: "image/png" }), texts);
});
$("pixel").addEventListener("change", () => { if (S.image) defaultSizes(); showModel(); });

// ---- DEM (optional) ---------------------------------------------------------------------------
async function openDem(file) {
  if (!S.image) return say($("dem-out"), "Open the image first: the DEM is placed on its grid.", true);
  say($("dem-out"), `Reading ${file.name}…`);
  try {
    const t = readTiff(await file.arrayBuffer());
    if (t.width * t.height > 64e6) throw new RangeError("DEM larger than 64 Mpixel: crop it first");
    const ratio = (t.width / t.height) / (S.image.width / S.image.height);
    if (Math.abs(Math.log(ratio)) > 0.02) throw new RangeError(`the DEM's shape (${t.width} × ${t.height}) differs from the image's (${S.image.width} × ${S.image.height}): cut both to the same ground`);
    const z = resampleToGrid(t.data, t.height, t.width, S.image.height, S.image.width);
    let n = 0, lo = Infinity, hi = -Infinity;
    for (const v of z) if (Number.isFinite(v)) { n++; lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (n < 0.1 * z.length) throw new RangeError("the DEM has heights for under a tenth of the image");
    if (hi - lo > 3e4) throw new RangeError("heights span more than 30 km: is this a DEM in metres?");
    S.dem = z;
    const post = Number($("pixel").value) * S.image.width / t.width;
    say($("dem-out"), `${t.width} × ${t.height} posts (${Number.isFinite(post) ? post.toPrecision(2) + " m" : "spacing from the image"}), heights ${lo.toFixed(0)} to ${hi.toFixed(0)} m, placed on the image grid.`);
  } catch (e) {
    S.dem = null;
    say($("dem-out"), e.message, true);
  }
  showModel();
}
$("file-dem").addEventListener("change", () => { const f = $("file-dem").files[0]; if (f) openDem(f); });
$("load-example-dem").addEventListener("click", async () => {
  if (!S.image) return say($("dem-out"), "Load the example image first.", true);
  const r = await fetch(EXAMPLE_DEM);
  if (!r.ok) return say($("dem-out"), "Example DTM not found", true);
  openDem(new File([await r.blob()], "ESP_016287_2205_crop_dtm.tif", { type: "image/tiff" }));
});

// ---- detection --------------------------------------------------------------------------------
// The classifier follows the data: the pixel scale picks the CTX or the HiRISE model, a DEM the
// model that also reads the topography (web/models/index.json, written by scripts/export_models.py).
async function manifest() {
  if (!S.manifest) {
    const r = await fetch(new URL("index.json", MODELS));
    if (!r.ok) throw new Error("model list not found");
    S.manifest = await r.json();
  }
  return S.manifest;
}

async function pickModel(pixel) {
  const { model: m, note } = chooseModel(await manifest(), pixel, !!S.dem);
  if (!S.models[m.id]) {
    const r = await fetch(new URL(m.file, MODELS));
    if (!r.ok) throw new Error(`model ${m.title} not found`);
    S.models[m.id] = await r.json();
  }
  return { entry: m, model: S.models[m.id], note };
}

async function showModel() {
  const px = Number($("pixel").value);
  if (!(px > 0)) return say($("model-out"), "Enter the pixel scale to choose a model.");
  try {
    const { model: m, note } = chooseModel(await manifest(), px, !!S.dem);
    const h = m.held_out;
    say($("model-out"), `Model: ${m.title}. On images it never saw: ROC area ${h.auc}, craters in the top 50 ${Math.round(100 * h.craters_in_top_50)}%, `
      + `precision ${h["precision_at_recall_0.5"]} at half the craters found (${h.craters} craters among ${h.labelled} labelled candidates).${note ? " " + note : ""}`);
  } catch (e) {
    say($("model-out"), e.message, true);
  }
}

function region() {
  const where = document.querySelector("input[name=where]:checked").value;
  const { width: w, height: h } = S.image;
  if (where === "all") return [0, 0, h, w];
  if (where === "area") {
    if (!S.area) throw new RangeError("Outline a count area first (step 5), or detect in the view");
    const rs = S.area.map((p) => p.row), cs = S.area.map((p) => p.col);
    return [Math.max(0, Math.floor(Math.min(...rs))), Math.max(0, Math.floor(Math.min(...cs))), Math.min(h, Math.ceil(Math.max(...rs)) + 1), Math.min(w, Math.ceil(Math.max(...cs)) + 1)];
  }
  return viewer.visible();
}

$("run").addEventListener("click", async () => {
  const out = $("detect-out");
  try {
    const g = geometry();
    const dMin = num("dmin", "D min", 0.1, 1e5), dMax = num("dmax", "D max", 0.1, 1e5);
    const threshold = num("threshold", "Score cut", 0, 0.95);
    if (!(dMax > dMin)) throw new RangeError("D max must be larger than D min");
    if (dMin < 10 * g.pixel * 0.999) throw new RangeError(`D min below 10 pixels (${(10 * g.pixel).toPrecision(2)} m) is under what the detector resolves well`);
    const [r0, c0, r1, c1] = region();
    const h = r1 - r0, w = c1 - c0;
    const up = dMin < 2 * 5 * g.pixel ? 4 : 1;
    if (h * w * up > 16e6) throw new RangeError("Region larger than 16 Mpixel: zoom in, outline a smaller count area, or raise D min");
    if (Math.min(h, w) * g.pixel < 2 * dMax) throw new RangeError("The region is narrower than twice D max: zoom out or lower D max");
    const crop = cropImage(S.image, r0, c0, h, w);
    const valid = S.valid ? cropImage({ ...S.image, data: S.valid }, r0, c0, h, w).data.map((v) => (v ? 1 : 0)) : null;
    $("run").disabled = true; $("progress").hidden = false;
    S.pool ??= new DetectorPool();
    const t0 = performance.now();
    const chosen = await pickModel(g.pixel);
    const dem = chosen.entry.dem ? cropImage({ ...S.image, data: S.dem }, r0, c0, h, w).data : null;
    S.scored = chosen.model;
    const dets = await S.pool.detect(crop.data, h, w, g.pixel, makeSun(g.incidence, g.azimuth),
      { dMin, dMax, threshold, snrMin: 3, nmsRatio: 2, valid }, chosen.model,
      (f, stage) => { $("progress").value = f; say(out, `${stage}…`); }, dem);
    mergeDetections(dets.map((d) => ({ ...d, row: d.row + r0, col: d.col + c0 })), [r0, c0, r1, c1]);
    say(out, `${dets.length} candidates in ${((performance.now() - t0) / 1000).toFixed(0)} s (${w} × ${h} pixels), scored by the ${chosen.entry.title} model.`);
  } catch (e) {
    say(out, e.message, true);
  } finally {
    $("run").disabled = !S.image; $("progress").hidden = true;
  }
});

const same = (a, b) => Math.hypot(a.row - b.row, a.col - b.col) < 0.5 * Math.max(a.diameter_m, b.diameter_m) / 2 / S.labels.pixel &&
  Math.max(a.diameter_m, b.diameter_m) / Math.min(a.diameter_m, b.diameter_m) < 1.5;

function mergeDetections(dets, [r0, c0, r1, c1]) {
  S.labels.pixel = geometry().pixel;
  const inside = (c) => c.row >= r0 && c.row < r1 && c.col >= c0 && c.col < c1;
  const kept = S.cands.filter((c) => c.label || c.source === "drawn" || !inside(c));
  let id = Math.max(0, ...S.cands.map((c) => c.id)) + 1;
  for (const d of dets) {
    if (kept.some((c) => (c.label || c.source === "drawn") && same(c, d))) continue;
    kept.push({ id: id++, row: d.row, col: d.col, diameter_m: d.diameter_m, score: d.score, snr: d.snr, kd: d.template_degradation, p: d.p, source: "detector", label: null, grade: null });
  }
  S.cands = kept;
  saveLabels(); buildQueue(); viewer.render();
}

function addDrawn(row, col, rPx) {
  if (!S.image) return;
  let px;
  try { px = geometry().pixel; } catch (e) { return say($("detect-out"), e.message, true); }
  const id = Math.max(0, ...S.cands.map((c) => c.id)) + 1;
  S.cands.push({ id, row, col, diameter_m: 2 * rPx * px, score: null, snr: null, kd: null, p: null, source: "drawn", label: "crater", grade: null });
  saveLabels(); buildQueue();
  S.current = S.queue.indexOf(S.cands.length - 1);
  showCurrent();
}

function pick(p) {
  const px = Number($("pixel").value) || 1;
  let best = -1, bd = Infinity;
  S.cands.forEach((c, i) => {
    const r = c.diameter_m / 2 / px, d = Math.hypot(c.row - p.row, c.col - p.col);
    if (d < Math.max(r, 3) && d / Math.max(r, 1) < bd) { best = i; bd = d / Math.max(r, 1); }
  });
  if (best < 0) return;
  let k = S.queue.indexOf(best);
  if (k < 0) { S.queue.unshift(best); k = 0; }
  S.current = k; showCurrent(false);
}

// ---- review queue -----------------------------------------------------------------------------
function buildQueue() {
  const order = $("order").value, idx = S.cands.map((_, i) => i);
  const pOf = (c) => (c.p ?? 0.5);
  const unc = (c) => Math.abs(pOf(c) - 0.5);
  if (order === "probability") idx.sort((a, b) => pOf(S.cands[b]) - pOf(S.cands[a]));
  else if (order === "size") idx.sort((a, b) => S.cands[b].diameter_m - S.cands[a].diameter_m);
  else idx.sort((a, b) => unc(S.cands[a]) - unc(S.cands[b]));
  S.queue = order === "unlabelled" ? idx.filter((i) => !S.cands[i].label) : idx;
  if (S.current >= S.queue.length) S.current = S.queue.length - 1;
  if (S.current < 0 && S.queue.length) S.current = 0;
  showCurrent();
}
$("order").addEventListener("change", () => { S.current = 0; buildQueue(); });

function showCurrent(move = true) {
  stats();
  const i = S.queue[S.current], c = S.cands[i];
  const z = $("zoom"), ctx = z.getContext("2d");
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, z.width, z.height);
  document.querySelectorAll("[data-label],[data-grade]").forEach((b) => b.classList.remove("on"));
  if (!c) { $("cand-info").textContent = S.cands.length ? "Nothing left in this order." : "No candidates yet."; viewer.render(); return; }
  const px = Number($("pixel").value) || 1, r = c.diameter_m / 2 / px, span = Math.max(8 * r, 24);
  if (move) viewer.focus(c.row, c.col, Math.max(span * 1.6, 60));
  if (viewer.bitmap) {
    ctx.imageSmoothingEnabled = span > z.width;
    ctx.drawImage(viewer.bitmap, c.col + 0.5 - span / 2, c.row + 0.5 - span / 2, span, span, 0, 0, z.width, z.height);
    ctx.strokeStyle = "#ffd34d"; ctx.setLineDash([5, 4]); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(z.width / 2, z.height / 2, (r / span) * z.width, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
  }
  const parts = [`#${S.current + 1} of ${S.queue.length}`, `D = ${c.diameter_m.toFixed(1)} m`];
  if (c.p !== null && c.p !== undefined) parts.push(`p = ${c.p.toFixed(2)}`);
  if (c.score !== null && c.score !== undefined) parts.push(`score ${c.score.toFixed(2)}`);
  parts.push(c.source === "drawn" ? "drawn by you" : "detector");
  if (c.label) parts.push(`label: ${c.label}${c.grade ? `, ${c.grade}` : ""}`);
  $("cand-info").textContent = parts.join(" · ");
  if (c.label) document.querySelector(`[data-label=${c.label}]`)?.classList.add("on");
  if (c.grade) document.querySelector(`[data-grade=${c.grade}]`)?.classList.add("on");
  viewer.render();
}

function setLabel(label, grade = null) {
  const c = S.cands[S.queue[S.current]];
  if (!c) return;
  c.label = label; c.grade = label === "crater" ? grade ?? c.grade : null;
  saveLabels();
  step(1);
}
function step(d) {
  if (!S.queue.length) return;
  S.current = Math.min(Math.max(S.current + d, 0), S.queue.length - 1);
  showCurrent();
}
document.querySelectorAll("[data-label]").forEach((b) => b.addEventListener("click", () => setLabel(b.dataset.label)));
document.querySelectorAll("[data-grade]").forEach((b) => b.addEventListener("click", () => setLabel("crater", b.dataset.grade)));
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
document.addEventListener("keydown", (e) => {
  if ($("tab-image").hidden || e.target.matches("input, select, textarea")) return;
  const k = e.key.toLowerCase();
  const act = { y: () => setLabel("crater"), n: () => setLabel("not"), 1: () => setLabel("crater", "fresh"), 2: () => setLabel("crater", "moderate"),
    3: () => setLabel("crater", "heavy"), arrowright: () => step(1), arrowleft: () => step(-1), j: () => step(1), k: () => step(-1),
    delete: () => removeCurrent(), backspace: () => removeCurrent() }[k];
  if (act) { e.preventDefault(); act(); }
});
function removeCurrent() {
  const i = S.queue[S.current];
  if (i === undefined || S.cands[i].source !== "drawn") return;
  S.cands.splice(i, 1); saveLabels(); buildQueue();
}

function stats() {
  const lab = S.cands.filter((c) => c.label);
  const yes = lab.filter((c) => c.label === "crater");
  const g = (x) => yes.filter((c) => c.grade === x).length;
  $("label-stats").textContent = S.cands.length
    ? `${S.cands.length} candidates · ${lab.length} labelled: ${yes.length} craters (${g("fresh")} fresh, ${g("moderate")} moderate, ${g("heavy")} heavy), ${lab.length - yes.length} not`
    : "";
}

// ---- overlay ----------------------------------------------------------------------------------
function colourOf(p) {
  const t = Math.min(Math.max(p ?? 0.5, 0), 1);
  return `hsl(${50 - 50 * (1 - t)}, 100%, ${45 + 15 * t}%)`;
}
function drawOverlay(ctx, v) {
  if (!S.image) return;
  const px = Number($("pixel").value) || 1, pmin = Number($("pmin").value) || 0;
  const cur = S.cands[S.queue[S.current]];
  if (S.area) {
    ctx.strokeStyle = "#5fd4ff"; ctx.lineWidth = 2; ctx.fillStyle = "#5fd4ff12"; ctx.beginPath();
    S.area.forEach((p, i) => (i ? ctx.lineTo(v.sx(p.col), v.sy(p.row)) : ctx.moveTo(v.sx(p.col), v.sy(p.row))));
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
  for (const c of S.cands) {
    if (!c.label && c.source === "detector" && (c.p ?? 1) < pmin && c !== cur) continue;
    const r = (c.diameter_m / 2 / px) * v.scale;
    if (r < 1.5) continue;
    ctx.lineWidth = c === cur ? 3 : 1.6;
    ctx.strokeStyle = c.label === "crater" ? "#4ade80" : c.label === "not" ? "#ff5d6c" : colourOf(c.p);
    ctx.setLineDash(c.label ? [] : [5, 3]);
    ctx.beginPath(); ctx.arc(v.sx(c.col), v.sy(c.row), r, 0, 2 * Math.PI); ctx.stroke();
  }
  ctx.setLineDash([]);
  // sun arrow, top right: points toward the sun
  try {
    const az = (geometry().azimuth * Math.PI) / 180, x = v.cv.getBoundingClientRect().width - 44, y = 44;
    ctx.strokeStyle = "#ffd34d"; ctx.fillStyle = "#ffd34d"; ctx.lineWidth = 2;
    const dx = Math.sin(az) * 26, dy = -Math.cos(az) * 26;
    ctx.beginPath(); ctx.moveTo(x - dx, y - dy); ctx.lineTo(x + dx, y + dy); ctx.stroke();
    ctx.beginPath(); ctx.arc(x + dx, y + dy, 6, 0, 2 * Math.PI); ctx.fill();
    ctx.font = "12px system-ui"; ctx.fillText("sun", x - 12, y + 40);
  } catch { /* geometry not set yet */ }
}
$("pmin").addEventListener("change", () => viewer.render());
for (const id of ["pixel", "azimuth"]) $(id).addEventListener("change", () => viewer.render());

document.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-tool]").forEach((x) => x.classList.toggle("on", x === b));
  viewer.setTool(b.dataset.tool);
}));
$("fit").addEventListener("click", () => viewer.fit());

// ---- count area -------------------------------------------------------------------------------
function polygonArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) { const p = pts[i], q = pts[(i + 1) % pts.length]; a += p.col * q.row - q.col * p.row; }
  return Math.abs(a) / 2;
}
function insidePoly(pts, row, col) {
  let ins = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const a = pts[i], b = pts[j];
    if ((a.row > row) !== (b.row > row) && col < ((b.col - a.col) * (row - a.row)) / (b.row - a.row) + a.col) ins = !ins;
  }
  return ins;
}
function setArea(pts) { S.area = pts; saveLabels(); areaText(); }
function areaKm2() {
  const px = Number($("pixel").value);
  if (!(px > 0) || !S.image) return null;
  let pixels;
  if (S.area) pixels = polygonArea(S.area);
  else if (S.valid) pixels = S.valid.reduce((s, v) => s + v, 0);
  else pixels = S.image.width * S.image.height;
  return (pixels * px * px) / 1e6;
}
function areaText() {
  const a = areaKm2();
  $("area-out").textContent = a === null ? "" : `${S.area ? "Outlined area" : "Whole image"}: ${a.toPrecision(4)} km²`;
  viewer.render();
}
$("clear-area").addEventListener("click", () => setArea(null));

// ---- labels: storage, export, import ---------------------------------------------------------
const key = () => `mcc-labels:${S.name}:${S.image?.width}x${S.image?.height}`;
function saveLabels() {
  try { localStorage.setItem(key(), JSON.stringify({ cands: S.cands, area: S.area })); } catch { /* storage full or private */ }
}
function loadLabels() {
  S.cands = []; S.area = null; S.current = -1;
  try {
    const v = JSON.parse(localStorage.getItem(key()) || "null");
    if (v && Array.isArray(v.cands)) { S.cands = v.cands.filter(validRecord); S.area = Array.isArray(v.area) ? v.area : null; }
  } catch { /* ignore a damaged record */ }
  buildQueue(); areaText();
}
const validRecord = (c) => c && [c.row, c.col, c.diameter_m].every(Number.isFinite) && c.diameter_m > 0;

const COLS = ["row", "col", "diameter_m", "label", "grade", "source", "p", "score", "snr"];
$("export-labels").addEventListener("click", () => {
  if (!S.cands.length) return;
  let g = {};
  try { g = geometry(); } catch { /* leave blank */ }
  const head = [
    `# Mars Crater Classifier labels: ${S.name.replace(/[\r\n]/g, " ")}`,
    `# image_width=${S.image.width} image_height=${S.image.height} pixel_m=${g.pixel ?? ""} incidence_deg=${g.incidence ?? ""} azimuth_deg=${g.azimuth ?? ""}`,
    "# rows run south and columns east from the centre of the top-left pixel; label crater|not|blank; grade fresh|moderate|heavy|blank",
    COLS.join(","),
  ];
  const rows = S.cands.map((c) => COLS.map((k) => (c[k] === null || c[k] === undefined ? "" : typeof c[k] === "number" ? +c[k].toPrecision(7) : c[k])).join(","));
  download(`${S.name.replace(/\.[^.]+$/, "")}_labels.csv`, head.concat(rows).join("\n") + "\n", "text/csv");
});
$("import-labels").addEventListener("change", async () => {
  const f = $("import-labels").files[0];
  if (!f || !S.image) return;
  if (f.size > 20e6) return say($("detect-out"), "Label file larger than 20 MB", true);
  const lines = (await f.text()).split(/\r?\n/).filter((l) => l && !l.startsWith("#"));
  const head = lines[0].split(",");
  if (!["row", "col", "diameter_m"].every((k) => head.includes(k))) return say($("detect-out"), "Label file needs row, col and diameter_m columns", true);
  let id = Math.max(0, ...S.cands.map((c) => c.id)) + 1, n = 0;
  for (const l of lines.slice(1)) {
    const v = Object.fromEntries(l.split(",").map((x, i) => [head[i], x]));
    const c = { id: id++, row: +v.row, col: +v.col, diameter_m: +v.diameter_m, label: ["crater", "not"].includes(v.label) ? v.label : null,
      grade: ["fresh", "moderate", "heavy"].includes(v.grade) ? v.grade : null, source: v.source === "drawn" ? "drawn" : "detector",
      p: v.p === "" || v.p === undefined ? null : +v.p, score: v.score ? +v.score : null, snr: v.snr ? +v.snr : null };
    if (validRecord(c)) { S.cands.push(c); n++; }
  }
  saveLabels(); buildQueue();
  say($("detect-out"), `${n} labels imported.`);
});

// ---- age diagram ------------------------------------------------------------------------------
const tabs = mountTabs(document.querySelector(".page-tabs"), (name) => { if (name === "label") import("./labelset.js").then((m) => m.mountLabelSet()); if (name === "age") updateAge(); if (name === "image") viewer.resize(); });
$("to-age").addEventListener("click", () => { history.replaceState(null, "", "#age"); tabs("age"); });

// The detected-to-true ratio per size, where the model in use carries one (measured against a
// catalogue); the models trained on people's labels carry none, so their sums are not scaled.
function completenessFactor(dM, px) {
  const c = S.scored?.completeness;
  if (!c) return 1;
  const dPx = dM / px;
  for (let i = 0; i < c.edges_px.length - 1; i++) if (dPx >= c.edges_px[i] && dPx < c.edges_px[i + 1]) return Number.isFinite(c.ratio[i]) ? c.ratio[i] : 1;
  return 1;
}

function ageCraters() {
  const src = $("age-source").value, grade = $("age-grade").value;
  if (src === "file") return { d: S.diamFile ?? [], w: (S.diamFile ?? []).map(() => 1) };
  const px = geometry().pixel;
  const inArea = (c) => !S.area || insidePoly(S.area, c.row, c.col);
  const okGrade = (c) => grade === "all" || (grade === "fresh" ? c.grade === "fresh" : ["fresh", "moderate"].includes(c.grade));
  const d = [], w = [];
  for (const c of S.cands) {
    if (!inArea(c)) continue;
    let wt;
    if (c.label === "crater") wt = okGrade(c) ? 1 : 0;
    else if (c.label === "not" || src === "labels" || grade !== "all") wt = 0;
    else wt = (c.p ?? 0) * (src === "corrected" ? completenessFactor(c.diameter_m, px) : 1);
    if (wt > 0) { d.push(c.diameter_m); w.push(wt); }
  }
  return { d, w };
}

function updateAge() {
  const out = $("age-out"), note = $("age-note");
  $("file-row").hidden = $("age-source").value !== "file";
  try {
    const fromFile = $("age-source").value === "file";
    if (!fromFile && !S.image) throw new RangeError("Open an image on the Image tab, or choose a file of diameters");
    if (!fromFile) { const a = areaKm2(); if (a && !$("age-area").dataset.user) $("age-area").value = +a.toPrecision(5); }
    const area = num("age-area", "Area", 1e-4, 1e8);
    const lo = num("fit-min", "Fit D min", 0.1, 1e6), hi = num("fit-max", "Fit D max", 0.1, 1e6);
    if (!(hi > lo)) throw new RangeError("Fit D max must be larger than Fit D min");
    const { d, w } = ageCraters();
    if (!d.length) throw new RangeError($("age-source").value === "labels" ? "No labelled craters in the count area yet" : "No craters to count");
    const pts = cumulativeBinned(d.map((x) => x / 1e3), area, w);
    const n = Math.round(d.reduce((s, x, i) => s + (x >= lo && x < hi ? w[i] : 0), 0));
    const age = poissonAge(n, lo, hi, area);
    const src = $("age-source").selectedOptions[0].textContent;
    say(out, `${n} craters between ${lo} and ${hi} m on ${area.toPrecision(4)} km²: ${formatAge(age)}`);
    const notes = [];
    if ($("age-source").value === "auto") notes.push("Automatic counts miss craters (about half at D ≥ 100 m on the CTX benchmark), so this age is a lower limit; the corrected count removes that bias on average.");
    if ($("age-source").value === "corrected") notes.push("Completeness from the leave-one-tile-out CTX benchmark, by diameter in pixels; on single 25 km tiles the corrected count still scatters by a factor 1.7 about the human count (Methods, Validation). Use it for a first estimate, then label.");
    if ($("age-source").value !== "labels" && !fromFile && geometry().pixel < 6)
      notes.unshift("Caution: the classifier and its completeness were trained on CTX at 12.5 m/pixel. On HiRISE brain coral they do not hold yet (Methods, Validation): count your labelled craters instead.");
    if (n < 10) notes.push("Fewer than 10 craters in the fit range: the age rests on very few craters.");
    note.textContent = notes.join(" ");
    drawCsfd($("csfd"), [{ points: pts, label: `${src} (${d.length} craters)` }],
      { dMin: lo / 1e3, dMax: hi / 1e3, age: age.median, label: `Poisson fit ${lo}–${hi} m: ${formatAge(age)}` },
      { title: `${S.name && !fromFile ? S.name : "Crater count"}: size-frequency distribution` });
    drawAgePdf($("age-pdf"), age, `Model age, ${n} craters of ${lo}–${hi} m`);
    S.lastAge = { pts, d, w, area };
  } catch (e) {
    say(out, e.message, true); note.textContent = "";
  }
}
for (const id of ["age-source", "age-grade", "fit-min", "fit-max"]) $(id).addEventListener("change", updateAge);
$("age-area").addEventListener("change", () => { $("age-area").dataset.user = "1"; updateAge(); });
$("file-diam").addEventListener("change", async () => {
  const f = $("file-diam").files[0];
  if (!f) return;
  if (f.size > 20e6) return say($("age-out"), "File larger than 20 MB", true);
  const text = await f.text();
  const kmFile = /crater\s*=\s*\{/.test(text);
  S.diamFile = [];
  for (const line of text.split(/\r?\n/)) {
    const v = Number(line.split(/[,;\t ]/).find((s) => s.trim() !== ""));
    if (Number.isFinite(v) && v > 0 && v < 1e7) S.diamFile.push(kmFile ? v * 1e3 : v);
  }
  const area = /area\s*=\s*([\d.eE+-]+)/.exec(text);
  if (area) { $("age-area").value = area[1]; $("age-area").dataset.user = "1"; }
  updateAge();
});
$("save-csfd").addEventListener("click", () => downloadCanvas($("csfd"), "csfd_age_diagram.png"));
$("save-diam").addEventListener("click", () => {
  if (!S.lastAge) return;
  const { d, w, area } = S.lastAge;
  const keep = d.filter((_, i) => w[i] >= 0.5).sort((a, b) => b - a);
  download("craters.diam", [`area=${area}`, "crater={diameter", ...keep.map((x) => (x / 1e3).toFixed(10)), "}"].join("\n") + "\n");
});
$("save-csv").addEventListener("click", () => {
  if (!S.lastAge) return;
  download("csfd_points.csv", ["diameter_km,cumulative_density_km-2,error_km-2", ...S.lastAge.pts.map((p) => `${p.d},${p.y},${p.err}`)].join("\n") + "\n", "text/csv");
});

// ---- age from a count (Table 1) --------------------------------------------------------------
function countAge(ev) {
  ev?.preventDefault();
  try {
    const n = num("n", "n", 0, 1e7);
    if (!Number.isInteger(n)) throw new RangeError("n must be a whole number");
    const lo = num("c-dmin", "D min", 0.1, 1e6), hi = num("c-dmax", "D max", 0.1, 1e6), area = num("c-area", "Area", 1e-4, 1e8);
    if (!(hi > lo)) throw new RangeError("D max must be larger than D min");
    const a = poissonAge(n, lo, hi, area);
    say($("count-out"), `Model age ${formatAge(a)}, n = ${n}`);
    drawAgePdf($("count-pdf"), a, `Model age, ${n} craters of ${lo}–${hi} m on ${area} km²`);
  } catch (e) { say($("count-out"), e.message, true); }
}
$("count-form").addEventListener("submit", countAge);
fetch(new URL("../../data/morgan2025_table1.csv", import.meta.url)).then((r) => (r.ok ? r.text() : "")).then((text) => {
  if (!text) { $("preset").disabled = true; return; }
  const lines = text.split("\n").filter((l) => l && !l.startsWith("#"));
  const head = lines[0].split(",");
  const rows = lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));
  rows.forEach((r, i) => {
    const o = document.createElement("option");
    o.value = String(i); o.textContent = `${r.region} ${r.landform}, ${r.population} (fit ${r.fit}): published ${r.age_ma} ± ${r.err_ma} Ma`;
    $("preset").append(o);
  });
  $("preset").addEventListener("change", () => {
    const r = rows[Number($("preset").value)];
    if (!r) return;
    $("n").value = r.n; $("c-dmin").value = r.d_min_m; $("c-dmax").value = r.d_max_m; $("c-area").value = r.area_km2;
    countAge();
  });
});
countAge();
showModel();
