// The "Label HiRISE" tab: a grid of candidate chips (image | DTM shading) from web/labelsets/hirise/.
import { GRADE_KEYS, LABELS, cycle, fromCsv, toCsv } from "./labelcsv.js";
import { download } from "../site/plots.js";

const BASE = new URL("../../labelsets/hirise/", import.meta.url);
const KEY = "mcc-hirise-labels";
const GRADE_KEY = "mcc-hirise-grades";
const WHO = "mcc-labeller";
let PER_PAGE = 12;
let mounted = false;

const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };

export async function mountLabelSet() {
  if (mounted) return;
  mounted = true;
  const $ = (id) => document.getElementById(id);
  const grid = $("ls-grid"), sel = $("ls-scene"), who = $("ls-who"), progress = $("ls-progress");
  const labels = load(KEY, {});
  const grades = load(GRADE_KEY, {});
  who.value = load(WHO, "");
  who.addEventListener("change", () => save(WHO, who.value.trim().slice(0, 40)));
  let scenes;
  try {
    scenes = await (await fetch(new URL("index.json", BASE))).json();
  } catch {
    progress.textContent = "The label set could not be loaded.";
    return;
  }
  // Count sets (every candidate of a size) first: they give crater ages.
  scenes.sort((a, b) => (b.set !== "sample") - (a.set !== "sample"));
  for (const s of scenes) {
    const what = s.set === "sample" ? s.terrain : `${s.set} (${s.n})`;
    sel.append(new Option(`${s.scene} · ${what}`, s.file || s.scene));
  }
  let meta = null, sprite = null, page = 0, focus = 0, circles = true;

  const pages = () => Math.ceil(meta.items.length / PER_PAGE);
  const onPage = () => meta.items.slice(page * PER_PAGE, (page + 1) * PER_PAGE);
  const status = () => {
    const done = meta.items.filter((it) => it.id in labels).length;
    const all = Object.keys(labels).length;
    const order = meta.order === "random" ? "random order" : "most likely craters first";
    progress.textContent = `Page ${page + 1} of ${pages()} · ${order} · ${done} of ${meta.items.length} labelled in this set · ${all} in all`;
  };

  function drawChip(cv, k) {
    const c = meta.chip_px, cols = meta.columns;
    const r = Math.floor(k / cols), q = k % cols;
    const g = cv.getContext("2d");
    g.drawImage(sprite, q * 2 * c, r * c, 2 * c, c, 0, 0, cv.width, cv.height);
    if (!circles) return;
    const s = cv.height / c, rad = (c / 3.2 / 2) * s;
    g.strokeStyle = "rgba(95,212,255,0.85)";
    g.lineWidth = 1.5;
    for (const x0 of [0, c * s]) {
      g.beginPath(); g.arc(x0 + (c * s) / 2, (c * s) / 2, rad, 0, 2 * Math.PI); g.stroke();
    }
  }

  function setLabel(el, it, lab, grade) {
    if (lab === undefined) delete labels[it.id]; else labels[it.id] = lab;
    if (grade) grades[it.id] = grade;
    else if (lab !== 1) delete grades[it.id];
    save(KEY, labels);
    save(GRADE_KEY, grades);
    el.dataset.label = lab === undefined ? "" : String(lab);
    const g = lab === 1 && grades[it.id] ? ` · ${grades[it.id]}` : "";
    el.querySelector(".ls-tag").textContent = lab === undefined ? "" : LABELS[lab] + g;
    status();
  }

  function render() {
    const items = onPage(), start = page * PER_PAGE;
    grid.replaceChildren();
    items.forEach((it, j) => {
      const el = document.createElement("div");
      el.className = "ls-item"; el.tabIndex = j === focus ? 0 : -1; el.setAttribute("role", "gridcell");
      el.setAttribute("aria-label", `Candidate ${start + j + 1}, ${it.diameter_m} m`);
      const cv = document.createElement("canvas");
      cv.width = 2 * 2 * meta.chip_px; cv.height = 2 * meta.chip_px;
      drawChip(cv, start + j);
      const cap = document.createElement("div");
      cap.className = "ls-cap";
      const d = document.createElement("span"); d.textContent = `D ${Math.round(it.diameter_m)} m · ${meta.file?.startsWith("CTX") ? `CTX | HiRISE${it.region ? ` · ${it.region}` : ""}` : "image | DTM"}`;
      const tag = document.createElement("span"); tag.className = "ls-tag";
      cap.append(d, tag);
      el.append(cv, cap);
      setLabel(el, it, labels[it.id]);
      el.addEventListener("click", () => { focus = j; setLabel(el, it, cycle(labels[it.id])); });
      grid.append(el);
    });
    grid.children[Math.min(focus, items.length - 1)]?.focus({ preventScroll: true });
    status();
  }

  async function open(scene) {
    meta = await (await fetch(new URL(`${scene}.json`, BASE))).json();
    sprite = new Image();
    sprite.src = new URL(`${scene}.jpg`, BASE).href;
    await sprite.decode();
    page = 0; focus = 0;
    render();
  }
  const go = (d) => { page = Math.max(0, Math.min(pages() - 1, page + d)); focus = 0; render(); };
  sel.addEventListener("change", () => open(sel.value));
  $("ls-per").addEventListener("change", (e) => { PER_PAGE = Number(e.target.value) || 12; page = 0; focus = 0; render(); });
  $("ls-next").addEventListener("click", () => go(1));
  $("ls-prev").addEventListener("click", () => go(-1));
  $("ls-export").addEventListener("click", async () => {
    const all = [];
    for (const s of scenes) all.push(...(await (await fetch(new URL(`${s.file || s.scene}.json`, BASE))).json()).items);
    const name = (who.value.trim() || "anonymous").replace(/[^\w-]+/g, "_");
    download(`hirise_labels_${name}.csv`, toCsv(labels, all, who.value.trim(), undefined, grades), "text/csv");
  });
  $("ls-import").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const { labels: got, grades: gg, skipped } = fromCsv(await f.text());
      Object.assign(labels, got); Object.assign(grades, gg);
      save(KEY, labels); save(GRADE_KEY, grades); render();
      progress.textContent += ` · imported ${Object.keys(got).length}` + (skipped ? `, skipped ${skipped} malformed rows` : "");
    } catch (err) { progress.textContent = err.message; }
    e.target.value = "";
  });
  grid.addEventListener("keydown", (e) => {
    const items = onPage(), cells = [...grid.children];
    const cols = Math.max(1, Math.round(grid.clientWidth / cells[0].offsetWidth));
    const move = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: cols, ArrowUp: -cols }[e.key];
    const key = e.key.toLowerCase();
    const flip = { PageDown: 1, "]": 1, ".": 1, PageUp: -1, "[": -1, ",": -1 }[e.key];
    if (flip !== undefined) { e.preventDefault(); go(flip); return; }
    if (move !== undefined) {
      focus = Math.max(0, Math.min(items.length - 1, focus + move));
    } else if (key === "y" || key === "n" || key === "u") {
      setLabel(cells[focus], items[focus], { y: 1, n: 0, u: -1 }[key]);
      focus = Math.min(items.length - 1, focus + 1);
    } else if (e.key in GRADE_KEYS) {
      setLabel(cells[focus], items[focus], 1, GRADE_KEYS[e.key]);
      focus = Math.min(items.length - 1, focus + 1);
    } else if (key === "c") {
      circles = !circles; render(); e.preventDefault(); return;
    } else if (e.key === " ") {
      items.forEach((it, j) => { if (!(it.id in labels)) setLabel(cells[j], it, 0); });
      e.preventDefault(); go(1); return;
    } else return;
    e.preventDefault();
    cells.forEach((c, j) => { c.tabIndex = j === focus ? 0 : -1; });
    cells[focus].focus();
  });
  await open(scenes[0].file || scenes[0].scene);
}
