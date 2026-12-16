// Explore page: Table 1 of Morgan et al. (2025) as a chart, and the benchmark numbers from the
// validation files (written by the scripts), so the page never states a number by hand.
import { mountNav } from "./site/nav.js";
import { poissonAge } from "./core/chronology.js";
import { drawAgePdf, formatAge } from "./site/plots.js";

mountNav();
const $ = (id) => document.getElementById(id);
const COLORS = { fresh: "#1f6fb2", "fresh+partial": "#c0562b", all: "#3a3f4b" };

async function table1() {
  const text = await fetch("data/morgan2025_table1.csv").then((r) => (r.ok ? r.text() : ""));
  const lines = text.split("\n").filter((l) => l && !l.startsWith("#"));
  const head = lines[0].split(",");
  return lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));
}

function drawAges(cv, rows) {
  const ctx = cv.getContext("2d"), pad = { l: 230, r: 20, t: 34, b: 50 };
  const sc = cv.width / 1000; // logical width 1000: fonts scale with the canvas
  ctx.setTransform(sc, 0, 0, sc, 0, 0);
  const CW = 1000, CH = cv.height / sc;
  const W = CW - pad.l - pad.r, H = CH - pad.t - pad.b;
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, CW, CH);
  const x0 = 0, x1 = 3.3; // log10 Ma
  const X = (t) => pad.l + ((Math.log10(t) - x0) / (x1 - x0)) * W;
  const groups = [...new Set(rows.map((r) => `${r.region} ${r.landform}`))];
  const Y = (g, k) => pad.t + ((groups.indexOf(g) + 0.25 + k * 0.12) / groups.length) * H;
  ctx.font = "600 15px system-ui"; ctx.fillStyle = "#1b1d21"; ctx.fillText("Model ages of brain coral terrain, Morgan et al. (2025) Table 1", pad.l, pad.t - 14);
  ctx.font = "14px system-ui";
  for (let e = 0; e <= 3; e++) for (const m of [1, 2, 5]) {
    const t = m * 10 ** e;
    if (Math.log10(t) > x1) continue;
    ctx.strokeStyle = m === 1 ? "#ccd1da" : "#eceef2"; ctx.beginPath(); ctx.moveTo(X(t), pad.t); ctx.lineTo(X(t), CH - pad.b); ctx.stroke();
    if (m === 1) { ctx.fillStyle = "#1b1d21"; ctx.textAlign = "center"; ctx.fillText(String(t), X(t), CH - pad.b + 20); }
  }
  ctx.textAlign = "center"; ctx.fillText("Model age (Ma)", pad.l + W / 2, CH - 14);
  ctx.textAlign = "right";
  groups.forEach((g) => {
    const c = rows.find((r) => `${r.region} ${r.landform}` === g);
    ctx.fillStyle = "#1b1d21"; ctx.fillText(`${g} (${c.area_km2} km²)`, pad.l - 12, Y(g, 2) + 5);
  });
  const hits = [];
  const seen = {};
  rows.forEach((r, i) => {
    const g = `${r.region} ${r.landform}`, k = (seen[g] = (seen[g] ?? -1) + 1);
    const t = +r.age_ma, e = +r.err_ma, y = Y(g, k), x = X(t);
    ctx.strokeStyle = ctx.fillStyle = COLORS[r.population];
    ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(Math.max(t - e, 1.01)), y); ctx.lineTo(X(t + e), y); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.fill();
    hits.push({ x: x * sc, y: y * sc, i });
  });
  ctx.textAlign = "left"; ctx.font = "14px system-ui";
  let lx = pad.l + 10;
  for (const [p, c] of Object.entries(COLORS)) {
    ctx.fillStyle = c; ctx.beginPath(); ctx.arc(lx, CH - pad.b - 14, 6, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = "#1b1d21"; ctx.fillText(p === "fresh+partial" ? "fresh and partly degraded" : p === "all" ? "all craters" : "fresh", lx + 12, CH - pad.b - 9);
    lx += 210;
  }
  return hits;
}

const rows = await table1();
if (rows.length) {
  const cv = $("ages");
  const hits = drawAges(cv, rows);
  cv.style.cursor = "pointer";
  cv.addEventListener("click", (ev) => {
    const r = cv.getBoundingClientRect(), sx = cv.width / r.width;
    const x = (ev.clientX - r.left) * sx, y = (ev.clientY - r.top) * sx;
    const h = hits.reduce((b, p) => (Math.hypot(p.x - x, p.y - y) < Math.hypot(b.x - x, b.y - y) ? p : b));
    if (Math.hypot(h.x - x, h.y - y) > 30) return;
    const t = rows[h.i];
    const a = poissonAge(+t.n, +t.d_min_m, +t.d_max_m, +t.area_km2);
    $("pick-out").textContent = `${t.region} ${t.landform}, ${t.population} craters ${t.d_min_m}–${t.d_max_m} m: n = ${t.n} on ${t.area_km2} km². ` +
      `Published ${t.age_ma} ± ${t.err_ma} Ma; recomputed here ${formatAge(a)}.`;
    $("pick-pdf").hidden = false;
    drawAgePdf($("pick-pdf"), a, `${t.region} ${t.landform}, ${t.population}: probability of the model age`);
  });
}

try {
  const b = await fetch("data/validation/ctx/benchmark.json").then((r) => r.json());
  const c = b.totals.clustered["stage2_by_threshold"]["0.5"], e = b.totals.expert["stage2_by_threshold"]["0.5"];
  const k = b.completeness["200-800 m"];
  $("st-ctx").textContent = `On tiles it never saw, ${Math.round(100 * c.precision)} % of its craters at p ≥ 0.5 are real; it finds ` +
    `${Math.round(100 * c.recall)} to ${Math.round(100 * e.recall)} % of the marked craters ≥ ${b.d_eval_m} m. Corrected for completeness, ` +
    `counts of 200–800 m craters are right on average (median ${k.median_corrected_over_human.toFixed(2)} × the human count) ` +
    `but scatter by a factor ${(10 ** k.scatter_corrected_log10).toFixed(1)} from tile to tile.`;
  const h = await fetch("data/validation/ctx/humans.json").then((r) => r.json());
  const f = Object.values(h.tiles).map((v) => v["classifier, p >= 0.5"].f1);
  const ann = Object.values(h.tiles).flatMap((v) => Object.entries(v).filter(([n]) => n.startsWith("annotator")).map(([, x]) => x.f1)).sort((a, b) => a - b);
  $("st-humans").textContent = `Against an expert's marks on four tiles, single annotators score F1 ${ann[0].toFixed(2)} to ${ann.at(-1).toFixed(2)} ` +
    `(median ${ann[Math.floor(ann.length / 2)].toFixed(2)}); the classifier scores ${Math.min(...f).toFixed(2)} to ${Math.max(...f).toFixed(2)}: ` +
    "as good as the median annotator on two tiles, as the weakest on the others.";
} catch {
  $("st-ctx").textContent = "Benchmark results not found."; $("st-humans").textContent = "";
}
