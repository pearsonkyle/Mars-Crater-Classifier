// Page logic: inputs are validated, and every user value reaches the page through textContent only.
import { cumulativeBinned, isochron, poissonAge } from "./chronology.js";

const $ = (id) => document.getElementById(id);
// Built site: data/ beside the page; repository checkout: ../data/reference/.
const TABLE1_URLS = ["data/morgan2025_table1.csv", "../data/reference/morgan2025_table1.csv"];

function say(el, text, isError = false) {
  el.textContent = text;
  el.classList.toggle("error", isError);
}

function fmtAge(a) {
  const f = (v) => (v >= 100 ? v.toFixed(0) : v.toPrecision(2));
  return `${f(a.median)} Ma (+${f(a.upper - a.median)} / −${f(a.median - a.lower)}), n = ${a.n}`;
}

// ---- plotting -------------------------------------------------------------
function axes(ctx, w, h, pad, x0, x1, y0, y1, xlab, ylab, log = true) {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#1b1d21";
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.fillStyle = "#1b1d21";
  ctx.font = "14px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(xlab, (pad.l + w - pad.r) / 2, h - 8);
  ctx.save();
  ctx.translate(16, (pad.t + h - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(ylab, 0, 0);
  ctx.restore();
  const X = (v) => pad.l + ((log ? Math.log10(v) : v) - x0) / (x1 - x0) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - ((log ? Math.log10(v) : v) - y0) / (y1 - y0) * (h - pad.t - pad.b);
  return { X, Y };
}

function drawPdf(a) {
  const cv = $("pdf");
  const ctx = cv.getContext("2d");
  const pad = { l: 60, r: 20, t: 16, b: 44 };
  const lo = Math.max(a.lower / 5, 1e-3);
  const hi = a.upper * 3;
  const x0 = Math.log10(lo);
  const x1 = Math.log10(hi);
  // Probability per log-age interval, scaled to its peak.
  const pts = [];
  let peak = 0;
  for (let i = 0; i < a.t.length; i++) {
    const tma = a.t[i] * 1e3;
    if (tma < lo || tma > hi) continue;
    const v = a.pdf[i] * a.t[i];
    pts.push([tma, v]);
    peak = Math.max(peak, v);
  }
  const { X, Y } = axes(ctx, cv.width, cv.height, pad, x0, x1, 0, 1.05, "Model age (Ma)", "Relative probability", false);
  const Xl = (v) => X(Math.log10(v));
  ctx.fillStyle = "#1b1d21";
  for (let e = Math.floor(x0); e <= Math.ceil(x1); e++) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= lo && v <= hi) ctx.fillText(String(Number(v.toPrecision(2))), Xl(v), cv.height - pad.b + 18);
    }
  }
  ctx.strokeStyle = "#b4532a";
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach(([t, v], i) => (i ? ctx.lineTo(Xl(t), Y(v / peak)) : ctx.moveTo(Xl(t), Y(v / peak))));
  ctx.stroke();
  ctx.setLineDash([4, 4]);
  for (const t of [a.lower, a.median, a.upper]) {
    ctx.beginPath();
    ctx.moveTo(Xl(t), Y(0));
    ctx.lineTo(Xl(t), Y(1.05));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.lineWidth = 1;
}

function drawCumulative(points, fit) {
  const cv = $("cum");
  const ctx = cv.getContext("2d");
  const pad = { l: 70, r: 20, t: 16, b: 44 };
  const x0 = -2;
  const x1 = 1;
  const y0 = -6;
  const y1 = 0;
  const { X, Y } = axes(ctx, cv.width, cv.height, pad, x0, x1, y0, y1, "Diameter (km)", "Cumulative density N(≥D) (km⁻²)");
  ctx.fillStyle = "#1b1d21";
  for (let e = x0; e <= x1; e++) ctx.fillText(String(10 ** e), X(10 ** e), cv.height - pad.b + 18);
  ctx.textAlign = "right";
  for (let e = y0; e <= y1; e++) ctx.fillText(`1e${e}`, pad.l - 6, Y(10 ** e) + 4);
  ctx.textAlign = "left";
  // Isochrons 1 Ma to 3 Ga.
  ctx.strokeStyle = "#c8ccd4";
  for (const t of [0.001, 0.01, 0.1, 1, 3]) {
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {
      const d = 10 ** (x0 + (i / 100) * (x1 - x0));
      const y = Math.max(isochron(d, t), 10 ** y0);
      i ? ctx.lineTo(X(d), Y(y)) : ctx.moveTo(X(d), Y(y));
    }
    ctx.stroke();
    // Label each isochron where it enters the frame.
    let dl = 10 ** x0;
    while (isochron(dl, t) > 10 ** (y1 - 0.15) && dl < 10 ** x1) dl *= 1.05;
    ctx.fillStyle = "#5b6270";
    ctx.fillText(t >= 1 ? `${t} Ga` : `${t * 1e3} Ma`, X(dl) + 4, Y(isochron(dl, t)) + 12);
  }
  if (fit) {
    ctx.strokeStyle = "#b4532a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 50; i++) {
      const d = fit.dMin * 10 ** ((i / 50) * Math.log10(fit.dMax / fit.dMin));
      i ? ctx.lineTo(X(d), Y(isochron(d, fit.age.median / 1e3))) : ctx.moveTo(X(d), Y(isochron(d, fit.age.median / 1e3)));
    }
    ctx.stroke();
    ctx.lineWidth = 1;
  }
  ctx.fillStyle = "#1b1d21";
  ctx.strokeStyle = "#1b1d21";
  for (const p of points) {
    if (p.y <= 0) continue;
    ctx.beginPath();
    ctx.arc(X(p.d), Y(p.y), 3.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(X(p.d), Y(p.y + p.err));
    ctx.lineTo(X(p.d), Y(Math.max(p.y - p.err, 10 ** y0)));
    ctx.stroke();
  }
}

// ---- model age from a count --------------------------------------------------
function readPositive(id, name, integer = false) {
  const v = Number($(id).value);
  if (!Number.isFinite(v) || v < 0 || (integer && !Number.isInteger(v))) throw new Error(`${name} must be a ${integer ? "whole " : ""}number ≥ 0`);
  return v;
}

function computeAge(ev) {
  ev?.preventDefault();
  try {
    const n = readPositive("n", "n", true);
    const dmin = readPositive("dmin", "D min");
    const dmax = readPositive("dmax", "D max");
    const area = readPositive("area", "Area");
    if (!(dmax > dmin && dmin > 0)) throw new Error("D max must be larger than D min");
    if (!(area > 0)) throw new Error("Area must be positive");
    const a = poissonAge(n, dmin, dmax, area);
    say($("age-out"), `Model age ${fmtAge(a)}`);
    drawPdf(a);
  } catch (e) {
    say($("age-out"), e.message, true);
  }
}

async function loadPresets() {
  try {
    let text = "";
    for (const url of TABLE1_URLS) {
      const r = await fetch(url);
      if (r.ok) {
        text = await r.text();
        break;
      }
    }
    if (!text) throw new Error("table not found");
    const lines = text.split("\n").filter((l) => l && !l.startsWith("#"));
    const head = lines[0].split(",");
    const rows = lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));
    const sel = $("preset");
    rows.forEach((r, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = `${r.region} ${r.landform}, ${r.population} (fit ${r.fit}): ${r.age_ma} Ma`;
      sel.append(o);
    });
    sel.addEventListener("change", () => {
      const r = rows[Number(sel.value)];
      if (!r) return;
      $("n").value = r.n;
      $("dmin").value = r.d_min_m;
      $("dmax").value = r.d_max_m;
      $("area").value = r.area_km2;
      computeAge();
    });
  } catch {
    $("preset").disabled = true;
  }
}

// ---- size-frequency distribution from a file ----------------------------------
let diametersM = [];

function parseDiameters(text) {
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const v = Number(line.split(/[,;\t ]/).find((s) => s.trim() !== ""));
    if (Number.isFinite(v) && v > 0 && v < 1e6) out.push(v);
  }
  return out;
}

function updateCsfd() {
  const out = $("csfd-out");
  try {
    if (!diametersM.length) {
      drawCumulative([], null);
      return;
    }
    const area = readPositive("csfd-area", "Area");
    const lo = readPositive("fit-min", "Fit D min");
    const hi = readPositive("fit-max", "Fit D max");
    if (!(area > 0)) throw new Error("Area must be positive");
    if (!(hi > lo && lo > 0)) throw new Error("Fit D max must be larger than Fit D min");
    const pts = cumulativeBinned(diametersM.map((d) => d / 1e3), area);
    const n = diametersM.filter((d) => d >= lo && d < hi).length;
    const age = poissonAge(n, lo, hi, area);
    say(out, `${diametersM.length} craters read. Between ${lo} and ${hi} m: ${fmtAge(age)}`);
    drawCumulative(pts, { dMin: lo / 1e3, dMax: hi / 1e3, age });
  } catch (e) {
    say(out, e.message, true);
  }
}

$("file").addEventListener("change", async (ev) => {
  const f = ev.target.files?.[0];
  if (!f) return;
  if (f.size > 20e6) return say($("csfd-out"), "File larger than 20 MB", true);
  diametersM = parseDiameters(await f.text());
  if (!diametersM.length) return say($("csfd-out"), "No diameters found in the file", true);
  updateCsfd();
});
for (const id of ["csfd-area", "fit-min", "fit-max"]) $(id).addEventListener("change", updateCsfd);
$("age-form").addEventListener("submit", computeAge);
loadPresets();
computeAge();
drawCumulative([], null);
