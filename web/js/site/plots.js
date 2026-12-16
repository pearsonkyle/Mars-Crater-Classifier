// Figures drawn on a canvas: the crater size-frequency diagram with isochrons (the "age diagram")
// and the probability of a model age. Figures are on white with titled axes so a saved PNG reads alone.
import { isochron } from "../core/chronology.js";

const INK = "#1b1d21", GRID = "#d6dae2", ACCENT = "#c0562b", SECOND = "#1f6fb2";

/** White frame in logical units 900 wide (the canvas may be larger: fonts and lines scale with it). */
function frame(cv, pad, title, xlab, ylab) {
  const ctx = cv.getContext("2d");
  const s = cv.width / 900, w = 900, h = cv.height / s;
  ctx.setTransform(s, 0, 0, s, 0, 0);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = INK; ctx.lineWidth = 1;
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.fillStyle = INK; ctx.font = "600 15px system-ui, sans-serif"; ctx.textAlign = "left";
  ctx.fillText(title, pad.l, pad.t - 10);
  ctx.font = "14px system-ui, sans-serif"; ctx.textAlign = "center";
  ctx.fillText(xlab, (pad.l + w - pad.r) / 2, h - 10);
  ctx.save(); ctx.translate(18, (pad.t + h - pad.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(ylab, 0, 0); ctx.restore();
  ctx.L = { w, h };
  return ctx;
}

const fmtAge = (tGa) => (tGa >= 1 ? `${tGa} Ga` : `${Math.round(tGa * 1e3)} Ma`);

/**
 * Cumulative size-frequency diagram. `series`: [{points: [{d, y, err}], label, color}] (d in km,
 * y in km^-2); `fit`: {dMin, dMax (km), age (Ma median), label}; isochrons at `ages` (Ga).
 */
export function drawCsfd(cv, series, fit = null, opts = {}) {
  const { title = "Crater size-frequency distribution", ages = [0.001, 0.01, 0.1, 1, 3] } = opts;
  const pts = series.flatMap((s) => s.points);
  const dMin = pts.length ? Math.min(...pts.map((p) => p.d)) : 0.01, dMax = pts.length ? Math.max(...pts.map((p) => p.d)) : 10;
  const x0 = Math.floor(Math.log10(dMin) - 0.05), x1 = Math.max(Math.ceil(Math.log10(dMax) + 0.05), x0 + 2);
  const ys = pts.map((p) => p.y).filter((v) => v > 0);
  const y1 = ys.length ? Math.ceil(Math.log10(Math.max(...ys)) + 0.3) : 0;
  const y0 = ys.length ? Math.min(Math.floor(Math.log10(Math.min(...ys)) - 0.5), y1 - 3) : -6;
  const pad = { l: 78, r: 22, t: 40, b: 50 };
  const ctx = frame(cv, pad, title, "Diameter, D (km)", "Cumulative density N(≥D) (km⁻²)");
  const W = ctx.L.w - pad.l - pad.r, H = ctx.L.h - pad.t - pad.b;
  const X = (d) => pad.l + ((Math.log10(d) - x0) / (x1 - x0)) * W;
  const Y = (y) => ctx.L.h - pad.b - ((Math.log10(y) - y0) / (y1 - y0)) * H;
  ctx.font = "13px system-ui, sans-serif";
  for (let e = x0; e <= x1; e++) {
    ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(X(10 ** e), pad.t); ctx.lineTo(X(10 ** e), ctx.L.h - pad.b); ctx.stroke();
    ctx.fillStyle = INK; ctx.textAlign = "center"; ctx.fillText(String(Number((10 ** e).toPrecision(1))), X(10 ** e), ctx.L.h - pad.b + 18);
  }
  for (let e = y0; e <= y1; e++) {
    ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(pad.l, Y(10 ** e)); ctx.lineTo(ctx.L.w - pad.r, Y(10 ** e)); ctx.stroke();
    ctx.fillStyle = INK; ctx.textAlign = "right"; ctx.fillText(`10${sup(e)}`, pad.l - 6, Y(10 ** e) + 4);
  }
  ctx.save(); ctx.beginPath(); ctx.rect(pad.l, pad.t, W, H); ctx.clip();
  ctx.strokeStyle = "#9aa3b2"; ctx.fillStyle = "#6b7383"; ctx.textAlign = "left";
  for (const t of ages) {
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const d = 10 ** (x0 + (i / 120) * (x1 - x0));
      const y = Math.max(isochron(d, t), 10 ** (y0 - 1));
      i ? ctx.lineTo(X(d), Y(y)) : ctx.moveTo(X(d), Y(y));
    }
    ctx.stroke();
    let d = 10 ** x0;
    while (isochron(d, t) > 10 ** (y1 - 0.2) && d < 10 ** x1) d *= 1.05;
    if (d < 10 ** x1) ctx.fillText(fmtAge(t), X(d) + 4, Y(isochron(d, t)) + 13);
  }
  if (fit) {
    ctx.fillStyle = "#c0562b14"; ctx.fillRect(X(fit.dMin), pad.t, X(fit.dMax) - X(fit.dMin), H);
    ctx.strokeStyle = ACCENT; ctx.lineWidth = 2.5; ctx.beginPath();
    for (let i = 0; i <= 60; i++) {
      const d = fit.dMin * (fit.dMax / fit.dMin) ** (i / 60);
      const y = isochron(d, fit.age / 1e3);
      i ? ctx.lineTo(X(d), Y(y)) : ctx.moveTo(X(d), Y(y));
    }
    ctx.stroke(); ctx.lineWidth = 1;
  }
  series.forEach((s, k) => {
    const c = s.color || (k ? SECOND : INK);
    ctx.strokeStyle = c; ctx.fillStyle = c;
    for (const p of s.points) {
      if (!(p.y > 0)) continue;
      ctx.beginPath(); ctx.moveTo(X(p.d), Y(p.y + p.err)); ctx.lineTo(X(p.d), Y(Math.max(p.y - p.err, 10 ** (y0 - 1)))); ctx.stroke();
      ctx.beginPath();
      if (k) ctx.rect(X(p.d) - 3.5, Y(p.y) - 3.5, 7, 7); else ctx.arc(X(p.d), Y(p.y), 3.8, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
  ctx.restore();
  // legend
  const items = series.map((s, k) => ({ label: s.label, color: s.color || (k ? SECOND : INK), box: k > 0 }));
  if (fit) items.push({ label: fit.label, color: ACCENT, line: true });
  items.push({ label: "Isochrons (Hartmann & Daubar 2016; Michael 2013)", color: "#9aa3b2", line: true });
  ctx.font = "13px system-ui, sans-serif"; ctx.textAlign = "left";
  let ly = pad.t + 18;
  const lx = ctx.L.w - pad.r - 330;
  ctx.fillStyle = "#ffffffe6"; ctx.fillRect(lx - 8, pad.t + 4, 330, items.length * 19 + 8);
  for (const it of items) {
    ctx.strokeStyle = it.color; ctx.fillStyle = it.color;
    if (it.line) { ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(lx, ly - 4); ctx.lineTo(lx + 18, ly - 4); ctx.stroke(); ctx.lineWidth = 1; }
    else if (it.box) ctx.fillRect(lx + 5, ly - 8, 7, 7);
    else { ctx.beginPath(); ctx.arc(lx + 9, ly - 4, 3.8, 0, 2 * Math.PI); ctx.fill(); }
    ctx.fillStyle = INK; ctx.fillText(it.label, lx + 26, ly);
    ly += 19;
  }
}

function sup(e) {
  const m = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return String(e).split("").map((c) => m[c]).join("");
}

/** Probability of the model age per log interval, with the median and 1-sigma range marked. */
export function drawAgePdf(cv, a, title = "Model age") {
  const pad = { l: 60, r: 22, t: 40, b: 50 };
  const ctx = frame(cv, pad, title, "Model age (Ma)", "Relative probability");
  const lo = Math.max(a.lower / 5, 1e-3), hi = a.upper * 3;
  const x0 = Math.log10(lo), x1 = Math.log10(hi);
  const W = ctx.L.w - pad.l - pad.r, H = ctx.L.h - pad.t - pad.b;
  const X = (t) => pad.l + ((Math.log10(t) - x0) / (x1 - x0)) * W;
  const Y = (v) => ctx.L.h - pad.b - (v / 1.08) * H;
  const pts = [];
  let peak = 0;
  for (let i = 0; i < a.t.length; i++) {
    const tma = a.t[i] * 1e3;
    if (tma < lo || tma > hi) continue;
    const v = a.pdf[i] * a.t[i];
    pts.push([tma, v]); peak = Math.max(peak, v);
  }
  ctx.font = "13px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.fillStyle = INK;
  for (let e = Math.floor(x0); e <= Math.ceil(x1); e++)
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= lo && v <= hi) ctx.fillText(String(Number(v.toPrecision(2))), X(v), ctx.L.h - pad.b + 18);
    }
  ctx.strokeStyle = ACCENT; ctx.lineWidth = 2.5; ctx.beginPath();
  pts.forEach(([t, v], i) => (i ? ctx.lineTo(X(t), Y(v / peak)) : ctx.moveTo(X(t), Y(v / peak))));
  ctx.stroke(); ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
  for (const t of [a.lower, a.median, a.upper]) { ctx.beginPath(); ctx.moveTo(X(t), Y(0)); ctx.lineTo(X(t), Y(1.05)); ctx.stroke(); }
  ctx.setLineDash([]);
}

export function formatAge(a) {
  const f = (v) => (v >= 100 ? v.toFixed(0) : v.toPrecision(2));
  return `${f(a.median)} Ma (+${f(a.upper - a.median)} / −${f(a.median - a.lower)})`;
}

/** Download text or a canvas as a file. */
export function download(name, content, type = "text/plain") {
  const url = content instanceof Blob ? URL.createObjectURL(content) : URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadCanvas(cv, name) {
  cv.toBlob((b) => b && download(name, b), "image/png");
}
