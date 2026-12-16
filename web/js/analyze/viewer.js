// Image viewer: pan and zoom (wheel, drag, pinch), circle and polygon drawing, overlays.
// Coordinates: image pixels (row, col), with (0, 0) the centre of the top-left pixel.

export class Viewer {
  constructor(canvas, { onCircle, onPolygon, onPick, onCursor, draw }) {
    this.cv = canvas; this.ctx = canvas.getContext("2d");
    this.cb = { onCircle, onPolygon, onPick, onCursor, draw };
    this.bitmap = null; this.w = 0; this.h = 0;
    this.scale = 1; this.ox = 0; this.oy = 0; // screen = image * scale + offset (CSS pixels)
    this.tool = "pan"; this.poly = []; this.drag = null; this.pointers = new Map();
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", (e) => this.up(e));
    canvas.addEventListener("pointercancel", (e) => this.pointers.delete(e.pointerId));
    canvas.addEventListener("dblclick", (e) => this.dbl(e));
  }

  resize() {
    const r = this.cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    this.cv.width = Math.max(1, Math.round(r.width * dpr)); this.cv.height = Math.max(1, Math.round(r.height * dpr));
    this.render();
  }

  async setImage(rgba, w, h) {
    this.w = w; this.h = h;
    this.bitmap = await createImageBitmap(new ImageData(rgba, w, h));
    this.fit();
  }

  fit() {
    const r = this.cv.getBoundingClientRect();
    if (!this.w || !r.width) return;
    this.scale = Math.min(r.width / this.w, r.height / this.h);
    this.ox = (r.width - this.w * this.scale) / 2; this.oy = (r.height - this.h * this.scale) / 2;
    this.render();
  }

  /** Centre the view on (row, col) showing about `span` image pixels across. */
  focus(row, col, span) {
    const r = this.cv.getBoundingClientRect();
    if (span) this.scale = Math.min(r.width, r.height) / span;
    this.ox = r.width / 2 - (col + 0.5) * this.scale; this.oy = r.height / 2 - (row + 0.5) * this.scale;
    this.render();
  }

  /** The image rows and columns in view: [r0, c0, r1, c1], clipped. */
  visible() {
    const r = this.cv.getBoundingClientRect();
    const c0 = Math.max(0, Math.floor(-this.ox / this.scale)), r0 = Math.max(0, Math.floor(-this.oy / this.scale));
    const c1 = Math.min(this.w, Math.ceil((r.width - this.ox) / this.scale)), r1 = Math.min(this.h, Math.ceil((r.height - this.oy) / this.scale));
    return [r0, c0, r1, c1];
  }

  toImage(e) {
    const r = this.cv.getBoundingClientRect();
    return { col: (e.clientX - r.left - this.ox) / this.scale - 0.5, row: (e.clientY - r.top - this.oy) / this.scale - 0.5 };
  }

  /** Screen position (CSS px) of an image point. */
  sx(col) { return (col + 0.5) * this.scale + this.ox; }
  sy(row) { return (row + 0.5) * this.scale + this.oy; }

  setTool(t) {
    this.tool = t; this.poly = t === "polygon" ? [] : this.poly;
    this.cv.style.cursor = t === "pan" ? "grab" : "crosshair";
    this.render();
  }

  wheel(e) {
    e.preventDefault();
    const r = this.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const f = Math.exp(-e.deltaY * 0.0015);
    this.ox = x - (x - this.ox) * f; this.oy = y - (y - this.oy) * f; this.scale *= f;
    this.render();
  }

  down(e) {
    this.cv.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const p = this.toImage(e);
    if (this.pointers.size === 2) { this.drag = { pinch: this.pinchState() }; return; }
    if (this.tool === "circle") this.drag = { circle: true, start: p, end: p };
    else if (this.tool === "polygon") { this.poly.push(p); this.render(); }
    else this.drag = { x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy, moved: false, start: p };
  }

  pinchState() {
    const [a, b] = [...this.pointers.values()];
    return { d: Math.hypot(a.x - b.x, a.y - b.y), cx: (a.x + b.x) / 2, cy: (a.y + b.y) / 2, scale: this.scale, ox: this.ox, oy: this.oy };
  }

  move(e) {
    const p = this.toImage(e);
    this.cb.onCursor?.(p);
    if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (!this.drag) { if (this.tool === "polygon" && this.poly.length) { this.hover = p; this.render(); } return; }
    if (this.drag.pinch && this.pointers.size === 2) {
      const s = this.drag.pinch, now = this.pinchState(), r = this.cv.getBoundingClientRect();
      const f = now.d / s.d, cx = s.cx - r.left, cy = s.cy - r.top;
      this.scale = s.scale * f; this.ox = cx - (cx - s.ox) * f + (now.cx - s.cx); this.oy = cy - (cy - s.oy) * f + (now.cy - s.cy);
    } else if (this.drag.circle) this.drag.end = p;
    else if (this.drag.x !== undefined) {
      this.ox = this.drag.ox + e.clientX - this.drag.x; this.oy = this.drag.oy + e.clientY - this.drag.y;
      if (Math.hypot(e.clientX - this.drag.x, e.clientY - this.drag.y) > 4) this.drag.moved = true;
    }
    this.render();
  }

  up(e) {
    this.pointers.delete(e.pointerId);
    const d = this.drag;
    if (this.pointers.size) return;
    this.drag = null;
    if (!d) return;
    if (d.circle) {
      const r = Math.hypot(d.end.row - d.start.row, d.end.col - d.start.col);
      if (r * this.scale > 3) this.cb.onCircle?.(d.start.row, d.start.col, r);
    } else if (d.x !== undefined && !d.moved) this.cb.onPick?.(d.start);
    this.render();
  }

  dbl(e) {
    if (this.tool !== "polygon") return;
    e.preventDefault();
    // the double-click's two clicks each added a corner: drop the duplicate
    const pts = this.poly.slice(0, -1);
    this.poly = []; this.hover = null;
    if (pts.length >= 3) this.cb.onPolygon?.(pts);
    this.render();
  }

  render() {
    const dpr = window.devicePixelRatio || 1, ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, this.cv.width, this.cv.height);
    if (!this.bitmap) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = this.scale < 2;
    ctx.drawImage(this.bitmap, this.ox, this.oy, this.w * this.scale, this.h * this.scale);
    this.cb.draw?.(ctx, this);
    if (this.drag?.circle) {
      const { start: s, end: t } = this.drag, r = Math.hypot(t.row - s.row, t.col - s.col) * this.scale;
      ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(this.sx(s.col), this.sy(s.row), r, 0, 2 * Math.PI); ctx.stroke();
    }
    if (this.poly.length) {
      ctx.strokeStyle = "#5fd4ff"; ctx.lineWidth = 2; ctx.beginPath();
      [...this.poly, ...(this.hover ? [this.hover] : [])].forEach((p, i) => (i ? ctx.lineTo(this.sx(p.col), this.sy(p.row)) : ctx.moveTo(this.sx(p.col), this.sy(p.row))));
      ctx.stroke();
    }
  }
}
