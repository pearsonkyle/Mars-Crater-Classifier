// Labels of the HiRISE label set: cycling, CSV out and in. No DOM, so Node tests can run it.

export const LABELS = { 1: "crater", 0: "not", [-1]: "can't tell" };
/** Degradation grades of Morgan et al. (2025), by the keys that set them. */
export const GRADE_KEYS = { 1: "fresh", 2: "moderate", 3: "heavy" };
const GRADES = new Set(Object.values(GRADE_KEYS));
const ID = /^(CTX-)?[A-Z]{3}_\d{6}_\d{4}:\d{1,7}$/;

/** Next label of a click: unlabelled → crater → not → can't tell → unlabelled. */
export function cycle(label) {
  if (label === undefined) return 1;
  if (label === 1) return 0;
  if (label === 0) return -1;
  return undefined;
}

const csvField = (s) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);

/** CSV of the labelled items: one row per label, with the candidate's place and size, and the
 * grade of a crater where one was given. */
export function toCsv(labels, items, who, now = new Date().toISOString(), grades = {}) {
  const byId = new Map(items.map((it) => [it.id, it]));
  const rows = ["id,scene,row,col,diameter_m,label,labeller,time,grade"];
  for (const [id, lab] of Object.entries(labels)) {
    const it = byId.get(id);
    if (!it || !(lab in LABELS)) continue;
    const g = lab === 1 && GRADES.has(grades[id]) ? grades[id] : "";
    rows.push([id, id.split(":")[0], it.row, it.col, it.diameter_m, lab, csvField(who || ""), now, g].join(","));
  }
  return rows.join("\n") + "\n";
}

/** Labels from a CSV written by toCsv. Rows with a malformed id or label are skipped and counted. */
export function fromCsv(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  const head = (lines.shift() || "").split(",");
  const iId = head.indexOf("id"), iLab = head.indexOf("label"), iGrade = head.indexOf("grade");
  if (iId < 0 || iLab < 0) throw new Error("not a label file: the first line needs the columns id and label");
  const labels = {}, grades = {};
  let skipped = 0;
  for (const l of lines) {
    const f = l.split(",");
    const id = f[iId], lab = Number(f[iLab]);
    if (!(ID.test(id) && (lab === 1 || lab === 0 || lab === -1))) { skipped++; continue; }
    labels[id] = lab;
    const g = iGrade >= 0 ? (f[f.length - (head.length - iGrade)] || "").trim() : "";
    if (lab === 1 && GRADES.has(g)) grades[id] = g;
  }
  return { labels, grades, skipped };
}
