"""Label HiRISE crater candidates from stereo topography and train a HiRISE second stage.

    python scripts/hirise_labels.py candidates data/hirise/<obs> [more folders] --workers 2
    python scripts/hirise_labels.py train
    python scripts/hirise_labels.py mosaic data/hirise/<obs> --out docs/validation/hirise

``candidates`` runs the first stage (template matching, every scale kept) on the orthoimage of
a scene and measures each candidate in the DTM of the same grid (``marscrater.topography``):

- label 1: a raised rim on most azimuths round a bowl, or a closed circular bowl of the
  candidate's size (a crater whose rim has diffused away);
- label 0: no bowl, or no rim and a hollow that is not circular (brain coral cells, troughs);
- label -1: neither; left out of training and scoring.

The same test at random places with the candidates' diameters gives the chance level: how often
brain coral alone passes for a crater. Everything goes to data/cache/hirise/<obs>.npz.

``train`` fits the second stage on the image features alone (the DTM only labels), leaving one
scene out at a time, and writes docs/validation/hirise_classifier.json. ``mosaic`` draws a
sample of labelled candidates for the check by eye recorded in data/reference/visual_check.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from marscrater.detect import detect_craters
from marscrater.features import candidate_features
from marscrater.topography import measure_crater, morphometry, profile_features

sys.path.insert(0, str(Path(__file__).parent))
from hirise_dtm_check import label_value, read_dtm, read_sun  # noqa: E402

CACHE = Path("data/cache/hirise")
MORPH = (
    "depth_ratio",
    "rim_height",
    "rim_fraction",
    "rim_radius_scatter",
    "bowl_fraction",
    "wall_radius",
    "wall_scatter",
)


def read_scene(folder: Path):
    """Orthoimage in I/F, DTM, validity mask, pixel size and sun of one scene folder."""
    import glymur

    dtm_path = next(folder.glob("DTEE*_*.IMG"), None)
    ortho_path = next(folder.glob("*_RED_[CD]_01_ORTHO.JP2"), None)
    rdr = next(folder.glob("*_RED.LBL"), None)
    if not (dtm_path and ortho_path and rdr):
        raise FileNotFoundError(f"{folder}: needs DTEE*.IMG, *_RED_[CD]_01_ORTHO.JP2, *_RED.LBL")
    dtm, px = read_dtm(dtm_path)
    dn = glymur.Jp2k(str(ortho_path))[:]
    olbl = ortho_path.with_suffix(".LBL").read_text(errors="replace")
    img = dn * float(label_value(olbl, "SCALING_FACTOR")) + float(label_value(olbl, "OFFSET"))
    img[dn == 0] = 0.0
    if img.shape != dtm.shape:
        raise ValueError(f"{folder}: ortho {img.shape} and DTM {dtm.shape} differ")
    valid = (dn > 0) & np.isfinite(dtm)
    return img, dtm, valid, px, read_sun(rdr)


def label_of(m) -> int:
    return 1 if m.is_crater() else 0 if m.is_not_crater() else -1


def scene_candidates(args: tuple[Path, float, float]) -> str:
    folder, d_min, d_max = args
    img, dtm, valid, px, sun = read_scene(folder)
    dets = detect_craters(
        img,
        px,
        sun,
        d_min_m=d_min,
        d_max_m=d_max,
        threshold=0.2,
        valid=valid,
        snr_min=3.0,
        nms_ratio=1.2,
    )
    feats, morph, labels = [], [], []
    for d in dets:
        m = morphometry(dtm, px, d.row, d.col, d.diameter_m)
        feats.append(candidate_features(img, px, sun, d))
        morph.append([getattr(m, k) for k in MORPH])
        labels.append(label_of(m) if m.valid else -2)
    rng = np.random.default_rng(0)
    chance = []
    diam = np.array([d.diameter_m for d in dets])
    for dm in diam:
        for _ in range(20):
            r, c = rng.uniform(0, dtm.shape[0]), rng.uniform(0, dtm.shape[1])
            if valid[int(r), int(c)]:
                m = morphometry(dtm, px, r, c, dm)
                if m.valid:
                    chance.append((dm, label_of(m)))
                    break
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE / f"{folder.name}.npz",
        row=np.array([d.row for d in dets]),
        col=np.array([d.col for d in dets]),
        diameter_m=diam,
        score=np.array([d.score for d in dets]),
        snr=np.array([d.snr for d in dets]),
        features=np.array(feats),
        morph=np.array(morph),
        label=np.array(labels),
        chance=np.array(chance).reshape(-1, 2),
        pixel_m=px,
        area_km2=valid.sum() * (px / 1e3) ** 2,
        sun=np.array([sun.incidence_deg, sun.azimuth_deg]),
    )
    lab = np.array(labels)
    return (
        f"{folder.name}: {len(dets)} candidates, crater {np.sum(lab == 1)}, not {np.sum(lab == 0)},"
        f" unsure {np.sum(lab == -1)}, off DTM {np.sum(lab == -2)}"
    )


def cmd_candidates(args: argparse.Namespace) -> None:
    if not 0 < args.d_min < args.d_max:
        sys.exit("need 0 < --d-min < --d-max")
    if args.workers < 1:
        sys.exit("--workers must be at least 1")
    jobs = [(f, args.d_min, args.d_max) for f in args.folders]
    for f in args.folders:
        if not f.is_dir():
            sys.exit(f"{f} is not a folder")
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(scene_candidates, jobs):
            print(line, flush=True)


def load_scenes() -> dict[str, dict]:
    scenes = {}
    for p in sorted(CACHE.glob("*.npz")):
        with np.load(p) as z:
            scenes[p.stem] = {k: z[k] for k in z.files}
    if len(scenes) < 2:
        sys.exit(f"need cached candidates of at least two scenes in {CACHE}")
    return scenes


def human_labels(paths: list[Path]) -> dict[str, int]:
    """id -> label from CSVs of the Label HiRISE tab; later files win; "can't tell" is -1."""
    import csv

    out: dict[str, int] = {}
    for p in paths:
        with p.open(newline="") as fh:
            for r in csv.DictReader(fh):
                lab = int(r["label"])
                if lab not in (1, 0, -1) or ":" not in r["id"]:
                    sys.exit(f"{p}: bad row {r}")
                out[r["id"]] = lab
    return out


GRADES = ("fresh", "moderate", "heavy")  # Morgan et al. (2025), Mangold (2003) Fig. 7


def human_grades(paths: list[Path]) -> dict[str, str]:
    """id -> degradation grade of candidates people marked crater and graded; later files win."""
    import csv

    out: dict[str, str] = {}
    for p in paths:
        with p.open(newline="") as fh:
            for r in csv.DictReader(fh):
                g = (r.get("grade") or "").strip()
                if not g:
                    continue
                if g not in GRADES:
                    sys.exit(f"{p}: unknown grade {g!r} (use {', '.join(GRADES)})")
                if int(r["label"]) == 1:
                    out[r["id"]] = g
    return out


def cmd_train(args: argparse.Namespace) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier

    scenes = load_scenes()
    human = human_labels(args.labels) if args.labels else {}
    for name, s in scenes.items():
        if human:
            lab = np.full(len(s["label"]), -1)
            for i in range(len(lab)):
                lab[i] = human.get(f"{name}:{i}", -1)
            s["y"] = lab
        else:
            s["y"] = s["label"]
        x = s["features"]
        s["x"] = np.hstack([x, s["morph"]]) if args.dtm_features else x
    scenes = {n: s for n, s in scenes.items() if np.sum(s["y"] >= 0) > 0}
    if len(scenes) < 2:
        sys.exit("need labelled candidates in at least two scenes")
    report: dict = {
        "scheme": "leave one scene out",
        "labels": "people (Label HiRISE tab)" if human else "DTM test (marscrater.topography)",
        "inputs": "image features + DTM morphometry" if args.dtm_features else "image features",
        "scenes": {},
    }
    all_p, all_y = [], []
    for held in scenes:
        train = [s for n, s in scenes.items() if n != held]
        x = np.concatenate([s["x"][s["y"] >= 0] for s in train])
        y = np.concatenate([s["y"][s["y"] >= 0] for s in train])
        if len(np.unique(y)) < 2:
            continue
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        clf.fit(x, y)
        s = scenes[held]
        k = s["y"] >= 0
        p = clf.predict_proba(s["x"][k])[:, 1]
        yy = s["y"][k]
        all_p.append(p)
        all_y.append(yy)
        ch = s["chance"]
        report["scenes"][held] = {
            "candidates": int(len(s["y"])),
            "labelled": int(k.sum()),
            "craters": int(np.sum(yy == 1)),
            "first_stage_precision": round(float(yy.mean()), 3),
            "chance_crater_fraction": round(float(np.mean(ch[:, 1] == 1)), 3) if len(ch) else None,
            "area_km2": round(float(s["area_km2"]), 2),
            **_scores(p, yy),
        }
    report["pooled"] = _scores(np.concatenate(all_p), np.concatenate(all_y))
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def _scores(p: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for t in (0.3, 0.5, 0.7):
        tp = float(np.sum((p >= t) & (y == 1)))
        n_pred, n_true = float(np.sum(p >= t)), float(np.sum(y == 1))
        prec = tp / n_pred if n_pred else float("nan")
        rec = tp / n_true if n_true else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        out[f"p>={t}"] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}
    out["sum_p_over_dtm_count"] = round(float(p.sum() / max(1, np.sum(y == 1))), 3)
    return out


def dedupe(
    row: np.ndarray, col: np.ndarray, diam: np.ndarray, key: np.ndarray, pixel_m: float
) -> np.ndarray:
    """Indices that keep one candidate per crater: a candidate is dropped when a higher-key one
    lies within half its radius and differs in size by under a factor 2 (the first stage keeps
    every scale at a place). Rows and columns in pixels of ``pixel_m``, diameters in metres."""
    if pixel_m <= 0:
        raise ValueError("pixel_m must be positive")
    diam = np.asarray(diam, dtype=float) / pixel_m
    order = np.argsort(-key)
    kept: list[int] = []
    for i in order:
        ok = True
        for j in kept:
            dist = np.hypot(row[i] - row[j], col[i] - col[j])
            ratio = max(diam[i], diam[j]) / min(diam[i], diam[j])
            if dist < 0.25 * min(diam[i], diam[j]) and ratio < 2.0:
                ok = False
                break
        if ok:
            kept.append(int(i))
    return np.array(sorted(kept), dtype=int)


def cmd_mosaic(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.n < 1:
        sys.exit("--n must be at least 1")
    img, dtm, _, px, sun = read_scene(args.folder)
    s = np.load(CACHE / f"{args.folder.name}.npz")
    rng = np.random.default_rng(args.seed)
    rows = []
    for lab in args.labels:
        idx = np.flatnonzero(s["label"] == lab)
        idx = idx[(s["diameter_m"][idx] >= args.d_min)]
        pick = rng.choice(idx, size=min(args.n, idx.size), replace=False)
        rows += [(lab, int(i)) for i in pick]
    ncol = args.cols
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol * 2, figsize=(ncol * 2 * 2.4, nrow * 2.6))
    names = {1: "crater", 0: "not", -1: "unsure"}
    for ax in axes.ravel():
        ax.axis("off")
    for k, (lab, i) in enumerate(rows):
        r, c, d = s["row"][i], s["col"][i], s["diameter_m"][i]
        h = int(1.6 * d / px)
        r0, c0 = max(0, int(r) - h), max(0, int(c) - h)
        chip = img[r0 : int(r) + h, c0 : int(c) + h]
        z = dtm[r0 : int(r) + h, c0 : int(c) + h]
        gy, gx = np.gradient(np.nan_to_num(z, nan=np.nanmedian(z)), px)
        a = np.deg2rad(sun.azimuth_deg)
        shade = -(gx * np.sin(a) - gy * np.cos(a))
        ax_i, ax_z = axes.ravel()[2 * k], axes.ravel()[2 * k + 1]
        lo, hi = np.percentile(chip[chip > 0], [1, 99]) if (chip > 0).any() else (0, 1)
        ax_i.imshow(chip, cmap="gray", vmin=lo, vmax=hi)
        ax_z.imshow(shade, cmap="gray", vmin=-0.3, vmax=0.3)
        for ax in (ax_i, ax_z):
            ax.add_patch(plt.Circle((c - c0, r - r0), d / 2 / px, fill=False, color="c", lw=0.6))
        ax_i.set_title(f"{k} {names[lab]} {d:.0f} m", fontsize=9)
        ax_z.set_title(f"rim {s['morph'][i][2]:.2f} d/D {s['morph'][i][0]:.2f}", fontsize=9)
    fig.suptitle(f"{args.folder.name}: image (left) and DTM shading (right), label from the DTM")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.folder.name}_labels_d{int(args.d_min)}_s{args.seed}.png"
    fig.savefig(out, dpi=110)
    with (out.with_suffix(".csv")).open("w") as fh:
        fh.write("panel,index,dtm_label,row,col,diameter_m\n")
        for k, (lab, i) in enumerate(rows):
            fh.write(
                f"{k},{i},{lab},{s['row'][i]:.1f},{s['col'][i]:.1f},{s['diameter_m'][i]:.1f}\n"
            )
    print(out)


# Scenes used, with the DTM product and the HiRISE team's description (DTM index, DTMCUMINDEX.TAB).
SCENES = {
    "PSP_001410_2210": (
        "DTEEC_002175_2210_001410_2210_A01",
        "Layered deposits in a crater, Utopia Planitia",
    ),
    "ESP_016287_2205": (
        "DTEED_077488_2205_016287_2205_A01",
        "Lineated valley floor north of Arabia",
    ),
    "ESP_033653_2225": (
        "DTEEC_033653_2225_033363_2225_A01",
        "Ice-rich lobate debris apron",
    ),
    "PSP_007795_2175": (
        "DTEEC_007795_2175_009588_2175_U01",
        "Lineated valley fill, Deuteronilus Mensae",
    ),
    "ESP_062519_2210": (
        "DTEEC_062519_2210_062730_2210_A01",
        "Lineated valley floor north of Arabia",
    ),
    "ESP_036118_2120": (
        "DTEEC_036118_2120_036751_2120_A01",
        "Concentric crater fill, NE Arabia Terra",
    ),
    "ESP_079099_2240": (
        "DTEEC_079099_2240_078954_2240_A01",
        "Concentric crater fill",
    ),
    "ESP_042725_2210": (
        "DTEED_042725_2210_042435_2210_A01",
        "Lineated valley floor north of Arabia",
    ),
}

CHIP = 96  # px per panel; a chip is the image and the DTM shading side by side
SPRITE_COLS = 10


def _resize(a: np.ndarray, n: int) -> np.ndarray:
    """Nearest-neighbour-free area resize of a square crop to n x n (bilinear sampling)."""
    from marscrater.render import _sample

    t = (np.arange(n) + 0.5) * a.shape[0] / n - 0.5
    rr, cc = np.meshgrid(t, (np.arange(n) + 0.5) * a.shape[1] / n - 0.5, indexing="ij")
    return _sample(a, rr, cc)


def _chip(img, dtm, px, sun, r, c, d) -> np.ndarray | None:
    """uint8 CHIP x 2*CHIP: image (percentile stretch) and DTM shading, crop of 3.2 D."""
    h = int(np.ceil(1.6 * d / px))
    r0, c0 = int(round(r)) - h, int(round(c)) - h
    if r0 < 0 or c0 < 0 or r0 + 2 * h + 1 > img.shape[0] or c0 + 2 * h + 1 > img.shape[1]:
        return None
    im = img[r0 : r0 + 2 * h + 1, c0 : c0 + 2 * h + 1].astype(float)
    z = dtm[r0 : r0 + 2 * h + 1, c0 : c0 + 2 * h + 1]
    if not np.isfinite(z).all() or (im <= 0).mean() > 0.05:
        return None
    gy, gx = np.gradient(z, px)
    a = np.deg2rad(sun.azimuth_deg)
    shade = -(gx * np.sin(a) - gy * np.cos(a))
    im, shade = _resize(im, CHIP), _resize(shade, CHIP)
    lo, hi = np.percentile(im, [1, 99])
    left = np.clip((im - lo) / max(hi - lo, 1e-9), 0, 1)
    right = np.clip(0.5 + shade / 0.6, 0, 1)
    return (np.hstack([left, right]) * 255).astype(np.uint8)


def cmd_chips(args: argparse.Namespace) -> None:
    """Label set for the browser: chips of deduplicated candidates, shuffled, DTM label hidden."""
    from PIL import Image

    if args.n < 1 or args.d_min <= 0:
        sys.exit("need --n >= 1 and --d-min > 0")
    if not 0 <= args.random_share < 1:
        sys.exit("--random-share must be in [0, 1)")
    img, dtm, _, px, sun = read_scene(args.folder)
    s = np.load(CACHE / f"{args.folder.name}.npz")
    big = np.flatnonzero((s["diameter_m"] >= args.d_min) & (s["label"] >= -1))
    keep = big[
        dedupe(
            s["row"][big], s["col"][big], s["diameter_m"][big], s["score"][big], float(s["pixel_m"])
        )
    ]
    rng = np.random.default_rng(args.seed)
    p_file = CACHE / f"{args.folder.name}_order.npy"
    if args.complete:
        if not p_file.exists():
            sys.exit(f"{p_file} missing: run `hirise_labels.py rank` first")
        prob = np.load(p_file)
        keep = big[
            dedupe(
                s["row"][big], s["col"][big], s["diameter_m"][big], prob[big], float(s["pixel_m"])
            )
        ]
        done = human_labels(args.labels) if args.labels else {}
        # Every candidate of the scene at this size (one per crater), so that the labels give a
        # count; those already labelled count from the label files and are not shown again.
        pick = np.array([i for i in keep if f"{args.folder.name}:{i}" not in done], dtype=int)
        pick = pick[np.argsort(-prob[pick])]
    elif args.ranked:
        if not p_file.exists():
            sys.exit(f"{p_file} missing: run `hirise_labels.py rank` first")
        prob = np.load(p_file)
        keep = big[
            dedupe(
                s["row"][big], s["col"][big], s["diameter_m"][big], prob[big], float(s["pixel_m"])
            )
        ]
        done = human_labels(args.labels) if args.labels else {}
        keep = np.array([i for i in keep if f"{args.folder.name}:{i}" not in done], dtype=int)
        # Most likely craters first, plus a random share of the rest so the precision of the
        # low-probability tail can be measured too; all shown in order of probability.
        order = keep[np.argsort(-prob[keep])]
        n_top = int(round(args.n * (1 - args.random_share)))
        top, tail = order[:n_top], order[n_top:]
        extra = rng.choice(tail, size=min(args.n - n_top, tail.size), replace=False)
        pick = np.concatenate([top, extra])
        pick = pick[np.argsort(-prob[pick])]
    else:
        prob = None
        keep = big[
            dedupe(
                s["row"][big],
                s["col"][big],
                s["diameter_m"][big],
                s["score"][big],
                float(s["pixel_m"]),
            )
        ]
        # Every DTM crater (rare) and an equal share of the rest, so the set is not all coral.
        crater = keep[s["label"][keep] == 1]
        rest = keep[s["label"][keep] != 1]
        n_rest = max(0, args.n - min(crater.size, args.n // 2))
        pick = np.concatenate(
            [
                rng.permutation(crater)[: args.n // 2],
                rng.choice(rest, size=min(n_rest, rest.size), replace=False),
            ]
        )
        pick = rng.permutation(pick)
    chips, items = [], []
    for i in pick:
        ch = _chip(img, dtm, px, sun, s["row"][i], s["col"][i], s["diameter_m"][i])
        if ch is None:
            continue
        chips.append(ch)
        items.append(
            {
                "id": f"{args.folder.name}:{int(i)}",
                "row": round(float(s["row"][i]), 1),
                "col": round(float(s["col"][i]), 1),
                "diameter_m": round(float(s["diameter_m"][i]), 1),
                "score": round(float(s["score"][i]), 3),
            }
        )
    if not chips:
        sys.exit("no chips: no candidates inside the DTM at that size")
    nrow = int(np.ceil(len(chips) / SPRITE_COLS))
    sheet = np.zeros((nrow * CHIP, SPRITE_COLS * 2 * CHIP), np.uint8)
    for k, ch in enumerate(chips):
        r, c = divmod(k, SPRITE_COLS)
        sheet[r * CHIP : (r + 1) * CHIP, c * 2 * CHIP : (c + 1) * 2 * CHIP] = ch
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.folder.name}_all{int(args.d_min)}" if args.complete else args.folder.name
    Image.fromarray(sheet).save(args.out / f"{stem}.jpg", quality=80 if not args.complete else 72)
    meta = {
        "scene": args.folder.name,
        "pixel_m": float(px),
        "sun": {"incidence_deg": sun.incidence_deg, "azimuth_deg": sun.azimuth_deg},
        "chip_px": CHIP,
        "crop_over_diameter": 3.2,
        "columns": SPRITE_COLS,
        "items": items,
        "order": "most likely craters first" if args.ranked or args.complete else "random",
        "set": f"every candidate ≥ {args.d_min:.0f} m, for a count" if args.complete else "sample",
        "file": stem,
        "already_labelled": int(len(keep) - len(pick)) if args.complete else 0,
    }
    olbl = next(args.folder.glob("*_RED_[CD]_01_ORTHO.LBL")).read_text(errors="replace")
    lat = [float(label_value(olbl, f"{k}_LATITUDE")) for k in ("MINIMUM", "MAXIMUM")]
    lon = [float(label_value(olbl, f"{k}_LONGITUDE")) for k in ("WESTERNMOST", "EASTERNMOST")]
    meta["lat_deg"], meta["lon_deg"] = round(sum(lat) / 2, 2), round(sum(lon) / 2, 2)
    meta["dtm"], meta["terrain"] = SCENES.get(args.folder.name, ("", "HiRISE scene"))
    (args.out / f"{stem}.json").write_text(json.dumps(meta))
    index = []
    for f in sorted(args.out.glob("*_*_*.json")):
        m = json.loads(f.read_text())
        index.append({k: m[k] for k in ("scene", "terrain", "lat_deg", "lon_deg", "dtm")})
        index[-1]["n"] = len(m["items"])
        index[-1]["file"] = m.get("file", m["scene"])
        index[-1]["set"] = m.get("set", "sample")
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{args.folder.name}: {len(items)} chips")


def training_labels(scenes: dict[str, dict], human: dict[str, int]) -> None:
    """y per scene: a person's label where there is one, else the DTM's (-1 and -2: unused)."""
    for name, s in scenes.items():
        y = s["label"].copy()
        mine = []
        for i in range(len(y)):
            lab = human.get(f"{name}:{i}")
            if lab is not None:
                y[i] = lab
                mine.append(i)
        s["y"] = y
        s["human_idx"] = np.array(mine, dtype=int)


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    """ROC area: the chance that a crater outranks a non-crater (ties count half)."""
    pos, neg = p[y == 1], p[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (pos.size * neg.size))


def inputs(s: dict, dtm: bool) -> np.ndarray:
    """Classifier inputs of a scene's candidates: image features, plus (with ``dtm``) the
    DTM's morphometry, scale-free profile and measured depth / D. Every DTM input is a ratio to
    the candidate's diameter, so one model serves craters of every size and DTM post spacing."""
    if not dtm:
        return s["features"]
    depth = s["dtm_measure"][:, 1:2] / s["diameter_m"][:, None]
    return np.hstack([s["features"], s["morph"], s["dtm_profile"], depth])


def _fit(xs: list, ys: list):
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    return clf.fit(np.concatenate(xs), np.concatenate(ys))


def cmd_rank(args: argparse.Namespace) -> None:
    """Two models trained on people's labels only, with and without the DTM; each scene scored by
    models that never saw it. The image + DTM probability orders the next label set."""
    scenes = load_scenes()
    human = human_labels(args.labels) if args.labels else {}
    training_labels(scenes, human)
    for s in scenes.values():
        k = s["human_idx"]
        s["k"] = k[s["y"][k] >= 0]
    labelled = [n for n, s in scenes.items() if s["k"].size]
    if len(labelled) < 2:
        sys.exit("need people's labels in at least two scenes")
    report: dict = {
        "scheme": "each scene scored by models trained on the other scenes' labels by people",
        "scenes": {},
        "pooled": {},
    }
    pooled: dict = {"image": ([], []), "image+dtm": ([], [])}
    scores: list[tuple[str, int, int, float, float]] = []  # held-out scores, for the figure
    for held, s in scenes.items():
        others = [scenes[n] for n in labelled if n != held]
        out = {}
        for name, dtm in (("image", False), ("image+dtm", True)):
            clf = _fit([inputs(o, dtm)[o["k"]] for o in others], [o["y"][o["k"]] for o in others])
            out[name] = clf.predict_proba(inputs(s, dtm))[:, 1]
        np.save(CACHE / f"{held}_p.npy", out["image"])
        np.save(CACHE / f"{held}_order.npy", out["image+dtm"])
        msg = f"{held}: image+DTM p >= 0.5: {int(np.sum(out['image+dtm'] >= 0.5))}"
        k = s["k"]
        yk = s["y"][k]
        if k.size and 0 < yk.sum() < k.size:
            dtm_lab = s["label"][k]
            row = {
                "labelled_by_people": int(k.size),
                "craters_by_people": int(yk.sum()),
                "dtm_test_precision": round(float(np.mean(yk[dtm_lab == 1])), 3)
                if (dtm_lab == 1).any()
                else None,
                "dtm_test_recall": round(float(np.mean(dtm_lab[yk == 1] == 1)), 3),
            }
            meas = s["dtm_measure"][k[yk == 1]]
            ok = np.isfinite(meas[:, 0])
            if ok.any():
                d0 = s["diameter_m"][k[yk == 1]][ok]
                row["measured_craters"] = {
                    "n": int(ok.sum()),
                    "median_rim_diameter_over_candidate": round(
                        float(np.median(meas[ok, 0] / d0)), 3
                    ),
                    "median_depth_over_rim_diameter": round(
                        float(np.median(meas[ok, 1] / meas[ok, 0])), 3
                    ),
                    "depth_over_rim_diameter_range": [
                        round(float(v), 3)
                        for v in np.percentile(meas[ok, 1] / meas[ok, 0], [10, 90])
                    ],
                }
            scores += [
                (held, int(i), int(yy), float(out["image"][i]), float(out["image+dtm"][i]))
                for i, yy in zip(k, yk, strict=True)
            ]
            for name, p in out.items():
                pk = p[k]
                pooled[name][0].append(pk)
                pooled[name][1].append(yk)
                row[name] = {
                    "auc": round(_auc(pk, yk), 3),
                    "precision_top_10": round(float(np.mean(yk[np.argsort(-pk)[:10]])), 3),
                }
            report["scenes"][held] = row
            msg += f"; ROC area image {row['image']['auc']}, image+DTM {row['image+dtm']['auc']}"
        print(msg, flush=True)
    with Path("docs/validation/hirise_people_scores.csv").open("w") as fh:
        fh.write("scene,idx,label,image,image_dtm\n")
        fh.writelines(f"{a},{b},{c},{d:.5f},{e:.5f}\n" for a, b, c, d, e in scores)
    for name, (ps, ys) in pooled.items():
        p, y = np.concatenate(ps), np.concatenate(ys)
        o = np.argsort(-p)
        report["pooled"][name] = {
            "labelled": int(y.size),
            "craters": int(y.sum()),
            "auc": round(_auc(p, y), 3),
            "precision_top_50": round(float(np.mean(y[o[:50]])), 3),
            **{f"p>={t}": _pr(p, y, t) for t in (0.3, 0.5)},
        }
    out = Path("docs/validation/hirise_people_check.json")
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["pooled"], indent=1))


def _pr(p: np.ndarray, y: np.ndarray, t: float) -> dict:
    tp, n_pred, n_true = float(np.sum((p >= t) & (y == 1))), float(np.sum(p >= t)), float(y.sum())
    return {
        "precision": round(tp / n_pred, 3) if n_pred else None,
        "recall": round(tp / n_true, 3) if n_true else None,
    }


def scene_dtm_features(folder: Path) -> str:
    """Add the scale-free DTM profile (marscrater.topography.profile_features) and the measured
    rim diameter, depth and rim height of every candidate to the scene's cache."""
    dtm_path = next(folder.glob("DTEE*_*.IMG"))
    dtm, px = read_dtm(dtm_path)
    path = CACHE / f"{folder.name}.npz"
    with np.load(path) as z:
        s = {k: z[k] for k in z.files}
    prof, meas = [], []
    for r, c, d in zip(s["row"], s["col"], s["diameter_m"], strict=True):
        prof.append(profile_features(dtm, px, r, c, d))
        m = measure_crater(dtm, px, r, c, d)
        meas.append([m.diameter_m, m.depth_m, m.rim_height_m] if m.valid else [np.nan] * 3)
    s["dtm_profile"] = np.array(prof)
    s["dtm_measure"] = np.array(meas)
    np.savez(path, **s)
    return f"{folder.name}: DTM features of {len(prof)} candidates"


def cmd_dtmfeatures(args: argparse.Namespace) -> None:
    if args.workers < 1:
        sys.exit("--workers must be at least 1")
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(scene_dtm_features, args.folders):
            print(line, flush=True)


def _erode(a: np.ndarray, steps: int) -> np.ndarray:
    """Binary erosion by ``steps`` cells (3 x 3), cells off the grid counting as false."""
    a = a.copy()
    for _ in range(steps):
        p = np.pad(a, 1, constant_values=False)
        a = np.logical_and.reduce(
            [
                p[1 + dy : p.shape[0] - 1 + dy, 1 + dx : p.shape[1] - 1 + dx]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
        )
    return a


def region_grids(folder: Path, d_min: float, mask_dir: Path, scenes_json: Path, block: int = 16):
    """Blocks of ``block`` DTM posts that count, inside and outside brain coral.

    A block counts when every post in it has data and it lies more than 1.6 d_min from missing
    data (a candidate there can be shown and labelled). The brain coral mask (a coarse grid
    stretched over the scene's 25 cm RED_A ortho; map coordinates from scenes.json) is read at
    each block's centre; inside and outside are taken more than one mask cell from the mask's
    edge, as in the rock survey.
    """
    from PIL import Image

    meta = json.loads(scenes_json.read_text())[folder.name]
    mask = np.array(Image.open(mask_dir / meta["mask_file"])) > 0
    olbl = next(folder.glob("*_RED_[CD]_01_ORTHO.LBL")).read_text(errors="replace")
    scale = float(label_value(olbl, "MAP_SCALE"))
    loff = float(label_value(olbl, "LINE_PROJECTION_OFFSET"))
    soff = float(label_value(olbl, "SAMPLE_PROJECTION_OFFSET"))
    dtm, px = read_dtm(next(folder.glob("DTEE*_*.IMG")))
    ny, nx = dtm.shape[0] // block, dtm.shape[1] // block
    ok = np.isfinite(dtm[: ny * block, : nx * block]).reshape(ny, block, nx, block).all(axis=(1, 3))
    ok = _erode(ok, int(np.ceil(1.6 * d_min / px / block)))
    rows = (np.arange(ny) + 0.5) * block
    cols = (np.arange(nx) + 0.5) * block
    x = (cols - soff) * scale
    y = (loff - rows) * scale
    sa, x0, y0 = meta["image_transform"][0], meta["image_transform"][2], meta["image_transform"][5]
    h, w = meta["image_shape"]
    mi = np.floor((y0 - y) / sa * mask.shape[0] / h).astype(int)
    mj = np.floor((x - x0) / sa * mask.shape[1] / w).astype(int)
    inside_m, outside_m = _erode(mask, 1), _erode(~mask, 1)
    on = (
        (mi[:, None] >= 0)
        & (mi[:, None] < mask.shape[0])
        & (mj[None, :] >= 0)
        & (mj[None, :] < mask.shape[1])
    )
    mi_c = np.clip(mi, 0, mask.shape[0] - 1)
    mj_c = np.clip(mj, 0, mask.shape[1] - 1)
    inside = ok & on & inside_m[mi_c[:, None], mj_c[None, :]]
    outside = ok & on & outside_m[mi_c[:, None], mj_c[None, :]]
    return inside, outside, block, px


def _in_region(idx: np.ndarray, s: dict, region: np.ndarray, block: int) -> np.ndarray:
    """The candidates of ``idx`` whose centre lies in a counted block of ``region``."""
    if not idx.size:
        return idx
    i, j = (s["row"][idx] // block).astype(int), (s["col"][idx] // block).astype(int)
    ok = (i < region.shape[0]) & (j < region.shape[1])
    return idx[ok][region[i[ok], j[ok]]]


def cmd_count(args: argparse.Namespace) -> None:
    """Crater counts by people inside and outside brain coral, and Poisson ages."""
    import csv

    from marscrater.chronology import poisson_age

    if not 0 < args.d_min < args.d_max:
        sys.exit("need 0 < --d-min < --d-max")
    human = human_labels(args.labels) if args.labels else {}
    if not human:
        sys.exit("--labels: no labels by people given")
    rows = []
    for folder in args.folders:
        inside, outside, block, px = region_grids(
            folder, args.d_min, args.mask_dir, args.scenes_json
        )
        s = np.load(CACHE / f"{folder.name}.npz")
        prob = np.load(CACHE / f"{folder.name}_order.npy")
        big = np.flatnonzero(
            (s["diameter_m"] >= args.d_min) & (s["diameter_m"] < args.d_max) & (s["label"] >= -1)
        )
        keep = big[
            dedupe(
                s["row"][big], s["col"][big], s["diameter_m"][big], prob[big], float(s["pixel_m"])
            )
        ]
        bi = (s["row"][keep] // block).astype(int)
        bj = (s["col"][keep] // block).astype(int)
        inb = (bi < inside.shape[0]) & (bj < inside.shape[1])
        bi, bj, keep = bi[inb], bj[inb], keep[inb]
        # People's craters: labelled 1 anywhere among this scene's candidates in the size range
        # (a crater labelled at another scale of the same place counts once, by dedupe).
        yes = np.array([i for i in big if human.get(f"{folder.name}:{i}") == 1], dtype=int)
        yes = (
            yes[
                dedupe(
                    s["row"][yes],
                    s["col"][yes],
                    s["diameter_m"][yes],
                    prob[yes],
                    float(s["pixel_m"]),
                )
            ]
            if yes.size
            else yes
        )
        unsure = np.array([i for i in big if human.get(f"{folder.name}:{i}") == -1], dtype=int)
        lat = json.loads((Path("web/labelsets/hirise") / f"{folder.name}.json").read_text())
        out = {
            "tile": folder.name,
            "lat": lat.get("lat_deg"),
            "lon": lat.get("lon_deg"),
            "d_min_m": args.d_min,
        }
        flags = []
        for name, region in (("inside", inside), ("outside", outside)):
            area = float(region.sum()) * (block * px / 1e3) ** 2
            n = int(_in_region(yes, s, region, block).size)
            n_unsure = int(_in_region(unsure, s, region, block).size)
            cand = _in_region(keep, s, region, block)
            labelled = np.mean([f"{folder.name}:{i}" in human for i in cand]) if cand.size else 0.0
            out[f"area_{name}_km2"] = round(area, 2)
            out[f"n_{name}"] = n
            out[f"n_unsure_{name}"] = n_unsure
            out[f"candidates_labelled_{name}"] = round(float(labelled), 3)
            if area > 0:
                age = poisson_age(n, args.d_min, args.d_max, area)
                out[f"age_{name}_ma"] = round(age.median_ma, 3)
                out[f"age_{name}_lo_ma"] = round(age.lower_ma, 3)
                out[f"age_{name}_hi_ma"] = round(age.upper_ma, 3)
            if labelled < 0.98:
                flags.append(f"{name}: only {labelled:.0%} of candidates labelled")
        flags.append(
            "first-stage recall on HiRISE not measured: craters the detector missed are not counted"
        )
        out["trust"] = (
            "not trustworthy"
            if any("only" in f for f in flags)
            else "hand count of detected candidates"
        )
        out["notes"] = "; ".join(flags)
        rows.append(out)
        print(json.dumps(out), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


def cmd_summary(args: argparse.Namespace) -> None:
    """Per scene: DTM labels against chance; the eye check of data/reference/visual_check.csv."""
    import csv

    scenes = load_scenes()
    out: dict = {"scenes": {}, "eye_check": {}}
    for name, s in scenes.items():
        d, lab, ch = s["diameter_m"], s["label"], s["chance"]
        row = {
            "terrain": SCENES.get(name, ("", ""))[1],
            "area_km2": round(float(s["area_km2"]), 1),
            "candidates": int(len(d)),
            "by_diameter": {},
        }
        for lo, hi in ((40, 100), (100, 200), (200, 1000)):
            k = (d >= lo) & (d < hi) & (lab >= 0)
            kc = (ch[:, 0] >= lo) & (ch[:, 0] < hi) if len(ch) else np.zeros(0, bool)
            yes = np.flatnonzero((d >= lo) & (d < hi) & (lab == 1))
            n = (
                len(
                    dedupe(
                        s["row"][yes], s["col"][yes], d[yes], s["score"][yes], float(s["pixel_m"])
                    )
                )
                if yes.size
                else 0
            )
            row["by_diameter"][f"{lo}-{hi} m"] = {
                "dtm_crater_fraction": round(float(np.mean(lab[k] == 1)), 3) if k.any() else None,
                "chance_crater_fraction": (
                    round(float(np.mean(ch[kc, 1] == 1)), 3) if kc.any() else None
                ),
                "dtm_craters_per_km2": round(n / float(s["area_km2"]), 3),
            }
        out["scenes"][name] = row
    ref = Path("data/reference/visual_check.csv")
    if ref.exists():
        with ref.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        for name in sorted({r["scene"] for r in rows}):
            for lo, hi in ((40, 100), (100, 1000)):
                sel = [
                    r
                    for r in rows
                    if r["scene"] == name
                    and r["dtm_label"] == "1"
                    and lo <= float(r["diameter_m"]) < hi
                ]
                if not sel:
                    continue
                eye = [float(r["eye_label"]) for r in sel]
                out["eye_check"][f"{name} {lo}-{hi} m"] = {
                    "dtm_craters_checked": len(sel),
                    "craters_by_eye": sum(e == 1 for e in eye),
                    "cannot_tell": sum(e == 0.5 for e in eye),
                    "not_craters_by_eye": sum(e == 0 for e in eye),
                }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("folders", nargs="+", type=Path)
    c.add_argument("--d-min", type=float, default=40.0)
    c.add_argument("--d-max", type=float, default=1000.0)
    c.add_argument("--workers", type=int, default=1)
    c.set_defaults(func=cmd_candidates)
    t = sub.add_parser("train")
    t.add_argument("--labels", type=Path, nargs="*", help="label CSVs from the Label HiRISE tab")
    t.add_argument("--dtm-features", action="store_true", help="add the DTM morphometry as inputs")
    t.add_argument("--out", type=Path, default=Path("docs/validation/hirise_classifier.json"))
    t.set_defaults(func=cmd_train)
    m = sub.add_parser("mosaic")
    m.add_argument("folder", type=Path)
    m.add_argument("--out", type=Path, default=Path("docs/validation/hirise"))
    m.add_argument("--n", type=int, default=24, help="candidates per label")
    m.add_argument("--d-min", type=float, default=40.0)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--labels", type=int, nargs="+", default=[1, 0, -1], choices=[1, 0, -1])
    m.add_argument("--cols", type=int, default=8, help="candidates per row")
    m.set_defaults(func=cmd_mosaic)
    df = sub.add_parser("dtmfeatures")
    df.add_argument("folders", nargs="+", type=Path)
    df.add_argument("--workers", type=int, default=2)
    df.set_defaults(func=cmd_dtmfeatures)
    rk = sub.add_parser("rank")
    rk.add_argument("--labels", type=Path, nargs="*", help="label CSVs from the Label HiRISE tab")
    rk.set_defaults(func=cmd_rank)
    co = sub.add_parser("count")
    co.add_argument("folders", nargs="+", type=Path)
    co.add_argument("--labels", type=Path, nargs="+", required=True)
    co.add_argument("--mask-dir", type=Path, required=True, help="brain coral masks (PNG)")
    co.add_argument("--scenes-json", type=Path, required=True, help="map transform of each mask")
    co.add_argument("--d-min", type=float, default=150.0)
    co.add_argument("--d-max", type=float, default=10000.0)
    co.add_argument("--out", type=Path, default=Path("docs/validation/hirise_counts.csv"))
    co.set_defaults(func=cmd_count)
    su = sub.add_parser("summary")
    su.add_argument("--out", type=Path, default=Path("docs/validation/hirise_dtm_labels.json"))
    su.set_defaults(func=cmd_summary)
    ch = sub.add_parser("chips")
    ch.add_argument("folder", type=Path)
    ch.add_argument("--out", type=Path, default=Path("web/labelsets/hirise"))
    ch.add_argument("--n", type=int, default=150, help="chips per scene")
    ch.add_argument("--d-min", type=float, default=80.0)
    ch.add_argument("--seed", type=int, default=0)
    ch.add_argument("--ranked", action="store_true", help="order by `rank` probability")
    ch.add_argument("--complete", action="store_true", help="every candidate >= --d-min")
    ch.add_argument("--random-share", type=float, default=0.2, help="random share when ranked")
    ch.add_argument("--labels", type=Path, nargs="*", help="label CSVs: these ids are left out")
    ch.set_defaults(func=cmd_chips)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
