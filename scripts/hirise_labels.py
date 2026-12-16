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
from marscrater.topography import morphometry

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


def dedupe(row: np.ndarray, col: np.ndarray, diam: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Indices that keep one candidate per crater: a candidate is dropped when a higher-key one
    lies within half its radius and differs in size by under a factor 2 (the first stage keeps
    every scale at a place)."""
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
    keep = big[dedupe(s["row"][big], s["col"][big], s["diameter_m"][big], s["score"][big])]
    rng = np.random.default_rng(args.seed)
    p_file = CACHE / f"{args.folder.name}_order.npy"
    if args.ranked:
        if not p_file.exists():
            sys.exit(f"{p_file} missing: run `hirise_labels.py rank` first")
        prob = np.load(p_file)
        keep = big[dedupe(s["row"][big], s["col"][big], s["diameter_m"][big], prob[big])]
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
        keep = big[dedupe(s["row"][big], s["col"][big], s["diameter_m"][big], s["score"][big])]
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
    Image.fromarray(sheet).save(args.out / f"{args.folder.name}.jpg", quality=80)
    meta = {
        "scene": args.folder.name,
        "pixel_m": float(px),
        "sun": {"incidence_deg": sun.incidence_deg, "azimuth_deg": sun.azimuth_deg},
        "chip_px": CHIP,
        "crop_over_diameter": 3.2,
        "columns": SPRITE_COLS,
        "items": items,
        "order": "most likely craters first" if args.ranked else "random",
    }
    olbl = next(args.folder.glob("*_RED_[CD]_01_ORTHO.LBL")).read_text(errors="replace")
    lat = [float(label_value(olbl, f"{k}_LATITUDE")) for k in ("MINIMUM", "MAXIMUM")]
    lon = [float(label_value(olbl, f"{k}_LONGITUDE")) for k in ("WESTERNMOST", "EASTERNMOST")]
    meta["lat_deg"], meta["lon_deg"] = round(sum(lat) / 2, 2), round(sum(lon) / 2, 2)
    meta["dtm"], meta["terrain"] = SCENES.get(args.folder.name, ("", "HiRISE scene"))
    (args.out / f"{args.folder.name}.json").write_text(json.dumps(meta))
    index = []
    for f in sorted(args.out.glob("*_*_*.json")):
        m = json.loads(f.read_text())
        index.append({k: m[k] for k in ("scene", "terrain", "lat_deg", "lon_deg", "dtm")})
        index[-1]["n"] = len(m["items"])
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


def _percentile(v: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(v)) / max(1, len(v) - 1)


def cmd_rank(args: argparse.Namespace) -> None:
    """Crater probability of every candidate from a model that never saw its scene; the order of
    the next label set. Labels: people's where given, the DTM test's elsewhere."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    scenes = load_scenes()
    human = human_labels(args.labels) if args.labels else {}
    training_labels(scenes, human)
    report: dict = {
        "scheme": "each scene scored by a model trained on the other scenes only",
        "labels": "people's labels where given (weight 5), the DTM test's elsewhere",
        "scenes": {},
    }
    for held in scenes:
        train = [s for n, s in scenes.items() if n != held]
        x = np.concatenate([s["features"][s["y"] >= 0] for s in train])
        y = np.concatenate([s["y"][s["y"] >= 0] for s in train])
        # A person's label counts five DTM labels: the DTM test is wrong on most brain coral.
        w = np.concatenate(
            [
                np.where(np.isin(np.flatnonzero(s["y"] >= 0), s["human_idx"]), 5.0, 1.0)
                for s in train
            ]
        )
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        clf.fit(x, y, sample_weight=w)
        p = clf.predict_proba(scenes[held]["features"])[:, 1]
        np.save(CACHE / f"{held}_p.npy", p)
        # Order of the label set: the mean percentile of the image model's p and the DTM depth,
        # zero where the DTM test says "not" (it passed all of the first 12 craters people found).
        depth = np.nan_to_num(scenes[held]["morph"][:, 0], nan=-1.0)
        order = (_percentile(p) + _percentile(depth)) / 2 * (scenes[held]["label"] != 0)
        np.save(CACHE / f"{held}_order.npy", order)
        msg = f"{held}: median p {np.median(p):.3f}, p >= 0.5: {int(np.sum(p >= 0.5))}"
        k = np.array([i for i in range(len(p)) if f"{held}:{i}" in human], dtype=int)
        if k.size:
            yy = np.array([human[f"{held}:{i}"] for i in k])
            ok = yy >= 0
            if ok.any() and 0 < yy[ok].sum() < ok.sum():
                pk, yk = p[k][ok], yy[ok]
                rank = np.argsort(np.argsort(-pk))
                msg += f"; people's craters rank {sorted(rank[yk == 1].tolist())} of {ok.sum()}"
                dtm = scenes[held]["label"][k][ok]
                report["scenes"][held] = {
                    "labelled_by_people": int(ok.sum()),
                    "craters_by_people": int(yk.sum()),
                    "auc": round(_auc(pk, yk), 3),
                    "crater_ranks": sorted(int(r) + 1 for r in rank[yk == 1]),
                    "dtm_test_precision": round(float(np.mean(yk[dtm == 1])), 3)
                    if (dtm == 1).any()
                    else None,
                    "dtm_test_recall": round(float(np.mean(dtm[yk == 1] == 1)), 3),
                    "precision_top_10": round(float(np.mean(yk[np.argsort(-pk)[:10]])), 3),
                    "auc_order_with_dtm_depth": round(_auc(order[k][ok], yk), 3),
                    "precision_top_10_order": round(
                        float(np.mean(yk[np.argsort(-order[k][ok])[:10]])), 3
                    ),
                }
        print(msg, flush=True)
    if report["scenes"]:
        out = Path("docs/validation/hirise_people_check.json")
        out.write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))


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
                len(dedupe(s["row"][yes], s["col"][yes], d[yes], s["score"][yes]))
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
    rk = sub.add_parser("rank")
    rk.add_argument("--labels", type=Path, nargs="*", help="label CSVs from the Label HiRISE tab")
    rk.set_defaults(func=cmd_rank)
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
    ch.add_argument("--random-share", type=float, default=0.2, help="random share when ranked")
    ch.add_argument("--labels", type=Path, nargs="*", help="label CSVs: these ids are left out")
    ch.set_defaults(func=cmd_chips)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
