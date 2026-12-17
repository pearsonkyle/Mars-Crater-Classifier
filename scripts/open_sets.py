"""Crater candidates from two open landmark sets, as extra training data.

- HiRISE landmarks v3.2 (Doran, Dunkel, Lu & Wagstaff 2020; Zenodo 10.5281/zenodo.4002935,
  CC BY 4.0): 227 px crops of map-projected HiRISE browse images, one class each; "crater" means
  a crater at least a fifth of the crop wide with half its rim visible.
- DoMars16k (Wilhelm, Geis, Püttschneider, Sievernich, Weber, Wohlfarth & Wöhler 2020, Remote
  Sensing 12:3981; Zenodo 10.5281/zenodo.4291940, CC BY 4.0): 200 px CTX tiles (about 6 m/px),
  fifteen landform classes.

Each original tile (no augmented copies) goes through the detector. In a crater tile the best
central detection at least a fifth of the tile wide is a crater; in a tile of another landform
(not crater field or mixed terrain, which can hold craters) every detection that large is not a
crater, as the class definitions exclude one. Smaller detections are left out: neither set says
what they are.

    python scripts/open_sets.py features --workers 4    # writes data/cache/open_sets/*.npz
    python scripts/open_sets.py evaluate                # docs/validation/open_sets_check.json

`evaluate` asks two questions of people's labels, each image or scene scored by models that never
saw its labels: do the open sets improve the CTX ranking (first look: CTX features; second look:
the HiRISE browse), and does a model trained at one pixel size rank candidates at another (CTX at
5-6 m/px against HiRISE at 1-2 m/px), with and without the one feature that carries the pixel
size (log2 of the radius in pixels).

Download (data/external/, ignored): the Zenodo records' hirise-map-proj-v3_2.zip and data.zip.
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path("data/external")
OUT = Path("data/cache/open_sets")
MIN_SHARE = 0.2  # the crater class: a crater at least a fifth of the crop wide
CENTRE_SHARE = 0.25  # how far from the crop centre the class's crater may lie
AUGMENTED = re.compile(r"-(fv|fh|r90|r180|r270|brt)\.jpg$")
# DoMars16k classes whose tiles hold no crater as large as a fifth of the tile.
DOMARS_NOT = ("aec", "ael", "cli", "rid", "fsf", "fsg", "fse", "fss", "rou", "smo", "tex", "sfe")
HIRISE_CLASSES = {0: "other", 1: "crater", 2: "dark dune", 3: "slope streak", 4: "bright dune"}
HIRISE_CLASSES |= {5: "impact ejecta", 6: "swiss cheese", 7: "spider"}


def is_original(name: str) -> bool:
    """HiRISE landmark crops come with flipped, rotated and brightened copies; keep the first."""
    return AUGMENTED.search(name) is None


def tile_candidates(dets: list, width: int, crater_tile: bool) -> list[tuple[int, int]]:
    """(index, label) of the detections a tile's class settles (see the module docstring)."""
    big = [i for i, d in enumerate(dets) if d.diameter_m >= MIN_SHARE * width]
    if not crater_tile:
        return [(i, 0) for i in big]
    c = (width - 1) / 2
    central = [i for i in big if np.hypot(dets[i].row - c, dets[i].col - c) <= CENTRE_SHARE * width]
    if not central:
        return []
    return [(max(central, key=lambda i: dets[i].score), 1)]


def tile_features(job: tuple[str, str, bool]) -> tuple[str, list]:
    """Detections and features of one tile (pixel size 1: every feature is in units of the
    crater's radius except log2 of the radius in pixels)."""
    from PIL import Image

    from marscrater.detect import detect_craters, estimate_sun_azimuth
    from marscrater.features import candidate_features
    from marscrater.render import Sun

    path, source, crater_tile = job
    img = np.asarray(Image.open(path).convert("L"), dtype=float)
    w = min(img.shape)
    try:
        az = estimate_sun_azimuth(img, 1.0, d_min_m=0.15 * w, d_max_m=0.9 * w)
        sun = Sun(55.0, az)
        dets = detect_craters(
            img,
            1.0,
            sun,
            d_min_m=0.15 * w,
            d_max_m=0.9 * w,
            threshold=0.2,
            snr_min=3.0,
            nms_ratio=1.2,
        )
    except ValueError:
        return path, []
    rows = []
    for i, lab in tile_candidates(dets, w, crater_tile):
        f = candidate_features(img, 1.0, sun, dets[i])
        rows.append((f, lab, dets[i].diameter_m / w, az))
    return path, rows


def jobs(limit_other: int, seed: int) -> list[tuple[str, str, bool]]:
    rng = np.random.default_rng(seed)
    out: list[tuple[str, str, bool]] = []
    hi = ROOT / "hirise_v32/hirise-map-proj-v3_2"
    lab = hi / "labels-map-proj_v3_2.txt"
    if lab.exists():
        by: dict[int, list[str]] = {}
        for line in lab.read_text().split("\n"):
            if not line.strip():
                continue
            name, k = line.split()[:2]
            if is_original(name):
                by.setdefault(int(k), []).append(str(hi / "map-proj-v3_2" / name))
        for k, names in sorted(by.items()):
            if k == 5:  # impact ejecta: a crater may well sit in the crop
                continue
            names = sorted(names)
            if k != 1 and len(names) > limit_other:
                names = list(rng.choice(names, limit_other, replace=False))
            out += [(n, "hirise", k == 1) for n in names]
    dm = ROOT / "domars16k/data"
    for split in ("train", "val", "test"):
        for cls in ("cra", *DOMARS_NOT):
            for p in sorted((dm / split / cls).glob("*.jpg")):
                out.append((str(p), "domars", cls == "cra"))
    return out


def cmd_features(args: argparse.Namespace) -> None:
    if args.workers < 1 or args.limit_other < 1:
        sys.exit("--workers and --limit-other must be at least 1")
    todo = jobs(args.limit_other, args.seed)
    if not todo:
        sys.exit(f"no tiles under {ROOT}: download the two Zenodo records first (see --help)")
    OUT.mkdir(parents=True, exist_ok=True)
    got: dict[str, list] = {"hirise": [], "domars": []}
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (path, rows) in enumerate(ex.map(tile_features, todo, chunksize=16)):
            src = todo[k][1]
            for f, lab, share, az in rows:
                got[src].append((path, f, lab, share, az))
            if k % 500 == 0:
                print(f"{k}/{len(todo)}", flush=True)
    for src, rows in got.items():
        if not rows:
            continue
        np.savez(
            OUT / f"{src}.npz",
            tile=np.array([r[0] for r in rows]),
            features=np.array([r[1] for r in rows]),
            label=np.array([r[2] for r in rows]),
            diameter_share=np.array([r[3] for r in rows]),
            sun_azimuth_deg=np.array([r[4] for r in rows]),
        )
        y = np.array([r[2] for r in rows])
        print(f"{src}: {len(rows)} candidates, {int(y.sum())} craters")


def _gbm(small: bool = False):
    from sklearn.ensemble import HistGradientBoostingClassifier

    if small:
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=0,
        )
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


SCALE_FEATURE = 6  # index of log2_radius_px in marscrater.features.feature_names()


def cmd_evaluate(args: argparse.Namespace) -> None:
    import csv
    import json

    import ctx_coral as cc
    from hirise_labels import _auc, human_labels

    from marscrater.features import feature_names

    if feature_names()[SCALE_FEATURE] != "log2_radius_px":
        sys.exit("feature order changed: update SCALE_FEATURE")
    sets = {
        k: np.load(OUT / f"{k}.npz") for k in ("domars", "hirise") if (OUT / f"{k}.npz").exists()
    }
    if len(sets) < 2:
        sys.exit("run `open_sets.py features` first")
    rng = np.random.default_rng(0)
    yd = sets["domars"]["label"]
    keep = np.r_[np.flatnonzero(yd == 1)]
    neg = np.flatnonzero(yd == 0)
    keep = np.r_[keep, rng.choice(neg, min(neg.size, 3 * keep.size), replace=False)]
    xd, yd = sets["domars"]["features"][keep], yd[keep]  # three non-craters per crater
    xh, yh = sets["hirise"]["features"], sets["hirise"]["label"]
    x0, y0 = [], []
    for f in sorted(Path("data/cache/ctx_candidates").glob("*.npz")):
        with np.load(f) as z:
            x0.append(z["features"])
            y0.append((z["match_clustered"] >= 0).astype(int))
    x0, y0 = np.concatenate(x0), np.concatenate(y0)
    human = human_labels(sorted(Path("data/reference/ctx_labels").glob("*.csv")))
    obs, y, f1, f2 = [], [], [], []
    for f in sorted(cc.CACHE.glob("*/candidates.npz")):
        o = f.parent.name
        idx = sorted(
            int(k.split(":")[1]) for k, v in human.items() if k.startswith(f"CTX-{o}:") and v >= 0
        )
        if not idx:
            continue
        z = dict(np.load(f))
        fb, _ = cc.second_look(o, z, np.array(idx))
        obs += [o] * len(idx)
        y += [human[f"CTX-{o}:{i}"] for i in idx]
        f1.append(z["features"][idx])
        f2.append(fb)
    obs, y, f1, f2 = np.array(obs), np.array(y), np.concatenate(f1), np.concatenate(f2)

    def ctx_run(w_dm: float, w_hi: float, cols: list[int]) -> dict:
        p1, p2, prior = (np.zeros(len(y)) for _ in range(3))
        for o in np.unique(obs):
            k = obs == o
            xs, ys, ws = [x0, f1[~k]], [y0, y[~k]], [np.ones(len(y0)), np.full((~k).sum(), 5.0)]
            if w_dm:
                xs, ys, ws = xs + [xd], ys + [yd], ws + [np.full(len(yd), w_dm)]
            m = _gbm().fit(
                np.concatenate(xs)[:, cols], np.concatenate(ys), sample_weight=np.concatenate(ws)
            )
            p1[k] = m.predict_proba(f1[k][:, cols])[:, 1]
            xs, ys, ws = [f2[~k]], [y[~k]], [np.ones((~k).sum())]
            if w_hi:
                xs, ys, ws = xs + [xh], ys + [yh], ws + [np.full(len(yh), w_hi)]
            yy, ww = np.concatenate(ys), np.concatenate(ws)
            m2 = _gbm(True).fit(np.concatenate(xs)[:, cols], yy, sample_weight=ww)
            p2[k] = m2.predict_proba(f2[k][:, cols])[:, 1]
            prior[k] = np.average(yy, weights=ww)
        both = 1 / (1 + np.exp(-(_logit(p1) + _logit(p2) - _logit(prior))))
        return {
            "first_look_auc": round(_auc(p1, y), 3),
            "second_look_auc": round(_auc(p2, y), 3),
            "both": cc.ranking_report(both, y),
        }

    allc = list(range(f1.shape[1]))
    free = [i for i in allc if i != SCALE_FEATURE]
    report: dict = {
        "ctx_labels": {
            "labelled": int(len(y)),
            "craters": int(y.sum()),
            "images": int(len(set(obs))),
        },
        "open_sets": {
            "domars16k": {
                "candidates": int(len(sets["domars"]["label"])),
                "craters": int(sets["domars"]["label"].sum()),
                "used": f"all craters, {int((yd == 0).sum())} non-craters drawn at random",
            },
            "hirise_landmarks_v3_2": {"candidates": int(len(yh)), "craters": int(yh.sum())},
        },
        "note": "second look: image features only (the ranking adds D, region, offset)",
        "ctx_ablation": {
            "people_and_catalogue_only": ctx_run(0, 0, allc),
            "with_domars_w1": ctx_run(1.0, 0, allc),
            "with_hirise_landmarks_w1": ctx_run(0, 1.0, allc),
            "with_both_w0.2": ctx_run(0.2, 0.2, allc),
            "without_pixel_size_feature": ctx_run(0, 0, free),
        },
    }
    # Resolution: people's HiRISE labels (1-2 m/px), scene held out.
    with Path("docs/validation/hirise_people_scores.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    scenes = {r["scene"]: np.load(f"data/cache/hirise/{r['scene']}.npz") for r in rows}
    xs = np.array([scenes[r["scene"]]["features"][int(r["idx"])] for r in rows])
    ys = np.array([int(r["label"]) for r in rows])
    sc = np.array([r["scene"] for r in rows])
    xc = f1
    res: dict = {
        "hirise_labels": {"labelled": int(len(ys)), "craters": int(ys.sum())},
        "pixel_m": {s: round(float(z["pixel_m"]), 2) for s, z in scenes.items()},
    }
    for tag, cols in (("all_features", allc), ("without_pixel_size_feature", free)):
        m = _gbm().fit(
            np.r_[x0, xc][:, cols],
            np.r_[y0, y],
            sample_weight=np.r_[np.ones(len(y0)), np.full(len(y), 5.0)],
        )
        q_ctx = m.predict_proba(xs[:, cols])[:, 1]
        q_joint, q_hi = np.zeros(len(ys)), np.zeros(len(ys))
        for s in np.unique(sc):
            k = sc == s
            w = np.r_[np.ones(len(y0)), np.full(len(y), 5.0), np.full((~k).sum(), 5.0)]
            mj = _gbm().fit(np.r_[x0, xc, xs[~k]][:, cols], np.r_[y0, y, ys[~k]], sample_weight=w)
            q_joint[k] = mj.predict_proba(xs[k][:, cols])[:, 1]
            q_hi[k] = _gbm().fit(xs[~k][:, cols], ys[~k]).predict_proba(xs[k][:, cols])[:, 1]
        res[tag] = {
            name: {
                "auc": round(_auc(q, ys), 3),
                "craters_in_top_50": round(float(ys[np.argsort(-q)[:50]].mean()), 3),
            }
            for name, q in (
                ("trained_on_ctx_only", q_ctx),
                ("trained_on_ctx_and_other_hirise_scenes", q_joint),
                ("trained_on_other_hirise_scenes", q_hi),
            )
        }
    report["resolution_transfer"] = res
    out = Path("docs/validation/open_sets_check.json")
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--limit-other", type=int, default=600, help="tiles per non-crater class")
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(func=cmd_features)
    e = sub.add_parser("evaluate")
    e.set_defaults(func=cmd_evaluate)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
